"""換字網頁：拖圖 → Vision 抓字框 → 點框填新字 → 只重畫那幾塊，貼回原圖。"""
import json, os, re, subprocess, sys, threading, time, uuid, glob
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
from PIL import Image, ImageOps, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.expanduser('~/Library/Caches/text-swap')
MFLUX = os.path.expanduser('~/.local/bin/mflux-generate-qwen-2.1-edit')
MODEL = (glob.glob(os.path.expanduser(
    '~/.cache/huggingface/hub/models--OsaurusAI--Qwen-Image-2.1-Turbo-mflux-8bit/snapshots/*')) or [''])[0]
PORT = int(os.environ.get('PORT', 5197))
TARGET_AREA = 1024 * 1024
jobs = {}
lock = threading.Lock()  # 一次只跑一個生成，記憶體吃不下兩個


def load_image(src, dst):
    """任何格式（含 HEIC）→ 轉正的 RGB PNG。"""
    if src.lower().endswith(('.heic', '.heif')):
        tmp = src + '.png'
        subprocess.run(['sips', '-s', 'format', 'png', src, '--out', tmp], check=True, capture_output=True)
        src = tmp
    im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    im.save(dst)
    return im.size


def ocr(path):
    out = subprocess.run([os.path.join(HERE, 'ocr'), path], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def upright(path):
    """照 Vision 字框的讀字方向把圖轉正（照片常是橫拍的證件、文件），回傳尺寸與轉正後的字框。"""
    boxes = ocr(path)
    dx = sum(b['dx'] * len(b['text']) for b in boxes)
    dy = sum(b['dy'] * len(b['text']) for b in boxes)
    if abs(dx) >= abs(dy):
        deg = 0 if dx >= 0 else 180
    else:
        deg = 90 if dy > 0 else 270  # PIL 逆時針轉；讀字朝下 → 轉 90 回正
    im = Image.open(path)
    if deg and boxes:
        im = im.rotate(deg, expand=True)
        im.save(path)
        boxes = ocr(path)
    return im.size, boxes


def plan(W, H, edits):
    """算出裁切範圍、模型輸入尺寸、遮罩框（皆為原圖像素）。"""
    boxes = []
    for e in edits:
        x, y, w, h = e['x'] * W, e['y'] * H, e['w'] * W, e['h'] * H
        old, new = len(e.get('old') or '') or 1, len(e['new']) or 1
        extra = max(0, (new / old - 1) * w / 2)  # 新字比較長時，左右多留位置
        p = h * 0.25
        boxes.append((x - p - extra, y - p, x + w + p + extra, y + h + p))
    ux0, uy0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    ux1, uy1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    m = max(96, (uy1 - uy0) * 1.5, min(W, H) * 0.1)  # 留周圍給模型看字體與背景
    cx0, cy0 = max(0, int(ux0 - m)), max(0, int(uy0 - m))
    cx1, cy1 = min(W, int(ux1 + m)), min(H, int(uy1 + m))
    cw, ch = cx1 - cx0, cy1 - cy0
    s = (TARGET_AREA / (cw * ch)) ** 0.5
    tw, th = max(32, round(cw * s / 32) * 32), max(32, round(ch * s / 32) * 32)
    return (cx0, cy0, cx1, cy1), (tw, th), boxes


def blur(a, r):
    """三次 box blur ≈ 高斯模糊，邊緣延伸。"""
    r = max(1, int(r))
    for ax in (0, 1):
        for _ in range(3):
            pad = [(r + 1, r) if i == ax else (0, 0) for i in range(a.ndim)]
            c = np.cumsum(np.pad(a, pad, mode='edge'), axis=ax)
            n = c.shape[ax]
            a = (np.take(c, range(2 * r + 1, n), axis=ax) - np.take(c, range(0, n - 2 * r - 1), axis=ax)) / (2 * r + 1)
    return a


def match_edges(src, gen, m, r):
    """生成區塊的色調會偏，大片底色上看得出補丁：取遮罩內緣一圈的色差，平滑延伸到整塊。"""
    inner = m - np.minimum(m, blur(m, 2) > 0.999)
    w = np.repeat(inner[..., None], 3, -1)
    corr = blur((src - gen) * w, r) / np.maximum(blur(w, r), 1e-4)
    return gen + corr * m[..., None]


def prompt_for(edits):
    parts = []
    for e in edits:
        if e.get('old'):
            parts.append(f"把「{e['old']}」改成「{e['new']}」")
        else:
            parts.append(f"把框內的文字改成「{e['new']}」")
    return '；'.join(parts) + '。保持原本的字體、顏色、大小、粗細和排版，其他部分完全不變。'


def run_job(jid, src, edits):
    j = jobs[jid]
    try:
        base = Image.open(src).convert('RGB')
        W, H = base.size
        (cx0, cy0, cx1, cy1), (tw, th), boxes = plan(W, H, edits)
        crop = base.crop((cx0, cy0, cx1, cy1))
        sx, sy = tw / (cx1 - cx0), th / (cy1 - cy0)
        mask = Image.new('L', (cx1 - cx0, cy1 - cy0), 0)
        d = ImageDraw.Draw(mask)
        for b in boxes:
            d.rectangle((b[0] - cx0, b[1] - cy0, b[2] - cx0, b[3] - cy0), fill=255)
        jd = os.path.join(WORK, jid)
        crop.resize((tw, th), Image.LANCZOS).save(jd + '-crop.png')
        mask.resize((tw, th), Image.NEAREST).save(jd + '-mask.png')
        cmd = [MFLUX, '--model', MODEL, '--base-model', 'qwen-image-2.1-turbo',
               '--image-paths', jd + '-crop.png', '--mask-image', jd + '-mask.png',
               '--width', str(tw), '--height', str(th),
               '--prompt', prompt_for(edits), '--output', jd + '-gen.png']
        j.update(state='waiting')
        with lock:
            j.update(state='loading', started=time.time())
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            buf, log = b'', b''
            while chunk := p.stdout.read(64):
                buf += chunk
                log = (log + chunk)[-4000:]
                for m in re.finditer(rb'(\d+)/(\d+) \[', buf):
                    j.update(state='running', step=int(m[1]), total=int(m[2]))
                buf = buf[-200:]
            if p.wait() != 0:
                raise RuntimeError(log.decode(errors='replace')[-800:])
        gen = np.asarray(Image.open(jd + '-gen.png').convert('RGB').resize(crop.size, Image.LANCZOS), dtype=np.float32)
        src = np.asarray(crop, dtype=np.float32)
        m = np.asarray(mask, dtype=np.float32) / 255
        gen = match_edges(src, gen, m, max(8, min(crop.size) / 16))
        al = blur(m, max(1, min(crop.size) / 300))[..., None]
        merged = Image.fromarray(np.clip(gen * al + src * (1 - al), 0, 255).astype(np.uint8))
        out = base.copy()
        out.paste(merged, (cx0, cy0))
        rid = uuid.uuid4().hex[:8]
        out.save(os.path.join(WORK, rid + '.png'))
        j.update(state='done', result=rid, size=[W, H], boxes=ocr(os.path.join(WORK, rid + '.png')))
    except Exception as ex:
        j.update(state='error', error=str(ex))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get('Content-Length', 0)))

    def do_GET(self):
        if self.path == '/':
            return self.send(200, open(os.path.join(HERE, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
        if m := re.fullmatch(r'/img/(\w+)\.png', self.path):
            f = os.path.join(WORK, m[1] + '.png')
            if os.path.exists(f):
                return self.send(200, open(f, 'rb').read(), 'image/png')
        if m := re.fullmatch(r'/status/(\w+)', self.path):
            j = dict(jobs.get(m[1], {'state': 'missing'}))
            if 'started' in j:
                j['elapsed'] = time.time() - j.pop('started')
            return self.send(200, j)
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        try:
            if self.path == '/upload':
                name = self.headers.get('X-Filename', 'img')
                iid = uuid.uuid4().hex[:8]
                raw = os.path.join(WORK, iid + '-raw' + os.path.splitext(name)[1].lower())
                open(raw, 'wb').write(self.body())
                dst = os.path.join(WORK, iid + '.png')
                load_image(raw, dst)
                size, boxes = upright(dst)
                return self.send(200, {'id': iid, 'size': size, 'boxes': boxes})
            if self.path == '/swap':
                req = json.loads(self.body())
                edits = [e for e in req['edits'] if e['new'].strip()]
                if not edits:
                    return self.send(400, {'error': '沒有要改的字'})
                jid = uuid.uuid4().hex[:8]
                jobs[jid] = {'state': 'queued'}
                threading.Thread(target=run_job, daemon=True,
                                 args=(jid, os.path.join(WORK, req['id'] + '.png'), edits)).start()
                return self.send(200, {'job': jid})
        except Exception as ex:
            return self.send(500, {'error': str(ex)})
        self.send(404, {'error': 'not found'})


if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True)
    if not MODEL:
        sys.exit('找不到模型')
    print(f'http://localhost:{PORT}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
