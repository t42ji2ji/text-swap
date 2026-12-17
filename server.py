"""換字網頁：拖圖 → Vision 抓字框 → 點框填新字 → 只重畫那幾塊，貼回原圖。"""
import json, os, re, subprocess, threading, time, uuid, glob
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import importlib.util
import numpy as np
import opencc
import guide
from PIL import Image, ImageOps, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.expanduser('~/Library/Caches/text-swap')
MFLUX = os.path.expanduser('~/.local/bin/mflux-generate-qwen-2.1-edit')
KLEIN = os.path.expanduser('~/.local/bin/mflux-generate-flux2-edit')  # 換圖用 FLUX.2 klein 4B：M1 Pro 一次約 35 秒（Qwen 要幾分鐘）


def klein_ready():
    return any(os.path.exists(os.path.join(s, 'transformer', 'diffusion_pytorch_model.safetensors'))
               for s in glob.glob(os.path.join(model_dir('black-forest-labs/FLUX.2-klein-4B'), 'snapshots', '*')))
HUB = os.path.expanduser('~/.cache/huggingface/hub')
MODELS = [  # id, 選單文字, repo, mflux base model, 大小 GB
    ('turbo-4', 'Turbo 4-bit · 8 步 · 約 5 分鐘', 'OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit', 'qwen-image-2.1-turbo', 10.6),
    ('turbo-6', 'Turbo 6-bit · 8 步', 'OsaurusAI/Qwen-Image-2.1-Turbo-mflux-6bit', 'qwen-image-2.1-turbo', 14.5),
    ('turbo-8', 'Turbo 8-bit · 8 步 · 約 13 分鐘', 'OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit', 'qwen-image-2.1-turbo', 18.5),
    ('base-4', '標準 4-bit · 40 步 · 很慢', 'OsaurusAI/Qwen-Image-2.1-mflux-4bit', 'qwen-image-2.1', 10.6),
    ('base-8', '標準 8-bit · 40 步 · 很慢', 'OsaurusAI/Qwen-Image-2.1-mflux-8bit', 'qwen-image-2.1', 18.5),
]
DEFAULT_MODEL = 'turbo-8'
IMGMODELS = [  # id, 選單文字, repo, 大小 GB
    ('klein-4b', 'FLUX.2 klein 4B · 約 40 秒', 'black-forest-labs/FLUX.2-klein-4B', 15),
]
downloads = {}  # model id → {'state': 'running'|'error', 'error': ...}
PORT = int(os.environ.get('PORT', 5197))
TARGET_AREA = 1024 * 1024
JOBS = os.path.join(WORK, 'jobs.json')  # 版本樹靠工作紀錄（從哪張圖→產出哪張圖），重開伺服器也要留著
jobs = json.load(open(JOBS)) if os.path.exists(JOBS) else {}
for _j in jobs.values():
    if _j['state'] not in ('done', 'error', 'cancelled'):
        _j.update(state='error', error='伺服器重開，工作中斷')


def save_jobs():
    with open(JOBS + '.tmp', 'w') as f:
        json.dump(jobs, f, ensure_ascii=False)
    os.replace(JOBS + '.tmp', JOBS)


lock = threading.Lock()  # 一次只跑一個生成，記憶體吃不下兩個


def model_dir(repo):
    return os.path.join(HUB, 'models--' + repo.replace('/', '--'))


def model_bytes(repo):
    """已下載的大小：檔案可能放在共用 blobs，照 snapshot 的連結算；下載中的 .incomplete 也算進去。"""
    files = glob.glob(os.path.join(model_dir(repo), 'snapshots', '*', '**', '*'), recursive=True)
    total = sum(os.path.getsize(f) for f in files if os.path.isfile(f))
    total += sum(os.path.getsize(f) for f in glob.glob(os.path.join(model_dir(repo), 'blobs', '*.incomplete')))
    return total


def model_path(repo):
    """下載完整才回傳 snapshot 路徑，否則 None：每個檔案都要真的存在（symlink 指得到），總大小要對。"""
    gb = next(m[4] for m in MODELS if m[2] == repo)
    for snap in glob.glob(os.path.join(model_dir(repo), 'snapshots', '*')):
        files = [f for f in glob.glob(os.path.join(snap, '**', '*'), recursive=True) if not os.path.isdir(f)]
        if files and all(os.path.exists(f) for f in files) and sum(map(os.path.getsize, files)) > gb * 1e9 * 0.95:
            return snap
    return None


def models_info():
    out = []
    for mid, label, repo, base, gb in MODELS:
        d = downloads.get(mid, {})
        out.append({'id': mid, 'label': label, 'gb': gb, 'ready': bool(model_path(repo)) and d.get('state') != 'running',
                    'downloading': d.get('state') == 'running', 'error': d.get('error'),
                    'progress': min(1, model_bytes(repo) / (gb * 1e9))})
    ocrs = []
    for oid, label, files, mb in OCRS:
        d = downloads.get(oid, {})
        ocrs.append({'id': oid, 'label': label, 'gb': round(mb / 1000, 2), 'ready': ocr_ready(oid) and d.get('state') != 'running',
                     'downloading': d.get('state') == 'running', 'error': d.get('error'), 'progress': 0})
    imgs = []
    for mid, label, repo, gb in IMGMODELS:
        d = downloads.get(mid, {})
        imgs.append({'id': mid, 'label': label, 'gb': gb, 'ready': klein_ready() and d.get('state') != 'running',
                     'downloading': d.get('state') == 'running', 'error': d.get('error'),
                     'progress': min(1, model_bytes(repo) / (gb * 1e9))})
    return {'default': DEFAULT_MODEL, 'models': out, 'ocr_default': DEFAULT_OCR, 'ocrs': ocrs, 'img_default': 'klein-4b', 'imgs': imgs}


def download(mid):
    repo = next(m[2] for m in MODELS + IMGMODELS if m[0] == mid)
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, max_workers=16)
        downloads[mid] = {'state': 'done'}
    except Exception as ex:
        downloads[mid] = {'state': 'error', 'error': str(ex)[-300:]}


def load_image(src, dst):
    """任何格式（含 HEIC）→ 轉正的 RGB PNG。"""
    if src.lower().endswith(('.heic', '.heif')):
        tmp = src + '.png'
        subprocess.run(['sips', '-s', 'format', 'png', src, '--out', tmp], check=True, capture_output=True)
        src = tmp
    im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    im.save(dst)
    return im.size


def vision(path):
    """macOS Vision：快，用來判斷讀字方向。"""
    out = subprocess.run([os.path.join(HERE, 'ocr'), path], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


RAPID_MODELS = os.path.join(importlib.util.find_spec('rapidocr').submodule_search_locations[0], 'models')
OCRS = [  # id, 選單文字, 需要的模型檔, 大小 MB
    ('vision', 'Vision · Mac 內建', [], 0),
    ('v6-small', 'PP-OCRv6 small · 最快', ['PP-OCRv6_det_small.onnx', 'PP-OCRv6_rec_small.onnx'], 31),
    ('v6-medium', 'PP-OCRv6 medium', ['PP-OCRv6_det_medium.onnx', 'PP-OCRv6_rec_medium.onnx'], 139),
    ('v5-server', 'PP-OCRv5 server · 較慢', ['ch_PP-OCRv5_det_server.onnx', 'ch_PP-OCRv5_rec_server.onnx'], 173),
]
DEFAULT_OCR = 'v6-small'
_engines = {}
_engine_lock = threading.Lock()
_s2tw, _t2s = opencc.OpenCC('s2tw'), opencc.OpenCC('t2s')


def ocr_ready(oid):
    files = next(o[2] for o in OCRS if o[0] == oid)
    return all(os.path.exists(os.path.join(RAPID_MODELS, f)) for f in files)


def engine(oid):
    """RapidOCR 引擎；模型檔不在時，建立引擎會自動下載。"""
    with _engine_lock:
        if oid not in _engines:
            from rapidocr import RapidOCR, OCRVersion, ModelType, LangDet, LangRec
            if oid == 'v5-server':
                p = {'Det.ocr_version': OCRVersion.PPOCRV5, 'Rec.ocr_version': OCRVersion.PPOCRV5,
                     'Det.model_type': ModelType.SERVER, 'Rec.model_type': ModelType.SERVER,
                     'Det.lang_type': LangDet.CH, 'Rec.lang_type': LangRec.CH}
            else:
                size = ModelType.SMALL if oid == 'v6-small' else ModelType.MEDIUM
                p = {'Det.ocr_version': OCRVersion.PPOCRV6, 'Rec.ocr_version': OCRVersion.PPOCRV6,
                     'Det.model_type': size, 'Rec.model_type': size,
                     'Det.lang_type': LangDet.CH, 'Rec.lang_type': LangRec.CHINESE_CHT}
            _engines[oid] = RapidOCR(params=p)
        return _engines[oid]


def ocr(path, oid=DEFAULT_OCR):
    """回傳 0–1 座標的軸對齊字框，同一行的已合併。"""
    W, H = Image.open(path).size
    return merge_lines(raw_ocr(path, oid), W, H)


def raw_ocr(path, oid):
    if oid == 'vision' or not ocr_ready(oid):
        return vision(path)
    eng = engine(oid)
    with _engine_lock:
        r = eng(path)
    W, H = Image.open(path).size
    boxes = []
    for pts, text, conf in zip(r.boxes if r.boxes is not None else [], r.txts or [], r.scores or []):
        xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
        boxes.append({'text': text, 'conf': float(conf), 'x': min(xs) / W, 'y': min(ys) / H,
                      'w': (max(xs) - min(xs)) / W, 'h': (max(ys) - min(ys)) / H})
    # PP-OCR 繁簡共用字典，繁體圖上偶爾吐出簡體字（性别、统一编号）；整張以繁體為主才轉回繁體
    alltext = ''.join(b['text'] for b in boxes)
    trad = sum(a != b for a, b in zip(alltext, _t2s.convert(alltext)))
    simp = sum(a != b for a, b in zip(alltext, _s2tw.convert(alltext)))
    if trad > simp:
        for b in boxes:
            b['text'] = _s2tw.convert(b['text'])
    return boxes


def merge_lines(boxes, W, H):
    """證件上字距拉開的名字會被拆成單字框：同一行、高度相近、間距不到 2.5 個字高的「單字」框併成一個（證件字距常到 1.5 字高以上）。
    多字的框（像「姓名」這種欄位名）不併，欄位名和內容才分得開。"""
    lines = []
    for b in sorted(boxes, key=lambda b: b['x']):
        for g in lines:
            last = g[-1]
            top, bot = max(b['y'], last['y']), min(b['y'] + b['h'], last['y'] + last['h'])
            h = min(b['h'], last['h'])
            gap = b['x'] - (last['x'] + last['w'])
            if len(b['text'].strip()) == 1 and len(last['text'].strip()) == 1 and bot - top >= 0.6 * h and max(b['h'], last['h']) <= 1.6 * h and gap * W <= 2.5 * h * H:
                g.append(b)
                break
        else:
            lines.append([b])
    out = []
    for g in lines:
        x0, y0 = min(b['x'] for b in g), min(b['y'] for b in g)
        x1, y1 = max(b['x'] + b['w'] for b in g), max(b['y'] + b['h'] for b in g)
        text = g[0]['text']
        for b in g[1:]:
            ascii_edge = text[-1:].isascii() and text[-1:].isalnum() and b['text'][:1].isascii() and b['text'][:1].isalnum()
            text += (' ' if ascii_edge else '') + b['text']
        box = {'text': text, 'conf': min(b['conf'] for b in g), 'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0}
        if len(g) > 1:
            box['chars'] = [{k: b[k] for k in ('x', 'y', 'w', 'h')} for b in g]  # 打底時一字一格對位
        out.append(box)
    return sorted(out, key=lambda b: (b['y'], b['x']))


def download_ocr(oid):
    try:
        _engines.pop(oid, None)
        sample = os.path.join(WORK, 'sample.png')  # 要有字，認字模型才會被載入
        im = Image.new('RGB', (240, 80), 'white')
        ImageDraw.Draw(im).text((20, 10), '測試', fill='black',
                                font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 48))
        im.save(sample)
        engine(oid)(sample)  # 模型檔在第一次辨識時才下載
        downloads[oid] = {'state': 'done'}
    except Exception as ex:
        downloads[oid] = {'state': 'error', 'error': str(ex)[-300:]}


def upright(path, oid=DEFAULT_OCR):
    """照 Vision 字框的讀字方向把圖轉正（照片常是橫拍的證件、文件），回傳尺寸與轉正後的 PP-OCR 字框。"""
    boxes = vision(path)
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
    return im.size, ocr(path, oid)


def plan(W, H, edits):
    """算出裁切範圍、模型輸入尺寸、遮罩框（皆為原圖像素）。"""
    boxes = []
    for e in edits:
        x, y, w, h = e['x'] * W, e['y'] * H, e['w'] * W, e['h'] * H
        old, new = len(e.get('old') or '') or 1, len(e['new']) or 1
        extra = max(0, (new / old - 1) * w / 2)  # 新字比較長時，左右多留位置
        p = h * 0.25
        boxes.append((x - p, y - p, x + w + p + 2 * extra, y + h + p))  # 新字靠左排，多出來的往右長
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


def paste_changed(base, crop, gen_path, inner, outer, box):
    """klein 會重畫整張裁切、整體色調飄掉：用沒變的背景量出色偏扣掉，再只貼回框內和框附近真的有變的地方。"""
    gen = np.asarray(Image.open(gen_path).convert('RGB').resize(crop.size, Image.LANCZOS), dtype=np.float32)
    src = np.asarray(crop, dtype=np.float32)
    m, o = (np.asarray(x, dtype=np.float32) / 255 for x in (inner, outer))
    d = gen - src
    still = (1 - m) * (np.linalg.norm(d, axis=2) < 30)  # 框外、幾乎沒變的像素＝純色偏
    R = max(8, min(crop.size) / 8)
    gen = gen - blur(d * still[..., None], R) / np.maximum(blur(still, R), 1e-4)[..., None]
    changed = (np.linalg.norm(gen - src, axis=2) > 18) * o
    keep = np.maximum(m, (blur(changed, 3) > 0.2).astype(np.float32))
    al = blur(keep, max(2, min(crop.size) / 150))[..., None]
    out = base.copy()
    out.paste(Image.fromarray(np.clip(gen * al + src * (1 - al), 0, 255).astype(np.uint8)), box[:2])
    return out


STRENGTH = {'light': 0.35, 'medium': 0.5, 'strong': 0.7}  # 修飾強度：越強越像原圖質感，但大小越可能跑掉


procs = {}  # job id → 正在跑的 mflux（停止用；不放進 jobs，因為 jobs 會被轉成 JSON）


class Cancelled(Exception):
    pass


def run_mflux(j, cmd):
    with lock:
        if j.get('cancelled'):
            raise Cancelled()
        j.update(state='loading', started=j.get('started') or time.time(), step=0)
        out = cmd[cmd.index('--output') + 1]
        j['pv_dir'] = out[:-len('-gen.png')] + '-steps'  # 每一步的中間結果，網頁拿來邊跑邊看
        cmd = cmd + ['--stepwise-image-output-dir', j['pv_dir']]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs[j['id']] = p
        buf, log = b'', b''
        while chunk := p.stdout.read(64):
            buf += chunk
            log = (log + chunk)[-4000:]
            for m in re.finditer(rb'(\d+)/(\d+) \[', buf):
                j.update(state='running', step=int(m[1]), total=int(m[2]))
            buf = buf[-200:]
        code = p.wait()
        procs.pop(j['id'], None)
        if j.get('cancelled'):
            raise Cancelled()
        if code != 0:
            text = log.decode(errors='replace')
            if 'METAL' in text or 'Insufficient Memory' in text:
                raise RuntimeError('記憶體不夠，模型跑到一半被系統中止。關掉一些吃記憶體的 app，或改用 Turbo 4-bit 再試一次。')
            raise RuntimeError(text[-800:])


def paste_back(base, crop, gen_path, mask, box):
    """生成結果縮回原尺寸、校正邊緣色調、照遮罩貼回原圖。"""
    gen = np.asarray(Image.open(gen_path).convert('RGB').resize(crop.size, Image.LANCZOS), dtype=np.float32)
    src = np.asarray(crop, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32) / 255
    gen = match_edges(src, gen, m, max(8, min(crop.size) / 16))
    al = blur(m, max(1, min(crop.size) / 300))[..., None]
    out = base.copy()
    out.paste(Image.fromarray(np.clip(gen * al + src * (1 - al), 0, 255).astype(np.uint8)), box[:2])
    return out


def image_crop(W, H, e):
    """換圖：框外留一圈給模型看光線和背景，縮到約 1MP。"""
    x0, y0, x1, y1 = e['x'] * W, e['y'] * H, (e['x'] + e['w']) * W, (e['y'] + e['h']) * H
    m = max(64, 0.5 * max(x1 - x0, y1 - y0))
    cx0, cy0, cx1, cy1 = max(0, int(x0 - m)), max(0, int(y0 - m)), min(W, int(x1 + m)), min(H, int(y1 + m))
    s = (TARGET_AREA / ((cx1 - cx0) * (cy1 - cy0))) ** 0.5
    s = min(s, max(1.0, 512 / max(cx1 - cx0, cy1 - cy0)))  # 小區塊不放大到 1MP：步數時間跟像素數成正比
    tw, th = max(32, round((cx1 - cx0) * s / 32) * 32), max(32, round((cy1 - cy0) * s / 32) * 32)
    return (cx0, cy0, cx1, cy1), (tw, th), (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)


def run_job(jid, src, edits, model, oid, opts):
    j = jobs[jid]
    try:
        base = Image.open(src).convert('RGB')
        W, H = base.size
        _, _, repo, base_model, _ = model
        common = ['--model', model_path(repo), '--base-model', base_model, *(['--low-ram'] if '8bit' in repo else []),
                  '--compute-precision', 'float16']  # 只有 8-bit 會 Metal OOM；M1 的 bf16 很慢，運算改 fp16
        images = [e for e in edits if e.get('type') == 'image']
        texts = [e for e in edits if e.get('type') != 'image']
        passes = len(images) + bool(texts)
        j.update(state='waiting', passes=passes, pass_no=0)
        for e in images:  # 換圖：框內整塊重畫
            j['pass_no'] += 1
            box, (tw, th), r = image_crop(W, H, e)
            crop = base.crop(box)
            j['pv_box'] = [box[0] / W, box[1] / H, (box[2] - box[0]) / W, (box[3] - box[1]) / H]  # 中間結果貼在畫面上的位置
            mask = Image.new('L', crop.size, 0)
            ImageDraw.Draw(mask).rectangle(r, fill=255)
            outer = mask.copy()  # klein 會把東西畫滿框、超出一點：框附近有變的也貼回
            g = 0.25 * max(r[2] - r[0], r[3] - r[1])
            ImageDraw.Draw(outer).rectangle((r[0] - g, r[1] - g, r[2] + g, r[3] + g), fill=255)
            jd = os.path.join(WORK, f"{jid}-{j['pass_no']}")
            crop.resize((tw, th), Image.LANCZOS).save(jd + '-crop.png')
            mask.resize((tw, th), Image.NEAREST).save(jd + '-mask.png')
            refs = [os.path.join(WORK, re.sub(r'\W', '', e['ref']) + '.png')] if e.get('ref') else []
            what = e.get('prompt') or '第二張圖裡的主體'
            if refs and e.get('prompt'):
                what = f"第二張圖裡的{e['prompt']}"
            if klein_ready():  # klein 看不到遮罩：框在裁切正中央，提示寫「中央」，框外靠貼回時的遮罩守住
                what = e.get('prompt') or 'the main subject of the second image'
                if refs and e.get('prompt'):
                    what = f"the {e['prompt']} from the second image"
                prompt = f'Replace the object in the center of the image with {what}. Same size and position. Keep the background and everything else exactly unchanged.'
                run_mflux(j, [KLEIN, '--model', 'flux2-klein-4b', '-q', '4', '--compute-precision', 'float16', '--steps', '4',
                              '--image-paths', jd + '-crop.png', *refs, '--width', str(tw), '--height', str(th),
                              '--prompt', prompt, '--output', jd + '-gen.png'])
                base = paste_changed(base, crop, jd + '-gen.png', mask, outer, box)
            else:
                prompt = f'把遮罩框內的區域換成{what}。透視、光線、陰影和色調要和周圍自然融合，框外完全不變。'
                run_mflux(j, [MFLUX, *common, '--image-paths', jd + '-crop.png', *refs, '--mask-image', jd + '-mask.png',
                              '--width', str(tw), '--height', str(th), '--prompt', prompt, '--output', jd + '-gen.png'])
                base = paste_back(base, crop, jd + '-gen.png', mask, box)
        if texts:  # 換字：照原字打底，再輕度修飾
            j['pass_no'] += 1
            (cx0, cy0, cx1, cy1), (tw, th), _ = plan(W, H, texts)
            crop = base.crop((cx0, cy0, cx1, cy1))
            j['pv_box'] = [cx0 / W, cy0 / H, (cx1 - cx0) / W, (cy1 - cy0) / H]
            px = lambda bx: (bx['x'] * W - cx0, bx['y'] * H - cy0, (bx['x'] + bx['w']) * W - cx0, (bx['y'] + bx['h']) * H - cy0)
            gedits = [{'px': px(e), 'chars': [px(c) for c in e.get('chars') or []], 'old': e.get('old') or '', 'new': e['new']}
                      for e in texts]
            guide_img, mask, j['font'] = guide.build(crop, gedits, opts.get('font', 'auto'))
            jd = os.path.join(WORK, jid)
            guide_img.resize((tw, th), Image.LANCZOS).save(jd + '-crop.png')
            mask.resize((tw, th), Image.NEAREST).save(jd + '-mask.png')
            news = '、'.join(f"「{e['new']}」" for e in texts)
            prompt = (f'圖中{news}已經放在正確的位置和大小。只把這些字修飾得像原本就印在圖上：'
                      '筆畫粗細、墨色、邊緣的清晰度和紙面質感要和周圍的字一致。字的內容、大小、位置都不要改，其他部分完全不變。')
            if opts.get('strength') == 'none':  # 不修飾：直接用打底圖，一兩秒就好
                guide_img.save(jd + '-gen.png')
            else:
                run_mflux(j, [MFLUX, *common, '--image-paths', jd + '-crop.png', '--mask-image', jd + '-mask.png',
                              '--width', str(tw), '--height', str(th), '--strength', str(STRENGTH.get(opts.get('strength'), 0.5)),
                              '--prompt', prompt, '--output', jd + '-gen.png'])
            base = paste_back(base, crop, jd + '-gen.png', mask, (cx0, cy0))
        rid = uuid.uuid4().hex[:8]
        base.save(os.path.join(WORK, rid + '.png'))
        j.update(state='done', result=rid, size=[W, H], boxes=fix_boxes(ocr(os.path.join(WORK, rid + '.png'), oid), texts))
    except Cancelled:
        j.update(state='cancelled')
    except Exception as ex:
        j.update(state='error', error=str(ex))
    j['ended'] = time.time()
    save_jobs()


def fix_boxes(boxes, texts):
    """換完字重新辨識時，OCR 常把新字和旁邊的字黏成一框（「姓名王」「俊文」）。
    換過字的地方以我們寫進去的字為準：框內的字從辨識結果拿掉，旁邊的字留成自己的框，再補上新字的框。"""
    for e in texts:
        old, new = len(e.get('old') or '') or 1, len(e['new']) or 1
        extra = max(0, (new / old - 1) * e['w'] / 2)
        ex0, ex1, ey0, ey1 = e['x'], e['x'] + e['w'] + 2 * extra, e['y'], e['y'] + e['h']
        out = []
        for b in boxes:
            oy = min(b['y'] + b['h'], ey1) - max(b['y'], ey0)
            if min(b['x'] + b['w'], ex1) <= max(b['x'], ex0) or oy < 0.5 * min(b['h'], ey1 - ey0):
                out.append(b)
                continue
            n = len(b['text']) or 1
            cells = b.get('chars') if len(b.get('chars') or []) == n else \
                [{'x': b['x'] + i * b['w'] / n, 'y': b['y'], 'w': b['w'] / n, 'h': b['h']} for i in range(n)]
            run = []
            for i, c in enumerate(cells + [None]):  # 連續留下來的字合成一框
                inside = c is not None and ex0 - c['w'] / 4 <= c['x'] + c['w'] / 2 <= ex1 + c['w'] / 4
                if c is not None and not inside:
                    run.append((i, c))
                elif run:
                    x0 = run[0][1]['x']
                    out.append({'text': ''.join(b['text'][k] for k, _ in run), 'conf': b.get('conf'), 'x': x0,
                                'y': b['y'], 'w': run[-1][1]['x'] + run[-1][1]['w'] - x0, 'h': b['h']})
                    run = []
        out.append({'text': e['new'], 'conf': None, 'x': ex0, 'y': ey0, 'w': ex1 - ex0, 'h': ey1 - ey0})
        boxes = out
    return sorted(boxes, key=lambda b: (round(b['y'] / 0.02), b['x']))


def job_view(j):
    j = dict(j)
    if 'started' in j:
        j['elapsed'] = j.get('ended', time.time()) - j.pop('started')
    j.pop('boxes', None) if j.get('state') != 'done' else None
    return j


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
        if (m := re.fullmatch(r'/preview/(\w+)(\?.*)?', self.path)) and (d := jobs.get(m[1], {}).get('pv_dir')):
            steps = sorted(glob.glob(os.path.join(d, '*_step*of*.png')), key=lambda f: int(re.search(r'_step(\d+)of', f)[1]))
            if steps:
                return self.send(200, open(steps[-1], 'rb').read(), 'image/png')
        if self.path == '/models':
            return self.send(200, dict(models_info(), fonts=list(guide.FONTS)))
        if m := re.fullmatch(r'/status/(\w+)', self.path):
            return self.send(200, job_view(jobs.get(m[1], {'state': 'missing'})))
        if self.path == '/jobs':
            return self.send(200, [job_view(j) for j in sorted(jobs.values(), key=lambda j: -j['created'])])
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
                size, boxes = upright(dst, self.headers.get('X-OCR', DEFAULT_OCR))
                return self.send(200, {'id': iid, 'size': size, 'boxes': boxes})
            if m := re.fullmatch(r'/download/([\w-]+)', self.path):
                target = download if any(x[0] == m[1] for x in MODELS + IMGMODELS) else download_ocr if any(x[0] == m[1] for x in OCRS) else None
                if target and downloads.get(m[1], {}).get('state') != 'running':
                    downloads[m[1]] = {'state': 'running'}
                    threading.Thread(target=target, args=(m[1],), daemon=True).start()
                return self.send(200, models_info())
            if m := re.fullmatch(r'/cancel/(\w+)', self.path):
                j = jobs.get(m[1])
                if j and j['state'] in ('queued', 'waiting', 'loading', 'running'):
                    j['cancelled'] = True
                    if m[1] in procs:
                        procs[m[1]].terminate()
                    if j['state'] in ('queued', 'waiting'):
                        j['state'] = 'cancelled'
                return self.send(200, job_view(j or {'state': 'missing'}))
            if self.path == '/upload-ref':
                name = self.headers.get('X-Filename', 'img')
                rid = 'r' + uuid.uuid4().hex[:8]
                raw = os.path.join(WORK, rid + '-raw' + os.path.splitext(name)[1].lower())
                open(raw, 'wb').write(self.body())
                load_image(raw, os.path.join(WORK, rid + '.png'))
                return self.send(200, {'id': rid})
            if self.path == '/reocr':
                req = json.loads(self.body())
                path = os.path.join(WORK, re.sub(r'\W', '', req['id']) + '.png')
                return self.send(200, {'boxes': ocr(path, req.get('ocr', DEFAULT_OCR))})
            if self.path == '/swap':
                req = json.loads(self.body())
                edits = [e for e in req['edits'] if (e.get('new') or '').strip() or e.get('type') == 'image' and (e.get('prompt') or e.get('ref'))]
                if not edits:
                    return self.send(400, {'error': '沒有要改的字'})
                model = next((m for m in MODELS if m[0] == req.get('model', DEFAULT_MODEL)), None)
                if not model or not model_path(model[2]):
                    return self.send(400, {'error': '這個模型還沒下載'})
                jid = uuid.uuid4().hex[:8]
                desc = '、'.join(('換圖' + ('：' + e['prompt'] if e.get('prompt') else '')) if e.get('type') == 'image'
                                else f"{e.get('old') or '…'}→{e['new']}" for e in edits)
                jobs[jid] = {'state': 'queued', 'id': jid, 'created': time.time(), 'desc': desc, 'src': req['id'],
                             'src_boxes': req.get('boxes', []),
                             'rects': [{k: e[k] for k in ('x', 'y', 'w', 'h')} for e in edits]}  # 合成中動畫畫在哪（重新整理後也找得到）
                save_jobs()
                threading.Thread(target=run_job, daemon=True,
                                 args=(jid, os.path.join(WORK, req['id'] + '.png'), edits, model, req.get('ocr', DEFAULT_OCR),
                                       {'font': req.get('font', 'auto'), 'strength': req.get('strength', 'medium')})).start()
                return self.send(200, {'job': jid})
        except Exception as ex:
            return self.send(500, {'error': str(ex)})
        self.send(404, {'error': 'not found'})


SUNG = os.path.join(HERE, 'fonts', 'TW-Sung-98_1.ttf')


def fetch_sung(dest=SUNG):
    """預設字型全字庫正宋（政府開放資料，免費）不在就自動下載：整包 63MB，只留正宋一個檔。"""
    import io, urllib.request, zipfile
    try:
        data = urllib.request.urlopen('https://www.cns11643.gov.tw/opendata/Fonts_Sung.zip', timeout=600).read()
        z = zipfile.ZipFile(io.BytesIO(data))
        name = next(n for n in z.namelist() if n.endswith('TW-Sung-98_1.ttf'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest + '.part', 'wb').write(z.read(name))
        os.replace(dest + '.part', dest)
        guide.FONTS = guide._resolve()
    except Exception as ex:
        print('全字庫正宋下載失敗：', ex, flush=True)


if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(SUNG):
        threading.Thread(target=fetch_sung, daemon=True).start()
    print(f'http://localhost:{PORT}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
