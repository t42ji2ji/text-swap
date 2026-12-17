#!/usr/bin/env python3
"""text-swap 的指令列介面：給 AI／腳本直接換圖上的字或換圖，結果和網頁共用同一份版本樹。

  swaptext-cli ocr 圖.png                         列出辨識到的字框（JSON）
  swaptext-cli swap 圖.png -o 新.png --text 舊=新  換字；舊字可以是一行裡的一部分
  swaptext-cli swap 圖.png -o 新.png --box 120,80,300,60=新字   指定框（像素 x,y,寬,高）換字
  swaptext-cli swap 圖.png -o 新.png --image 600,360,320,320=一顆柳橙  框起一塊換圖
  swaptext-cli fonts                              可用字型、模型

伺服器（預設 http://localhost:5197，可用 SWAPTEXT_URL 改）沒開會自動在背景啟動。
"""
import argparse, json, os, subprocess, sys, time, urllib.parse, urllib.request

URL = os.environ.get('SWAPTEXT_URL', 'http://localhost:5197')
HERE = os.path.dirname(os.path.realpath(__file__))


def call(path, body=None, headers=None):
    req = urllib.request.Request(URL + path, data=body, headers=headers or {}, method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
    except urllib.error.HTTPError as ex:
        sys.exit('錯誤：' + json.loads(ex.read()).get('error', str(ex)))
    return data if path.startswith('/img/') else json.loads(data)


def ensure_server():
    try:
        urllib.request.urlopen(URL + '/models', timeout=3)
        return
    except Exception:
        pass
    subprocess.Popen(['uv', 'run', '--project', HERE, 'python3', os.path.join(HERE, 'server.py')], cwd=HERE,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(120):
        time.sleep(1)
        try:
            urllib.request.urlopen(URL + '/models', timeout=3)
            return
        except Exception:
            pass
    sys.exit('伺服器沒起來')


def upload(path, ocr):
    with open(path, 'rb') as f:
        return call('/upload', f.read(), {'X-Filename': urllib.parse.quote(os.path.basename(path)), 'X-OCR': ocr})


def rect(spec, size):
    """'x,y,w,h=值'：數字都 ≤1 當比例，否則當像素。"""
    pos, _, val = spec.partition('=')
    x, y, w, h = map(float, pos.split(','))
    if max(x, y, w, h) > 1:
        x, y, w, h = x / size[0], y / size[1], w / size[0], h / size[1]
    return {'x': x, 'y': y, 'w': w, 'h': h}, val


def iou(a, b):
    w = min(a['x'] + a['w'], b['x'] + b['w']) - max(a['x'], b['x'])
    h = min(a['y'] + a['h'], b['y'] + b['h']) - max(a['y'], b['y'])
    i = max(0, w) * max(0, h)
    return i / (a['w'] * a['h'] + b['w'] * b['h'] - i)


def px(b, size):
    return [round(b['x'] * size[0]), round(b['y'] * size[1]), round(b['w'] * size[0]), round(b['h'] * size[1])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('ocr', help='列出字框')
    o.add_argument('image')
    o.add_argument('--ocr', help='辨識模型 id（看 fonts 指令）')
    s = sub.add_parser('swap', help='換字／換圖並存檔')
    s.add_argument('image')
    s.add_argument('-o', '--out', required=True)
    s.add_argument('--text', action='append', default=[], metavar='舊=新')
    s.add_argument('--box', action='append', default=[], metavar='x,y,w,h=新字')
    s.add_argument('--image', dest='images', action='append', default=[], metavar='x,y,w,h=描述')
    s.add_argument('--font', help='字型名稱，或 auto 自動比對（預設全字庫正宋）')
    s.add_argument('--strength', default='none', choices=['none', 'light', 'medium', 'strong'], help='模型修飾程度，none 最快（約 2 秒）')
    s.add_argument('--ocr')
    s.add_argument('--model', help='換字修飾模型 id')
    sub.add_parser('fonts', help='可用字型與模型')
    a = ap.parse_args()

    ensure_server()
    info = call('/models')
    if a.cmd == 'fonts':
        print(json.dumps({'fonts': info['fonts'], 'ocrs': [m['id'] for m in info['ocrs'] if m['ready']],
                          'models': [m['id'] for m in info['models'] if m['ready']],
                          'image_models': [m['id'] for m in info['imgs'] if m['ready']]}, ensure_ascii=False))
        return
    ocr = a.ocr or info['ocr_default']
    up = upload(a.image, ocr)
    size, boxes = up['size'], up['boxes']
    if a.cmd == 'ocr':
        print(json.dumps({'size': size, 'boxes': [{'text': b['text'], 'px': px(b, size)} for b in boxes]}, ensure_ascii=False))
        return

    edits = []
    for spec in a.text:
        old, _, new = spec.partition('=')
        b = next((b for b in boxes if b['text'].strip() == old), None) or next((b for b in boxes if old in b['text']), None)
        if not b:
            sys.exit(f'找不到「{old}」，辨識到的字：' + '、'.join(b['text'] for b in boxes))
        full = b['text'].strip()
        edits.append({k: b[k] for k in ('x', 'y', 'w', 'h')} | {'chars': b.get('chars'), 'old': full, 'new': full.replace(old, new, 1)})
    for spec in a.box:
        r, new = rect(spec, size)
        b = max(boxes, key=lambda b: iou(b, r), default=None)
        if b and iou(b, r) > 0.5:  # 框到的就是辨識到的那行：照原字量字級、位置
            r = {k: b[k] for k in ('x', 'y', 'w', 'h')} | {'chars': b.get('chars'), 'old': b['text'].strip()}
        edits.append({'old': ''} | r | {'new': new})
    for spec in a.images:
        r, prompt = rect(spec, size)
        edits.append(r | {'type': 'image', 'prompt': prompt})
    if not edits:
        sys.exit('沒有要改的：用 --text、--box 或 --image')

    ready = [m['id'] for m in info['models'] if m['ready']]
    model = a.model or (info['default'] if info['default'] in ready else (ready or [info['default']])[0])
    font = a.font or ('全字庫正宋' if '全字庫正宋' in info['fonts'] else 'auto')
    jid = call('/swap', json.dumps({'id': up['id'], 'model': model, 'ocr': ocr, 'font': font, 'strength': a.strength,
                                    'edits': edits, 'boxes': boxes}).encode())['job']
    t0 = time.time()
    while True:
        j = call('/status/' + jid)
        if j['state'] in ('done', 'error', 'cancelled'):
            break
        time.sleep(1)
    if j['state'] != 'done':
        sys.exit('失敗：' + (j.get('error') or j['state']))
    with open(a.out, 'wb') as f:
        f.write(call('/img/' + j['result'] + '.png'))
    print(json.dumps({'out': os.path.abspath(a.out), 'seconds': round(time.time() - t0, 1), 'font': j.get('font'),
                      'boxes': [{'text': b['text'], 'px': px(b, size)} for b in j.get('boxes', [])]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
