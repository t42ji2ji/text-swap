"""照原字大小打底：量原字的位置、大小、顏色，抹掉原字，用最像的字型把新字畫在同一個位置。
之後只讓生圖模型做輕度修飾（--strength），大小和位置就不會跑掉。"""
import glob
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_A = '/System/Library/AssetsV2/com_apple_MobileAsset_Font8/*/AssetData/'
FONT_SPECS = [  # 選單名稱, 檔案 glob, face 名稱（family, style）
    ('明體', '/System/Library/Fonts/Songti.ttc', ('Songti TC', 'Regular')),
    ('明體 細', '/System/Library/Fonts/Songti.ttc', ('Songti TC', 'Light')),
    ('明體 粗', '/System/Library/Fonts/Songti.ttc', ('Songti TC', 'Bold')),
    ('新細明體', os.path.expanduser('~/Library/Fonts/*ingliu*.tt?'), ('PMingLiU', 'Regular')),  # 微軟字型，從 Windows／Office 複製來才有
    ('新細明體', '/Library/Fonts/*ingliu*.tt?', ('PMingLiU', 'Regular')),
    ('全字庫正宋', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts', 'TW-Sung-98_1.ttf'), None),  # 政府公文明體，最接近新細明體的免費字型
    ('儷宋', _A + 'LiSongPro.ttf', None),
    ('黑體', '/System/Library/Fonts/STHeiti Medium.ttc', ('Heiti TC', 'Medium')),
    ('黑體 細', '/System/Library/Fonts/STHeiti Light.ttc', ('Heiti TC', 'Light')),
    ('蘋方', _A + 'PingFang.ttc', ('PingFang TC', 'Regular')),
    ('蘋方 中', _A + 'PingFang.ttc', ('PingFang TC', 'Medium')),
    ('蘋方 粗', _A + 'PingFang.ttc', ('PingFang TC', 'Semibold')),
    ('楷體', _A + 'Kaiti.ttc', ('Kaiti TC', 'Regular')),
    ('楷體 粗', _A + 'Kaiti.ttc', ('Kaiti TC', 'Bold')),
    ('標楷體', _A + 'BiauKai.ttc', ('BiauKaiTC', 'Regular')),
    ('圓體', _A + 'Yuanti.ttc', None),
]


def _resolve():
    out = {}
    for name, pattern, face in FONT_SPECS:
        for path in (glob.glob(pattern) if '*' in pattern else [pattern]):  # 系統字型檔 glob 不一定看得到
            for i in range(16):
                try:
                    f = ImageFont.truetype(path, 40, index=i)
                except Exception:
                    break  # 超過字面數，或字型檔不存在
                fam, sty = f.getname()
                if face is None and ('TC' in fam or i == 0) or face and (fam, sty) == face:
                    out[name] = (path, i)
                    if face or 'TC' in fam:
                        break
            if name in out:
                break
    return out


FONTS = _resolve()  # 名稱 → (檔案, face index)


def font(name, size):
    path, idx = FONTS[name]
    return ImageFont.truetype(path, max(4, int(round(size))), index=idx)


def ink_mask(rgb, box, pad):
    """box 內和背景差很多的像素＝字。回傳 (bool mask 全圖大小, 字色, 背景色)。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    region = rgb[Y0:Y1, X0:X1].astype(np.float32)
    ring = np.ones(region.shape[:2], bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    bg = np.median(region[ring], 0) if ring.any() else np.median(region.reshape(-1, 3), 0)
    dist = np.linalg.norm(region - bg, axis=2)
    inner = dist[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    t, _ = cv2.threshold(np.clip(inner, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t, 25)
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = dist[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] > t
    d_in = dist[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    core = np.zeros((H, W), bool)  # 筆畫中心：邊緣糊掉的半透明像素不算進字色，不然新字會偏淡
    if m.any():
        core[y0:y1, x0:x1] = d_in >= np.percentile(d_in[m[y0:y1, x0:x1]], 70)
    color = np.median(rgb[m & core], 0) if (m & core).any() else np.median(rgb[m], 0) if m.any() else np.array([0, 0, 0])
    return m, color, bg


def components(m):
    """把字的像素依 x 分群成一個個字（CJK 一字一格）。回傳每格 ink bbox。"""
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def glyph_bbox(f, ch):
    img = Image.new('L', (f.size * 3, f.size * 3), 0)
    ImageDraw.Draw(img).text((f.size, f.size), ch, font=f, fill=255)
    b = img.getbbox()
    return None if b is None else (b[0] - f.size, b[1] - f.size, b[2] - f.size, b[3] - f.size)


def cells_for(edit, m):
    """原字每個字的 ink bbox：有單字框就用；不然把整行平均切成 len(old) 格再量。"""
    old = edit.get('old') or ''
    boxes = edit.get('chars') or []
    if not boxes:
        x0, y0, x1, y1 = edit['px']
        n = max(1, len(old))
        boxes = [(x0 + (x1 - x0) * i / n, y0, x0 + (x1 - x0) * (i + 1) / n, y1) for i in range(n)]
    cells = []
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        sub = np.zeros_like(m)
        sub[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        cells.append(components(sub) or (x0, y0, x1, y1))
    return cells


def score_font(name, old, cells, m):
    """用候選字型寫原字，跟原圖的字形比 IoU。"""
    if len(old) != len(cells):
        return 0
    s = []
    for ch, c in zip(old, cells):
        cw, chh = c[2] - c[0], c[3] - c[1]
        if cw < 3 or chh < 3:
            continue
        f = font(name, chh * 1.2)
        gb = glyph_bbox(f, ch)
        if not gb:
            return 0
        g = Image.new('L', (gb[2] - gb[0], gb[3] - gb[1]), 0)
        ImageDraw.Draw(g).text((-gb[0], -gb[1]), ch, font=f, fill=255)
        g = np.asarray(g.resize((cw, chh), Image.BILINEAR)) > 127
        o = m[c[1]:c[3], c[0]:c[2]]
        inter, union = (g & o).sum(), (g | o).sum()
        s.append(inter / union if union else 0)
    return float(np.mean(s)) if s else 0


def stroke_width(mask):
    """筆畫平均粗細（像素）：面積 ÷ 邊長 × 2。寬 w、長 L 的筆畫，面積 wL、邊緣像素約 2L。"""
    mk = mask.astype(np.uint8)
    area = int(mk.sum())
    if area < 10:
        return None
    edge = int((mk - cv2.erode(mk, np.ones((3, 3), np.uint8))).sum())
    return 2 * area / max(edge, 1)


def edge_width(alpha, box):
    """字邊緣的過渡寬度（像素）：半透明像素數 ÷ 邊長。照片的字邊緣是糊的，畫出來的字太銳利會像貼紙。"""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    a = alpha[max(0, y0):y1, max(0, x0):x1]
    mid = ((a > 0.2) & (a < 0.8)).sum()
    mk = (a > 0.5).astype(np.uint8)
    edge = (mk - cv2.erode(mk, np.ones((3, 3), np.uint8))).sum()
    return mid / edge if edge else None


def render_text(size_hw, f, new, xs, top, target_sw, S=4):
    """把新字畫成 alpha（0–1）。照原字的筆畫粗細加粗或變細：4 倍大畫字→距離場位移→縮回。"""
    H, W = size_hw
    big = ImageFont.truetype(f.path, f.size * S, index=f.index)
    lay = Image.new('L', (W * S, H * S), 0)
    d = ImageDraw.Draw(lay)
    for ch, cx in zip(new, xs):
        d.text(((cx - f.getlength(ch) / 2) * S, top * S), ch, font=big, fill=255)
    b4 = np.asarray(lay) > 127
    ys, xs_ = np.nonzero(b4)
    if not len(ys):
        return np.zeros((H, W), np.float32)
    now = stroke_width(np.asarray(lay.resize((W, H), Image.BOX)) > 127)
    delta = 0 if not (target_sw and now) else float(np.clip((target_sw - now) / 2, -now * 0.4, now * 0.8))
    if abs(delta) > 0.15:
        p = int(abs(delta) * S) + 4
        y0, y1, x0, x1 = max(0, ys.min() - p), ys.max() + p, max(0, xs_.min() - p), xs_.max() + p
        sub = b4[y0:y1, x0:x1].astype(np.uint8)
        sdf = cv2.distanceTransform(sub, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - sub, cv2.DIST_L2, 5)
        b4 = b4.copy()
        b4[y0:y1, x0:x1] = sdf > -delta * S
    return np.asarray(Image.fromarray((b4 * 255).astype(np.uint8)).resize((W, H), Image.BOX), np.float32) / 255


def build(crop, edits, font_name='auto'):
    """crop: PIL RGB。edits: [{'px': (x0,y0,x1,y1), 'chars': [...], 'old', 'new'}]（crop 座標）。
    回傳 (打底圖 PIL, 遮罩 PIL L, 用的字型名)。"""
    rgb = np.asarray(crop.convert('RGB')).copy()
    H, W = rgb.shape[:2]
    erase = np.zeros((H, W), np.uint8)
    paint = []
    chosen = None
    for e in edits:
        x0, y0, x1, y1 = e['px']
        h = y1 - y0
        m, color, bg = ink_mask(rgb, e['px'], int(max(4, h * 0.3)))
        cells = cells_for(e, m)
        old, new = e.get('old') or '', e['new']
        name = font_name
        if name == 'auto':
            scores = {n: score_font(n, old, cells, m) for n in FONTS} if old else {}
            name = max(scores, key=scores.get) if scores and max(scores.values()) > 0 else '黑體'
        chosen = chosen or name
        # 字級：讓候選字型寫出的原字 ink 高度＝原圖的 ink 高度
        sizes, tops = [], []
        for ch, c in zip(old, cells):
            gb = glyph_bbox(font(name, 100), ch)
            if gb and gb[3] - gb[1] > 0 and c[3] - c[1] > 2:
                sz = 100 * (c[3] - c[1]) / (gb[3] - gb[1])
                sizes.append(sz)
                tops.append(c[1] - glyph_bbox(font(name, sz), ch)[1])  # 畫字起點 y
        if not sizes:  # 手動框、沒原文：用框高
            ref = glyph_bbox(font(name, 100), '國')
            sizes = [100 * (cells[0][3] - cells[0][1]) / (ref[3] - ref[1])]
            tops = [cells[0][1] - glyph_bbox(font(name, sizes[0]), '國')[1]]
        size, top = float(np.median(sizes)), float(np.median(tops))
        f = font(name, size)
        # 字距：原字中心點的間距；新字數不同時沿用同樣字距
        centers = [((c[0] + c[2]) / 2) for c in cells]
        pitch = float(np.median(np.diff(centers))) if len(centers) > 1 else size * 1.0
        if not e.get('chars') and old:  # 沒有單字框（整行平均切的格子不準，數字、英文寬窄不一）：照字型本身的字寬排，字距從原字量
            ink0, ink1 = min(c[0] for c in cells), max(c[2] for c in cells)
            ob = f.getbbox(old)
            track = ((ink1 - ink0) - (ob[2] - ob[0])) / (len(old) - 1) if len(old) > 1 else 0
            x = ink0 - ob[0]  # 靠左對齊原字：表格、欄位的字多半靠左
            xs = []
            for ch in new:
                xs.append(x + f.getlength(ch) / 2)
                x += f.getlength(ch) + track
        elif len(new) == len(centers):
            xs = centers
        else:
            xs = [centers[0] + i * pitch for i in range(len(new))]
        erase |= cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=max(1, int(h / 40)))
        span_c = float(np.linalg.norm(np.asarray(color, np.float32) - bg)) or 1
        a_orig = np.clip(np.linalg.norm(rgb.astype(np.float32) - bg, axis=2) / span_c, 0, 1)
        half = np.zeros((H, W), bool)  # 粗細量在對比一半的地方：糊掉的邊緣不會被算成比較粗
        bx0, by0, bx1, by1 = [int(round(v)) for v in e['px']]
        half[by0:by1, bx0:bx1] = a_orig[by0:by1, bx0:bx1] > 0.5
        paint.append((f, new, xs, top, tuple(int(v) for v in color), stroke_width(half & m) or stroke_width(m), edge_width(a_orig, e['px'])))
    # 抹掉原字
    clean = cv2.inpaint(rgb, erase * 255, max(3, int(np.sqrt(erase.sum()) / 30)), cv2.INPAINT_TELEA)
    out = clean.astype(np.float32)
    nm = np.zeros((H, W), bool)
    for f, new, xs, top, color, sw, ew in paint:
        a = render_text((H, W), f, new, xs, top, sw)
        ys, xs_ = np.nonzero(a > 0.5)
        ew_new = edge_width(a, (xs_.min(), ys.min(), xs_.max() + 1, ys.max() + 1)) if len(ys) else None
        if ew and ew_new and ew > ew_new + 0.1:  # 原字比較糊：試幾種模糊，挑邊緣寬度最接近的
            bx = (xs_.min(), ys.min(), xs_.max() + 1, ys.max() + 1)
            tries = [cv2.GaussianBlur(a, (0, 0), s) for s in np.arange(0.25, 3.01, 0.25)]
            a = min(tries, key=lambda t: abs((edge_width(t, bx) or 0) - ew))
        a = a[..., None]
        out = out * (1 - a) + np.array(color, np.float32) * a
        nm |= a[..., 0] > 0
    guide = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    span = cv2.dilate((nm | (erase > 0)).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(size * 0.12)))
    return guide, Image.fromarray(span * 255), chosen
