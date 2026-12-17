# text-swap

本機換圖中文字。拖圖進網頁 → 自動轉正、辨識字框 → 點框填新字 → 只把框起來的區塊交給 Qwen-Image-2.1（mflux）重畫，貼回原圖。

啟動：`swaptext`（~/.local/bin/swaptext → `uv run --project . python3 server.py`），開 http://localhost:5197

指令列（給 AI／腳本用，伺服器沒開會自動啟動，輸出 JSON）：`cli.py`（~/.local/bin/swaptext-cli）

```
swaptext-cli ocr 圖.png                                  # 字框與像素座標
swaptext-cli swap 圖.png -o 新.png --text 12.20=12.27     # 舊字可以是一行的一部分
swaptext-cli swap 圖.png -o 新.png --box 113,581,380,61=星期日 --font auto
swaptext-cli swap 圖.png -o 新.png --image 600,360,320,320=一顆柳橙
swaptext-cli fonts                                       # 可用字型、模型
```

## 怎麼用

<p>
<img src="docs/intro/1.png" width="32%">
<img src="docs/intro/2.png" width="32%">
<img src="docs/intro/3.png" width="32%">
</p>
<p>
<img src="docs/intro/4.png" width="32%">
<img src="docs/intro/5.png" width="32%">
<img src="docs/intro/6.png" width="32%">
</p>

- `ocr.swift`：macOS Vision，用來判斷讀字方向（也可選來辨識）。第一次用 `swiftc -O ocr.swift -o ocr` 編譯
- 文字辨識：PP-OCRv6 small／medium、PP-OCRv5 server（RapidOCR），網頁下拉選，沒下載的會問；繁體圖上吐出的簡體字用 OpenCC 轉回
- 換字模型：Qwen-Image-2.1 Turbo／標準版 4/6/8-bit，網頁下拉選，沒下載的會問；生圖由 mflux 指令（`uv tool install mflux`）執行
- `guide.py`：照原字打底——量原字的位置、字級、顏色，抹掉原字，用比對最像的系統字型把新字畫在原位；模型只做輕度修飾（--strength），大小位置不跑
- 換圖：有下載 FLUX.2 klein 4B（`black-forest-labs/FLUX.2-klein-4B`，Apache 2.0）就用它，M1 Pro 一次約 35 秒；它看不到遮罩，貼回時先扣掉整體色偏、只貼框內和框附近真的有變的地方。沒下載就退回 Qwen 加遮罩
- 字型：預設全字庫正宋（政府開放資料），`fonts/` 裡沒有的話伺服器啟動時自動下載（63MB）；下載完前先用自動比對
- `server.py`：上傳（HEIC 先用 sips 轉檔）、裁切、打底、呼叫 mflux、邊緣色調校正後貼回
- `index.html`：介面。下方版本樹：每張圖一個節點，從任何一張都能再改出新分支；送出後不用等，工作在背後排隊。工作紀錄存在 ~/Library/Caches/text-swap/jobs.json

Qwen-Image-2.1 授權為 Qwen Research License，僅限非商用。
