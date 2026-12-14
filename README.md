# text-swap

本機換圖中文字。拖圖進網頁 → macOS Vision 偵測字框 → 點框填新字 → 只把框起來的區塊交給 Qwen-Image-2.1-Turbo（mflux 4-bit）重畫，貼回原圖。

啟動：`swaptext`（~/.local/bin/swaptext），開 http://localhost:5197

- `ocr.swift`：Vision 文字辨識，第一次用 `swiftc -O ocr.swift -o ocr` 編譯
- `server.py`：上傳（HEIC 先用 sips 轉檔）、裁切＋遮罩、呼叫 mflux、邊緣色調校正後貼回
- `index.html`：介面

模型授權為 Qwen Research License，僅限非商用。
