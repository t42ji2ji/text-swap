import Vision
import Foundation

// 用法：ocr <圖片>；輸出 JSON 陣列，座標為 0–1、左上為原點
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.recognitionLanguages = ["zh-Hant", "zh-Hans", "en-US"]
req.usesLanguageCorrection = true
try VNImageRequestHandler(url: url).perform([req])
var out: [[String: Any]] = []
for o in req.results ?? [] {
    guard let c = o.topCandidates(1).first else { continue }
    let b = o.boundingBox
    // 讀字方向（左上→右上），影像座標 y 朝下
    let dx = o.topRight.x - o.topLeft.x, dy = -(o.topRight.y - o.topLeft.y)
    out.append(["text": c.string, "conf": c.confidence, "x": b.minX, "y": 1 - b.maxY, "w": b.width, "h": b.height, "dx": dx, "dy": dy])
}
print(String(data: try JSONSerialization.data(withJSONObject: out), encoding: .utf8)!)
