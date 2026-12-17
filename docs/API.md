# 本機 API

預設位址：`http://127.0.0.1:8000`。不需登入或 token。啟動後的 [Swagger UI](http://127.0.0.1:8000/docs) 可直接選圖測試；如果網路無法載入 Swagger 的前端資源，改看 [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) 或直接使用 curl。

| 路徑 | 回應 |
|---|---|
| `GET /` | 原圖、分割圖、眼區放大、每隻與跨隻量測表 |
| `GET /check` | 獨立的目視點選複測工具，在瀏覽器處理本機圖片和 JSON |
| `GET /health` | 核對四個檔案的 SHA-256。成功回 `{"weights":"verified","device":"cpu"}`，不等於跑過推論 |
| `GET /api/examples/{image_id}` | 取得原始 JPEG。可選 `555705`、`559366`、`333772`、`39769`、`186483` |
| `POST /api/measure` | 以 `multipart/form-data` 的 `file` 欄位上傳一張照片 |

## 送出一張照片

```bash
curl -fsS -F "file=@samples/555705/image.jpg" http://127.0.0.1:8000/api/measure -o response.json
```

需使用靜態 JPEG 或 PNG，檔案上限 16 MiB，寬高各 32–4096 px，且寬乘高不可超過 1,300 萬。EXIF 方向校正後的圖是所有回傳座標的基準。左右按動物本身定義，鏡射過的照片可能標反。本機只接受一張同時推論，單張最多八個實例。

網頁可先把較大的 JPEG／PNG 轉成量測副本；只有按下「開始量測」才送出。數值、座標、遮罩均對應送到 API 的影像，不對應縮小前的原圖。

瀏覽器可自動接收 gzip 壓縮的結果。用 curl 時可加 `--compressed`，解壓後的 JSON 欄位與影像尺寸不變。

以下節錄 555705 的輸出，省略影像和部分欄位。完整結構見 [schema.py](../metrology/schema.py) 和[實際報告](example/report.json)。

```json
{
  "width": 640,
  "height": 371,
  "unit": "px",
  "status": "ok",
  "warnings": [],
  "animals": [
    {"id": "A", "ipd_px": 45.138048390192196},
    {"id": "B", "ipd_px": 50.711747410382145}
  ],
  "pairs": [{"a": "A", "b": "B", "right_eye_px": 111.69347616875966}]
}
```

- `sha256`：上傳檔案的雜湊。`animals` 按偵測框中心的 x、y 順序編號，只在該張圖有效。
- `body`：身體遮罩。`left` 和 `right` 各有姿態模型的 `seed`、`peak`，通過檢查才有 `segmentation` 和 `center`。`reason` 列出拒測原因。`peak` 並不是機率。
- 每個遮罩的 `mask_png` 都是校正方向後的原尺寸灰階 PNG，Base64 編碼。0 是背景、255 是前景。`box` 為 `[x0,y0,x1,y1]`，兩端像素均包含在內。`area_px` 是前景像素數，`score` 是模型的候選排序分數，不是對照標註後算出的 IoU。
- `ipd_px` 為兩可見眼區質心距離；`pairs` 列出每一對貓的右眼距離。三隻以上時，網頁可點選某一對切換虛線；為避免線條互相遮蔽，靜態 PNG 只在兩隻時畫跨隻虛線。
- API 額外附 `overlay_png`（Base64）和 `csv`（文字）。網頁下載的 `report.json` 與 CLI 報告不重複這兩欄。JSON 保留浮點值、CSV 保留六位小數、網頁顯示兩位。這是排版精度，不代表實際誤差。

例如，用 Python 從 API 回應另存 A 的右眼遮罩：

```python
import base64
import json
from pathlib import Path

report = json.loads(Path("response.json").read_bytes())
right = report["animals"][0]["right"]
if right["segmentation"] is not None:
    Path("right.png").write_bytes(base64.b64decode(right["segmentation"]["mask_png"]))
else:
    print(right["reason"])
```

## 回應狀態

HTTP 200 表示圖片處理完成，不保證每個距離都可量。`ok` 代表至少兩個偵測，且這些偵測的眼區齊全，不保證沒有漏檢。`partial` 代表只得到部分量測，例如只有一隻貓的雙眼。`not_measurable` 表示沒有任何可靠距離。若輸出缺某隻眼，只略過依賴那隻眼的距離。JSON 為 `null`、CSV 為空欄，不用 0 代替。如果兩隻的右眼質心都在兩張右眼遮罩的共同前景中，只拒絕這組跨隻距離；例如 A、B 配對，JSON 的 `warnings` 加入 `shared_right_eye:A:B`，CSV 原因為 `shared_right_eye`。其他距離和遮罩照常保留。

| HTTP | 可能原因 | 處理 |
|---|---|---|
| 413 | 超過 16 MiB | 改傳較小的圖片 |
| 422 | 缺欄位、圖檔損壞、格式或尺寸不符、超過 8 隻，或範例 ID 不存在 | 檢查 `detail`；若先裁切，新的原點會改變 |
| 429 | 另一張圖正在推論 | 依 `Retry-After` 稍後再試 |
| 503 | 權重缺失、校驗失敗或工作階段無法載入 | 執行 `python -m metrology.assets`，重新啟動服務 |

不對外開放這個服務。檔案限制在應用層檢查，若未來開放上傳，還需在反向代理限制請求大小和頻率、加入身分驗證。
