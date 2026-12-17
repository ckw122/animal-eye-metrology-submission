# 動物眼距量測

## 專案介紹

用 COCO 2017 的雙貓照片分割身體和眼區，量測各自的雙眼間距，以及兩隻貓的右眼間距。

## Demo

| 原圖 | 分割與量測 |
| :---: | :---: |
| ![雙貓正面照](samples/555705/image.jpg)<br>雙貓 · COCO 555705 | ![雙貓身體、眼區與量測線](docs/example/overlay.png)<br>雙眼 A 45.14、B 50.71 px；右眼間距 111.69 px |
| ![雙狗正面照](docs/additional-demos/images/245953.jpg)<br>雙狗 · COCO 245953（多物種實驗） | ![雙狗身體、眼區與量測線](docs/additional-demos/images/245953-overlay.png)<br>雙眼 A 34.17、B 28.56 px；右眼間距 195.87 px |
| ![書桌上的兩隻貓](samples/559366/image.jpg)<br>雙貓 · COCO 559366 | ![兩隻貓的身體及眼區，中間有右眼連線](docs/demo/559366/overlay.png)<br>雙眼 A 29.68、B 22.66 px；右眼間距 139.89 px |
| ![同一張照片中的貓和狗](docs/additional-demos/images/451843.jpg)<br>貓與狗 · COCO 451843（多物種實驗） | ![貓與狗各自的身體和四個眼區，虛線連接兩隻的右眼](docs/additional-demos/images/451843-overlay.png)<br>貓雙眼 39.60、狗雙眼 54.51 px；兩隻右眼間距 264.92 px |

[失敗案例與驗證結果](docs/VALIDATION.md)

## 技術棧說明

Python 3.12、FastAPI、ONNX Runtime（CPU）、OpenCV、NumPy。網頁和 API 預設只處理貓。

![系統架構圖](docs/architecture.svg)

## 本地運行步驟

需 Python 3.12。在專案根目錄執行下列指令；首次下載模型約 132 MB。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m metrology.assets
.\.venv\Scripts\python.exe -m uvicorn metrology.api:app --host 127.0.0.1 --port 8000
```

**Linux**

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m metrology.assets
./.venv/bin/python -m uvicorn metrology.api:app --host 127.0.0.1 --port 8000
```

開啟 <http://127.0.0.1:8000>，選「雙貓正面」→「開始量測」。

- [測試資料 CSV](samples/offline.csv)：批次測試用的 4 張照片。
- [量測結果 CSV](docs/example/measurements.csv)：每列一段距離。
- [完整結果 JSON](docs/example/report.json)：包含眼睛座標、遮罩和未量到的原因。

## Docker 部署指令

```bash
docker compose up -d --build
```

停止服務用 `docker compose down`。

若要調整本機連接埠（`PORT`）或推論執行緒數（`ORT_THREADS`），將 [.env.example](.env.example) 複製為 `.env` 後修改。

## API 文件連結

[API 說明與 curl 範例](docs/API.md)。啟動服務後，可在 [Swagger UI](http://127.0.0.1:8000/docs) 上傳照片，測試 `POST /api/measure`。

## 測試帳號資訊

無需登入。

## 模型選擇

使用三個預訓練模型：

- **YOLOX-S**：先框出每隻貓，避免把不同貓的眼睛配在一起。
- **RTMPose-m（AP-10K）**：定位左右眼，供下一步裁切眼區。
- **EfficientSAM ViT-T**：依給定範圍分割，同一模型可產生身體和眼區遮罩。

## 量測與驗證

### 量測

把眼區遮罩內的 x、y 座標分別取平均，得到眼睛中心。同一隻貓取左右眼；兩隻貓之間則各取右眼。左右以貓本身為準。

兩個中心的直線距離，單位是原圖像素（px）：

```math
d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}
```

### 驗證

- **身體輪廓**：以 [COCO 2017 的實例分割標註](samples/555705/coco.json) 作為身體輪廓的真值（ground truth）。
- **眼區與眼距**：COCO 沒有貓眼標註。[參考眼區](samples/555705/reference.json)由 AI 輔助標註，只看原圖，不看模型輸出。這些標註未經人工複核，不是真值。取參考遮罩的中心，用同一方法算出參考眼距。

**輪廓重疊**　P 是模型遮罩，G 是對應的標註遮罩；|A| 是 A 的像素數。

```math
\mathrm{IoU} = \frac{|P \cap G|}{|P \cup G|} \qquad \mathrm{Dice} = \frac{2|P \cap G|}{|P|+|G|}
```

**眼距誤差**　eᵢ 是第 i 段的量測值減參考值；n 是兩邊都有值的段數。

```math
\mathrm{MAE} = \frac{\sum_{i=1}^{n}|e_i|}{n} \qquad \mathrm{RMSE} = \sqrt{\frac{\sum_{i=1}^{n}e_i^2}{n}}
```

5 張雙貓照共有 12 段可比對，程式量到其中 7 段。這 7 段的 MAE 為 0.73 px，RMSE 為 0.83 px。[逐張結果與失敗分析](docs/VALIDATION.md)
