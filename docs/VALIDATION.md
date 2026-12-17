# 量測結果與失敗案例

5 張雙貓照共有 12 段眼距可比對，程式量到 **7 段**（同一隻貓的雙眼 5/8、兩隻貓的右眼 2/4）。這 7 段的 MAE 為 **0.73 px**，RMSE 為 **0.83 px**。其餘 5 段未量到，不計入誤差。

## 參考值怎麼來的？

身體輪廓使用 COCO 的實例分割標註。先依身體遮罩的重疊程度配對同一隻貓（IoU ≥ 0.5），再逐眼比對。

COCO 沒有貓眼標註。另用 AI 輔助，只看原圖[描出可見眼區](../samples/555705/reference.json)：包括瞳孔、虹膜與眼內反光，不含眼皮和毛髮。將標註的多邊形填滿，取遮罩中心，再計算兩個中心的距離。這就是眼距的參考值。

標註時未看模型輸出，也沒有記錄 AI 型號或版本。眼區未經人工複核，誤差只反映程式和這份參考標註的差異，無法推論新照片的準確度。

| 項目 | 可比對數量 | 平均 IoU |
| --- | ---: | ---: |
| 身體輪廓 | 9 / 10 隻 | 0.789 |
| 眼區 | 12 / 16 個可見眼區 | 0.781 |

## 正面照：三段都量到

![555705 兩隻貓的身體輪廓、眼區與三段量測線](example/overlay.png)

| [原圖 555705](../samples/555705/image.jpg) | 參考值 | 模型量測 | 絕對誤差 |
| --- | ---: | ---: | ---: |
| A 雙眼 | 46.44 px | 45.14 px | 1.30 px |
| B 雙眼 | 51.94 px | 50.71 px | 1.23 px |
| A、B 右眼 | 112.30 px | 111.69 px | 0.61 px |

另一張 115378 也量到三段，誤差都不到 1 px。但 A 的身體輪廓連到床單，IoU 只有 0.585。眼距接近參考值，不代表身體也切得準。

## 哪五段沒量到？

| [重疊 · 333772](../samples/333772/image.jpg) | [反光 · 186483](../samples/186483/image.jpg) |
| :---: | :---: |
| ![兩隻貓重疊，模型只框出一隻](demo/333772-overlay.jpg) | ![前方 B 的右眼未通過分割，後方 A 仍有雙眼連線](demo/186483-overlay.jpg) |

**重疊，少了 3 段。** 偵測器的候選框集中在同一個區域，沒分出第二隻。留下那隻有右眼點，但右眼遮罩最高分 0.644，未達 0.70。

**反光，少了 2 段。** 前方 B 的右眼有反光；模型找到了右眼點，但三個遮罩候選都沒包住該點。只量到後方 A 的雙眼（35.70 px）。

## 看不清楚時，應該留空

![39769 兩隻貓都能分出身體，眼睛看不清楚](demo/39769-overlay.jpg)

[39769](../samples/39769/image.jpg) 的眼睛閉著或被擋住，原圖也無法標出可靠的參考值。程式沒有報出距離，這張不算在前面的 12 段內。

[逐張數據](metrics/refined.json) · [評估程式](../tools/evaluate.py)

## 多物種實驗

網頁與 API 預設只處理貓。下列實驗用同一組模型測其他物種，沒有眼區參考標註，不納入上面的誤差。

| 原圖 | 分割與量測 |
| :---: | :---: |
| ![兩匹側臉的馬](additional-demos/images/118209.jpg)<br>雙馬 · [118209](additional-demos/results/118209-research.json) | ![兩匹馬只繪出右眼遮罩](additional-demos/images/118209-overlay.png)<br>兩匹馬都有左右眼候選點，但兩個左眼遮罩未通過。只量到右眼間距 244.46 px。 |
| ![兩隻灰熊](additional-demos/images/20247.jpg)<br>雙熊 · [20247](additional-demos/results/20247-research.json) | ![A 只有右眼遮罩，B 有雙眼遮罩](additional-demos/images/20247-overlay.png)<br>A 的左眼點有找到，遮罩未通過。B 雙眼 28.38 px，右眼間距 385.35 px。 |
| ![一白一黑兩隻羊](additional-demos/images/397639.jpg)<br>雙羊 · [397639](additional-demos/results/397639-research.json) | ![只留白羊右眼遮罩，無眼距](additional-demos/images/397639-overlay.png)<br>兩隻都有眼睛候選點，只有白羊右眼的遮罩通過，未報距離。 |
| ![公園裡的兩隻狗](additional-demos/images/277623.jpg)<br>雙狗 · [277623](additional-demos/results/277623-research.json) | ![A 的右眼遮罩未通過](additional-demos/images/277623-overlay.png)<br>A 有右眼候選點，遮罩沒通過。只量到 B 的雙眼 29.46 px。 |
| ![室內兩隻狗](additional-demos/images/173350.jpg)<br>雙狗 · [173350](additional-demos/results/173350-research.json) | ![B 在眼點檢查階段被擋下](additional-demos/images/173350-overlay.png)<br>B 的眼點分數沒過門檻，沒有進到眼區分割。只量到 A 的雙眼 46.73 px。 |
| ![長頸鹿、斑馬與鶴](additional-demos/images/161762.jpg)<br>多種動物 · [161762](additional-demos/results/161762-research.json) | ![七個身體輪廓，沒有眼距](additional-demos/images/161762-overlay.png)<br>分出 7 隻，漏掉 1 隻鳥。哺乳類的眼點太近或分數過低；鳥只做身體分割。 |

[貓狗鳥同框 456438 原圖](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000456438.jpg) · [偵測框示意](additional-demos/456438-detections.svg) · [模型輸出](additional-demos/results/456438-research.json)：只量到狗的雙眼（44.89 px），無跨隻右眼間距。

## 後續改進

1. **先複核眼區標註**：由兩人各自看原圖描出眼區，不看模型結果，再核對有分歧的部分。辨識不清的眼睛保留為不可量測。
2. **分開處理漏檢和分割失敗**：333772 的兩隻貓重疊，可測試分區偵測能否找回第二隻貓。186483 已找到眼點卻沒切出眼區，可比較目前的雙眼裁切和從原圖逐眼裁切。遮罩不可靠時仍留空，不用眼點替代。
3. **固定測試集再比較**：另留一批不參與調整的照片，按物種、光線和遮擋情況分組。各組分別統計量測覆蓋率（量到的段數／有參考值的段數），記錄失敗發生在偵測、眼點定位或眼區分割。只在各版本都量到的距離上比較 MAE 和 RMSE。
