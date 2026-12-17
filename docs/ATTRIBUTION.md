# 資料與模型來源

## 照片與標註

COCO 2017 的 [使用條款](https://cocodataset.org/dataset/termsofuse.htm) 將資料標註與照片分開。實例標註沿用 COCO Consortium 的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，照片依每張 Flickr 原作授權。以下的 `image.jpg` 來自 COCO 圖片桶，沒有預畫眼點或輪廓。

| COCO ID | 作者及作品 | 授權 | 隨附 |
|---|---|---|---|
| [555705](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000555705.jpg) | [Hery Zo Rakotondramanana, *cats over shoes ...*](https://www.flickr.com/photos/saveoursmile/5808419943/) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | 原圖、範例結果 |
| [333772](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000333772.jpg) | [Michael Gorzka, *G4 flat panel iMac - kitchen computer*](https://www.flickr.com/photos/mac-minimalist/4212612461/) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | 原圖、疊圖 |
| [39769](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000039769.jpg) | [DocChewbacca, *Cats and remote controllers*](https://www.flickr.com/photos/st3f4n/210383891/) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | 原圖、疊圖 |
| [186483](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000186483.jpg) | [Rob Marquardt, *Remember that time a squirrel went walking across the roof…*](https://www.flickr.com/photos/sometoast/5006003438/) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | 原圖、疊圖 |
| [115378](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000115378.jpg) | [Flickr 7595562232](https://www.flickr.com/photo.gne?id=7595562232)，無法確認原作者 | COCO 授權欄 5，記載為 CC BY-SA 2.0 | 不附照片、裁切圖或疊圖 |
| [559366](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000559366.jpg) | [Jason Grote, *Cats on desk 2*](https://www.flickr.com/photos/jasongrote/78234543/) | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | 原圖、疊圖 |

`docs/example/overlay.png` 是在 555705 上加上遮罩、文字、框線和量測標記的衍生影像，依 [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) 提供。docs/demo/333772-overlay.jpg、docs/demo/39769-overlay.jpg、docs/demo/186483-overlay.jpg 是原圖加上程式輸出的輪廓及量測標記後縮小的預覽圖，分別依表中該張原照的授權提供。散布時保留對應署名、來源、修改說明與授權。這些影像授權不涵蓋程式碼。

`docs/demo/559366/overlay.png` 為 COCO 559366 原圖加上程式輸出的輪廓、眼區與量測線，沿用原圖授權。

每個 `samples/<id>/coco.json` 只保留原始影像資訊、授權欄及該張的貓實例標註。可從 [COCO 2017 標註壓縮檔](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) 解壓後重建：

```bash
python -m tools.extract_coco /path/to/annotations/instances_val2017.json
python -m tools.extract_coco /path/to/annotations/instances_train2017.json
```

此步驟不是執行條件；完整 train JSON 較大，讀取時需額外記憶體。`reference.json` 另含原圖雜湊與 AI 輔助目視描出的眼區多邊形，並非 COCO 的動物關鍵點標註。範例資料的使用方式見[驗證紀錄](VALIDATION.md)。

## 其他動物 Demo

[圖集](additional-demos/README.md)隨附八張 COCO 原圖（JPG）。疊圖（PNG）加上輪廓、編號及量測線，按各自原圖的相同授權提供，不影響程式碼授權。

- 雙狗 #245953：[That was fun but now it's time to go](https://www.flickr.com/photos/gerrybrush/8714800962)，Gerry Brush，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。
- 雙羊 #397639：[20110521-P5216615](https://www.flickr.com/photos/martinrobson/5743641461)，Martin Robson，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。
- 長頸鹿、斑馬、鶴 [COCO #161762 原圖](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000161762.jpg)：[Giraffes, Zebras and Cranes](https://www.flickr.com/photos/ronmacphotos/9687117767/)，Ronnie Macdonald，[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。
- 雙狗 [COCO #277623](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000277623.jpg)：[Two dogs at a park bench](https://www.flickr.com/photos/runneralan/2325824760/)，Alan Kotok，[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。
- 雙狗 [COCO #173350](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000173350.jpg)：[Lucky and Mocha Bathroom](https://www.flickr.com/photos/shihtzu-lucky-kaseyanne-schmidty/313090696/)，Schmidty，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。
- 雙馬 [COCO #118209](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000118209.jpg)：[Horses 1 & 2](https://www.flickr.com/photos/anemoneprojectors/4953441455/)，Peter O'Connor aka anemoneprojectors，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。
- 雙熊 [COCO #20247](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000020247.jpg)：[Grizzly Bear Cubs](https://www.flickr.com/photos/denalinps/6473127891)，Denali National Park and Preserve，[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)。
- 貓狗 [COCO #451843](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000451843.jpg)：[A cat ,a dog](https://www.flickr.com/photos/cnlyong/2982384735/)，West Zest，[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。
- 貓狗鳥 #456438：[Flickr 出處](https://www.flickr.com/photo.gne?id=6800351130)，COCO 記載 CC BY-NC-SA 2.0，只附原圖連結與模型輸出資料，不轉載圖片或疊圖。

## 預訓練模型

`python -m metrology.assets` 下載以下檔案；[程式](../metrology/assets.py)列出檔名、完整下載網址和校驗值。專案與原始碼壓縮檔都不含權重。Docker 預設在本機建置時下載，不對外發布建好的映像檔。

| 模型 | 來源、用途 | 授權資料 |
|---|---|---|
| YOLOX-S | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) 的 `object_detection_yolox_2022nov.onnx`。依 [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) 解碼多尺度偵測框。 | [此模型目錄的 Apache 2.0 授權](https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/LICENSE) |
| RTMPose-m | [OpenMMLab](https://github.com/open-mmlab/mmpose/tree/main/configs/animal_2d_keypoint/rtmpose/ap10k) 的 AP-10K 256×256 版本；[RTMLib 模型清單](https://github.com/Tau-J/rtmlib) 和 [MMPose 關鍵點順序](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py)。下載壓縮檔後只取 `end2end.onnx`。 | [MMPose 專案 Apache 2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE)；[AP-10K 資料集](https://github.com/AlexTheBad/AP-10K) 另有授權 |
| EfficientSAM ViT-T | [Yformer / EfficientSAM](https://github.com/yformer/EfficientSAM) 的 [encoder、decoder](https://github.com/yformer/EfficientSAM/tree/main/weights)，以偵測框和眼部局部框產生遮罩。 | [EfficientSAM 專案 Apache 2.0](https://github.com/yformer/EfficientSAM/blob/main/LICENSE) |

上游程式的授權不必然等於每一份訓練資料或權重的授權。若要轉發權重、散布容器或改作商用，請另核對各來源的條款。
