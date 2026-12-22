# smart-rx-vision

A computer vision MVP for automated pill counting and prescription tray verification using **YOLO11n** on Azure Machine Learning.

## Baseline Results (`pill_v1`)
Trained for **5 epochs** at `imgsz=320` (CPU, `Standard_DS3_v2`) on the `medical-pills` dataset (395 train / 112 val, 890 val instances):
- **Precision:** `0.919` | **Recall:** `0.933`
- **mAP@50:** `0.968` | **mAP@50-95:** `0.726`
- **Exact count match (`conf=0.35`):** `69/112` (**61.6%**) | **MAE:** `0.94` pills/image

## Quick Start
```bash
pip install -r requirements.txt
python src/pill_app.py <path/to/image.jpg> <expected_count> --conf 0.35