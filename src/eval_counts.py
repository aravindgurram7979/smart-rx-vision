import glob
import os
from pathlib import Path
from ultralytics import YOLO

WEIGHTS = "runs/detect/runs/pill_v1/weights/best.pt"
IMG_DIR = "smart-rx-vision/datasets/medical-pills/images/val"
LBL_DIR = "smart-rx-vision/datasets/medical-pills/labels/val"

model = YOLO(WEIGHTS)
images = sorted(glob.glob(f"{IMG_DIR}/*.*"))

exact = 0
total_err = 0
mismatches = []

for img_path in images:
    stem = Path(img_path).stem
    lbl_path = os.path.join(LBL_DIR, f"{stem}.txt")
    expected = sum(1 for line in open(lbl_path) if line.strip()) if os.path.exists(lbl_path) else 0

    res = model.predict(source=img_path, imgsz=320, conf=0.25, verbose=False)[0]
    detected = len(res.boxes)
    err = abs(detected - expected)
    total_err += err

    if err == 0:
        exact += 1
    else:
        mismatches.append((err, expected, detected, Path(img_path).name))

n = len(images)
print(f"Images evaluated: {n}")
print(f"Exact count match: {exact}/{n} ({exact / n * 100:.1f}%)")
print(f"Mean absolute error: {total_err / n:.2f} pills/image")

mismatches.sort(reverse=True)
if mismatches:
    print("\nTop 5 mismatches:")
    for err, exp, det, name in mismatches[:5]:
        print(f"  {name}: expected={exp}, detected={det} (off by {err})")
