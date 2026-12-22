import sys
from ultralytics import YOLO

WEIGHTS = "runs/detect/runs/pill_v1/weights/best.pt"

def verify_tray(image_path: str, expected_count: int, conf: float = 0.25):
    model = YOLO(WEIGHTS)
    results = model.predict(source=image_path, imgsz=320, conf=conf, verbose=False)
    boxes = results[0].boxes
    detected = len(boxes)

    status = "PASS" if detected == expected_count else "MISMATCH"
    print(f"Image:    {image_path}")
    print(f"Expected: {expected_count} | Detected: {detected} | Status: {status}")

    for i, box in enumerate(boxes, 1):
        score = float(box.conf[0])
        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
        print(f"  Pill {i}: conf={score:.2f}  bbox=[{x1}, {y1}, {x2}, {y2}]")

if __name__ == "__main__":
    img = sys.argv[1]
    expected = int(sys.argv[2])
    verify_tray(img, expected)
