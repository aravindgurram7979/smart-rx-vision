import argparse, json
from pathlib import Path
from ultralytics import YOLO

def analyze_tray(image_path, expected_count, weights="runs/detect/runs/pill_v1/weights/best.pt", conf=0.35, imgsz=320):
    res = YOLO(weights).predict(source=image_path, imgsz=imgsz, conf=conf, save=True, project="runs/pill_app", name=Path(image_path).stem, exist_ok=True, verbose=False)[0]
    dets = [{"id": i, "confidence": round(float(b.conf[0]), 3), "bbox_xyxy": [round(v, 1) for v in b.xyxy[0].tolist()]} for i, b in enumerate(res.boxes, 1)]
    diff = len(dets) - expected_count
    return {"image": image_path, "status": "PASS" if diff == 0 else "MISMATCH", "expected_count": expected_count, "detected_count": len(dets), "difference": diff, "conf_threshold": conf, "annotated_image": str(Path(res.save_dir) / Path(image_path).name), "detections": dets}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("expected", type=int)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--weights", default="runs/detect/runs/pill_v1/weights/best.pt")
    p.add_argument("--imgsz", type=int, default=320)
    a = p.parse_args()
    print(json.dumps(analyze_tray(a.image, a.expected, a.weights, a.conf, a.imgsz), indent=2))
