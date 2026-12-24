from pathlib import Path
from modules.image_preprocessing import load_rgb, preprocess_face
from modules.face_detection import detect_faces
from config import PLAYER_CLASSES

def load_dataset(root, min_images=1):
    root = Path(root)
    available = {p.name: p for p in root.iterdir() if p.is_dir()} if root.exists() else {}
    # Respect the configured target class list and map underscore labels to dataset folder names.
    classes = [name for name in PLAYER_CLASSES if name.replace("_", " ") in available]
    if len(classes) < 2:
        raise ValueError("Dataset needs at least two player folders")
    images, labels, report = [], [], {}
    for label, name in enumerate(classes):
        paths = [p for p in available[name.replace("_", " ")].iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
        good = 0
        for p in paths:
            img = load_rgb(p)
            boxes = detect_faces(img) if img is not None else []
            if len(boxes) != 1: continue
            try: images.append(preprocess_face(img, boxes[0])); labels.append(label); good += 1
            except ValueError: continue
        report[name] = {"valid": good, "found": len(paths)}
    if any(v["valid"] < min_images for v in report.values()):
        raise ValueError(f"Insufficient usable faces per class: {report}")
    return images, labels, classes, report
