import csv
from collections import Counter
from pathlib import Path
import cv2

RAW = Path("data/raw")
OUT = Path("data/crops")
NAMES = ["adult", "child", "elderly"]  # order from data.yaml
MIN_SIZE = 32  # minimum crop width and height in pixels

for n in NAMES:
    (OUT / n).mkdir(parents=True, exist_ok=True)

rows = []
stats = Counter()
counter = Counter()

for split in ["train", "valid", "test"]:
    img_dir = RAW / split / "images"
    lab_dir = RAW / split / "labels"
    for img_path in sorted(img_dir.iterdir()):
        lab_path = lab_dir / (img_path.stem + ".txt")
        if not lab_path.exists():
            stats["missing_label_file"] += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            stats["unreadable_image"] += 1
            continue
        H, W = img.shape[:2]
        source = img_path.stem.split(".rf.")[0]
        lines = [l.split() for l in lab_path.read_text().splitlines() if l.strip()]
        for parts in lines:
            cls = int(parts[0])
            vals = [float(v) for v in parts[1:]]
            if len(vals) == 4:
                xc, yc, w, h = vals
                x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
                stats["box_lines"] += 1
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                xs, ys = vals[0::2], vals[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                stats["polygon_lines"] += 1
            else:
                stats["bad_lines"] += 1
                continue
            px1 = max(0, int(round(x1 * W)))
            py1 = max(0, int(round(y1 * H)))
            px2 = min(W, int(round(x2 * W)))
            py2 = min(H, int(round(y2 * H)))
            if (px2 - px1) < MIN_SIZE or (py2 - py1) < MIN_SIZE:
                stats["too_small_skipped"] += 1
                continue
            label = NAMES[cls]
            counter[label] += 1
            fname = f"{label}_{counter[label]:05d}.jpg"
            cv2.imwrite(str(OUT / label / fname), img[py1:py2, px1:px2],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "crop_path": str(OUT / label / fname).replace("\\", "/"),
                "label": label, "orig_split": split, "source": source,
                "image": img_path.name,
                "x1": px1, "y1": py1, "x2": px2, "y2": py2,
                "w": px2 - px1, "h": py2 - py1,
            })

Path("results").mkdir(exist_ok=True)
with open("results/crops_manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("Line statistics:", dict(stats))
print("Crops per class:", dict(counter), "| total:", sum(counter.values()))
per_split = Counter((r["orig_split"], r["label"]) for r in rows)
for split in ["train", "valid", "test"]:
    print(split, {n: per_split[(split, n)] for n in NAMES})
for n in NAMES:
    print("Unique source photos for", n, ":", len({r["source"] for r in rows if r["label"] == n}))
