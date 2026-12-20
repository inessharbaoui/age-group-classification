from pathlib import Path
from collections import Counter

RAW = Path("data/raw")
NAMES = ["adult", "child", "elderly"]  # order from data.yaml
sources = {}

for split in ["train", "valid", "test"]:
    imgs = list((RAW / split / "images").glob("*"))
    labs = list((RAW / split / "labels").glob("*.txt"))
    counts, empty, odd = Counter(), 0, 0
    for f in labs:
        lines = [l.split() for l in f.read_text().splitlines() if l.strip()]
        if not lines:
            empty += 1
        for l in lines:
            if len(l) != 5:
                odd += 1
                continue
            counts[NAMES[int(l[0])]] += 1
    # Roboflow names augmented copies "<original>.rf.<hash>"
    sources[split] = {p.name.split(".rf.")[0] for p in imgs}
    print(f"\n[{split}]")
    print("  images:", len(imgs), "| label files:", len(labs))
    print("  unique source photos:", len(sources[split]))
    print("  empty label files:", empty, "| lines not in 5-value format:", odd)
    print("  boxes per class:", dict(counts))

print("\nSource photos shared between folders:")
print("  train & valid:", len(sources["train"] & sources["valid"]))
print("  train & test :", len(sources["train"] & sources["test"]))
print("  valid & test :", len(sources["valid"] & sources["test"]))