import random
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SEED = 42
random.seed(SEED)
ORDER = ["adult", "child", "elderly"]

df = pd.read_csv("results/crops_manifest.csv")
counts = df["label"].value_counts().reindex(ORDER)
sources = df.groupby("label")["source"].nunique().reindex(ORDER)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(ORDER, counts.values, color=["#4C72B0", "#55A868", "#C44E52"])
axes[0].set_title("Number of crops per class")
axes[0].bar_label(axes[0].containers[0])
axes[1].bar(ORDER, sources.values, color=["#4C72B0", "#55A868", "#C44E52"])
axes[1].set_title("Unique source photos per class")
axes[1].bar_label(axes[1].containers[0])
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=150)
plt.close()

n_cols = 8
fig, axes = plt.subplots(3, n_cols, figsize=(16, 7))
for r, label in enumerate(ORDER):
    paths = df[df["label"] == label]["crop_path"].tolist()
    picks = random.sample(paths, min(n_cols, len(paths)))
    for c in range(n_cols):
        ax = axes[r][c]
        ax.axis("off")
        if c < len(picks):
            img = cv2.cvtColor(cv2.imread(picks[c]), cv2.COLOR_BGR2RGB)
            ax.imshow(cv2.resize(img, (128, 128)))
        if c == 0:
            ax.set_title(label, loc="left", fontsize=12)
plt.tight_layout()
plt.savefig("results/examples_grid.png", dpi=120)
plt.close()

stats = df.groupby("label")[["w", "h"]].describe().round(1)
with open("results/crop_stats.txt", "w") as f:
    f.write("Crops per class:\n" + counts.to_string() + "\n\n")
    f.write("Unique source photos per class:\n" + sources.to_string() + "\n\n")
    f.write("Crop size statistics (pixels):\n" + stats.to_string() + "\n")
print(open("results/crop_stats.txt").read())
