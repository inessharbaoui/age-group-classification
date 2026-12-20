import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import hog

SIZE = 128
SEED = 42
CLASSES = ["adult", "child", "elderly"]
df = pd.read_csv("results/split_manifest.csv")

def preprocess(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.medianBlur(img, 3)  # reduces salt-and-pepper noise

def hog_features(img, visualize=False):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys", visualize=visualize)

def color_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for ch, rng in enumerate([180, 256, 256]):
        h = cv2.calcHist([hsv], [ch], None, [16], [0, rng]).flatten()
        out.append(h / h.sum())
    return np.concatenate(out)

X_hog, X_col, bad = [], [], 0
keep = []
for i, row in df.iterrows():
    img = cv2.imread(row["crop_path"])
    if img is None:
        bad += 1
        continue
    img = preprocess(row["crop_path"])
    X_hog.append(hog_features(img))
    X_col.append(color_hist(img))
    keep.append(i)
    if len(keep) % 2000 == 0:
        print("processed", len(keep), flush=True)

d = df.loc[keep].reset_index(drop=True)
X_hog = np.array(X_hog, dtype=np.float32)
X_col = np.array(X_col, dtype=np.float32)
y = d["label"].map({c: k for k, c in enumerate(CLASSES)}).values
split = d["split"].values
np.savez_compressed("data/features.npz", X_hog=X_hog, X_col=X_col, y=y, split=split)

print("Unreadable images skipped:", bad)
print("HOG matrix  :", X_hog.shape, "| color matrix:", X_col.shape)
print("HOG range   : %.3f to %.3f" % (X_hog.min(), X_hog.max()))
print("Color sums per image (should be 3.0):", float(X_col.sum(axis=1).mean()))
print("NaN values  :", int(np.isnan(X_hog).sum() + np.isnan(X_col).sum()))
for s in ["train", "valid", "test"]:
    print(s, int((split == s).sum()))

# Example figure for the report: original, preprocessed, HOG
rng = np.random.RandomState(SEED)
fig, ax = plt.subplots(3, 3, figsize=(8, 10))
for r, c in enumerate(CLASSES):
    p = d[(d.label == c) & (d.split == "train")]["crop_path"].values
    path = p[rng.randint(len(p))]
    orig = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    pre = preprocess(path)
    _, vis = hog_features(pre, visualize=True)
    ax[r][0].imshow(orig); ax[r][0].set_title(c + " - original")
    ax[r][1].imshow(cv2.cvtColor(pre, cv2.COLOR_BGR2RGB)); ax[r][1].set_title("128x128, denoised")
    ax[r][2].imshow(vis, cmap="gray"); ax[r][2].set_title("HOG")
    for a in ax[r]:
        a.axis("off")
plt.tight_layout()
plt.savefig("results/preprocessing_example.png", dpi=130)
