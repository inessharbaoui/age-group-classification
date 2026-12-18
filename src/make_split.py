import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
df = pd.read_csv("results/crops_manifest.csv")

# One group per source photo: a photo can never be in two sets.
# 20 folds of ~5%: 14 -> train (70%), 3 -> valid (15%), 3 -> test (15%)
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
fold_id = pd.Series(-1, index=df.index)
for k, (_, idx) in enumerate(sgkf.split(df, df["label"], df["source"])):
    fold_id.iloc[idx] = k

df["split"] = "train"
df.loc[fold_id.isin([14, 15, 16]), "split"] = "valid"
df.loc[fold_id.isin([17, 18, 19]), "split"] = "test"

tr, va, te = [set(df[df.split == s].source) for s in ["train", "valid", "test"]]
print("Shared source photos (train&valid, train&test, valid&test):",
      [len(tr & va), len(tr & te), len(va & te)])
print("\nCrops per split:")
print(df["split"].value_counts())
print("\nShare per split (%):")
print((df["split"].value_counts(normalize=True) * 100).round(1))
print("\nCrops per split and class:")
print(pd.crosstab(df["split"], df["label"]))
print("\nClass share inside each split (%):")
print((pd.crosstab(df["split"], df["label"], normalize="index") * 100).round(1))
print("\nUnique source photos per split:")
print(df.groupby("split")["source"].nunique())

df.to_csv("results/split_manifest.csv", index=False)
