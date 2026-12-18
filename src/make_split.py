import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
df = pd.read_csv("results/crops_manifest.csv")

# Each source photo gets one group id, so no photo can appear in two sets
groups = df["source"]
y = df["label"]

# Step 1: ~70% train vs ~30% rest (3 folds -> 1 fold held out is ~33%, so use 10 folds)
sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
folds = list(sgkf.split(df, y, groups))
fold_id = pd.Series(-1, index=df.index)
for k, (_, test_idx) in enumerate(folds):
    fold_id.iloc[test_idx] = k

# 10 folds of ~10%: 7 folds -> train, 1.5 -> valid, 1.5 -> test
# Use folds 0-6 as train, 7 as valid, 8-9 as test, then rebalance below
df["split"] = "train"
df.loc[fold_id == 7, "split"] = "valid"
df.loc[fold_id.isin([8, 9]), "split"] = "test"

# Sanity checks
leak = (
    set(df[df.split == "train"].source) & set(df[df.split == "valid"].source),
    set(df[df.split == "train"].source) & set(df[df.split == "test"].source),
    set(df[df.split == "valid"].source) & set(df[df.split == "test"].source),
)
print("Shared source photos (train&valid, train&test, valid&test):", [len(s) for s in leak])
print("\nCrops per split:")
print(df["split"].value_counts())
print("\nShare per split (%):")
print((df["split"].value_counts(normalize=True) * 100).round(1))
print("\nCrops per split and class:")
print(pd.crosstab(df["split"], df["label"]))
print("\nUnique source photos per split:")
print(df.groupby("split")["source"].nunique())

df.to_csv("results/split_manifest.csv", index=False)
