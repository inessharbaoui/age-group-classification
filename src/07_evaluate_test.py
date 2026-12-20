import ast
import json
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score,
                             precision_recall_fscore_support, classification_report)

SEED = 42
CLASSES = ["adult", "child", "elderly"]
z = np.load("data/features.npz", allow_pickle=True)
y, split = z["y"], z["split"]
sets = {"hog": z["X_hog"], "color": z["X_col"],
        "hog+color": np.hstack([z["X_hog"], z["X_col"]])}
tr, te = split == "train", split == "test"

def build(name, p):
    if name == "knn":
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=p["k"], metric=p["metric"],
                                                  algorithm="brute", n_jobs=-1))
    if name == "tree":
        return DecisionTreeClassifier(max_depth=p["max_depth"], criterion=p["criterion"],
                                      random_state=SEED)
    return GaussianNB(var_smoothing=p["var_smoothing"])

# Best hyperparameters per model and feature set, chosen on the validation set only
tun = pd.read_csv("results/tuning_results.csv")
tun["p"] = tun["params_str"].apply(ast.literal_eval)
best_cfg = json.load(open("results/best_params.json"))

rows, preds = [], {}
for name in ["knn", "tree", "nb"]:
    for feat in sets:
        s = tun[(tun.model == name) & (tun.features == feat)].sort_values("macro_f1", ascending=False)
        p = s.iloc[0]["p"]
        X = sets[feat]
        m = build(name, p).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        pr, rc, f1, _ = precision_recall_fscore_support(y[te], pred, labels=[0, 1, 2], zero_division=0)
        rows.append(dict(model=name, features=feat, params=str(p),
                         val_macro_f1=round(s.iloc[0]["macro_f1"], 4),
                         test_accuracy=accuracy_score(y[te], pred),
                         test_macro_f1=f1_score(y[te], pred, average="macro"),
                         **{"precision_" + c: pr[i] for i, c in enumerate(CLASSES)},
                         **{"recall_" + c: rc[i] for i, c in enumerate(CLASSES)},
                         **{"f1_" + c: f1[i] for i, c in enumerate(CLASSES)}))
        preds[(name, feat)] = pred
        if feat == best_cfg[name]["features"]:
            joblib.dump(m, "data/model_%s.joblib" % name)

res = pd.DataFrame(rows)
res.round(4).to_csv("results/test_metrics.csv", index=False)

print("=== TEST SET: all combinations (hyperparameters chosen on validation) ===")
print(res[["model", "features", "val_macro_f1", "test_accuracy", "test_macro_f1"]]
      .round(3).to_string(index=False))

print("\n=== FINAL MODELS (best features per model, chosen on validation) ===")
final = {}
for name in ["knn", "tree", "nb"]:
    feat = best_cfg[name]["features"]
    final[name] = (feat, preds[(name, feat)])
    print("\n--- %s | features=%s | params=%s ---" % (name, feat, best_cfg[name]["params"]))
    print(classification_report(y[te], preds[(name, feat)], target_names=CLASSES, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y[te], preds[(name, feat)]))

titles = {"knn": "KNN", "tree": "Decision tree", "nb": "GaussianNB"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, name in zip(ax, ["knn", "tree", "nb"]):
    feat, pred = final[name]
    cm = confusion_matrix(y[te], pred)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([["%d\n(%.0f%%)" % (cm[i, j], 100 * cmn[i, j]) for j in range(3)] for i in range(3)])
    sns.heatmap(cmn, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=CLASSES, yticklabels=CLASSES, ax=a)
    a.set_title("%s (%s)\nF1 macro = %.3f" % (titles[name], feat, f1_score(y[te], pred, average="macro")))
    a.set_xlabel("Predicted"); a.set_ylabel("True")
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=130)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))
w = 0.25
cols = ["f1_adult", "f1_child", "f1_elderly", "test_macro_f1"]
names = ["F1 adult", "F1 child", "F1 elderly", "F1 macro"]
for k, name in enumerate(["knn", "tree", "nb"]):
    feat = best_cfg[name]["features"]
    r = res[(res.model == name) & (res.features == feat)].iloc[0]
    vals = [r[c] for c in cols]
    b = ax.bar(np.arange(4) + (k - 1) * w, vals, w, label="%s (%s)" % (titles[name], feat))
    ax.bar_label(b, fmt="%.2f", fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(names)
ax.set_ylim(0, 1); ax.set_ylabel("Test score"); ax.legend(fontsize=8)
ax.set_title("Test-set comparison of the three models")
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=130)
