import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score

SEED = 42
z = np.load("data/features.npz", allow_pickle=True)
y, split = z["y"], z["split"]
sets = {
    "hog": z["X_hog"],
    "color": z["X_col"],
    "hog+color": np.hstack([z["X_hog"], z["X_col"]]),
}
tr, va = split == "train", split == "valid"

rows = []

def evaluate(model_name, feat, params, model, label):
    X = sets[feat]
    t0 = time.time()
    model.fit(X[tr], y[tr])
    pred = model.predict(X[va])
    f1 = f1_score(y[va], pred, average="macro")
    acc = accuracy_score(y[va], pred)
    rows.append(dict(model=model_name, features=feat, params=params,
                     accuracy=acc, macro_f1=f1))
    print("%-5s %-10s %-28s acc=%.3f macroF1=%.3f (%.0fs)"
          % (model_name, feat, label, acc, f1, time.time() - t0), flush=True)

for feat in sets:
    for k in [1, 3, 5, 7, 9, 11, 15, 21, 31]:
        for metric in ["euclidean", "manhattan"]:
            m = make_pipeline(StandardScaler(),
                              KNeighborsClassifier(n_neighbors=k, metric=metric,
                                                   algorithm="brute", n_jobs=-1))
            evaluate("knn", feat, dict(k=k, metric=metric), m, "k=%d %s" % (k, metric))

for feat in sets:
    for crit in ["gini", "entropy"]:
        for depth in [3, 5, 8, 10, 15, 20, None]:
            m = DecisionTreeClassifier(max_depth=depth, criterion=crit, random_state=SEED)
            evaluate("tree", feat, dict(max_depth=depth, criterion=crit), m,
                     "depth=%s %s" % (depth, crit))

for feat in sets:
    for vs in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0]:
        evaluate("nb", feat, dict(var_smoothing=vs), GaussianNB(var_smoothing=vs),
                 "var_smoothing=%g" % vs)

res = pd.DataFrame(rows)
res["params_str"] = res["params"].astype(str)
res.drop(columns="params").to_csv("results/tuning_results.csv", index=False)

best = {}
print("\n=== Best configuration per model (validation macro-F1) ===")
for name in ["knn", "tree", "nb"]:
    r = res[res.model == name].sort_values("macro_f1", ascending=False).iloc[0]
    best[name] = dict(features=r["features"], params=r["params"],
                      macro_f1=float(r["macro_f1"]), accuracy=float(r["accuracy"]))
    print(name, best[name])
json.dump(best, open("results/best_params.json", "w"), indent=2)

print("\n=== Best macro-F1 per model and feature set ===")
print(res.groupby(["model", "features"])["macro_f1"].max().round(3).unstack())

# Figure: validation curves
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for feat in sets:
    for metric, ls in [("euclidean", "-"), ("manhattan", "--")]:
        s = res[(res.model == "knn") & (res.features == feat)]
        s = s[s.params.apply(lambda p: p["metric"] == metric)]
        ax[0].plot([p["k"] for p in s.params], s.macro_f1, ls, marker="o",
                   label="%s, %s" % (feat, metric))
ax[0].set_xlabel("k"); ax[0].set_ylabel("Validation macro-F1"); ax[0].set_title("KNN")
ax[0].legend(fontsize=7)

depths = [3, 5, 8, 10, 15, 20, None]
for feat in sets:
    for crit, ls in [("gini", "-"), ("entropy", "--")]:
        s = res[(res.model == "tree") & (res.features == feat)]
        s = s[s.params.apply(lambda p: p["criterion"] == crit)]
        ax[1].plot(range(len(depths)), s.macro_f1, ls, marker="o",
                   label="%s, %s" % (feat, crit))
ax[1].set_xticks(range(len(depths)))
ax[1].set_xticklabels([str(d) for d in depths])
ax[1].set_xlabel("max_depth"); ax[1].set_title("Decision tree"); ax[1].legend(fontsize=7)

for feat in sets:
    s = res[(res.model == "nb") & (res.features == feat)]
    ax[2].semilogx([p["var_smoothing"] for p in s.params], s.macro_f1, marker="o", label=feat)
ax[2].set_xlabel("var_smoothing"); ax[2].set_title("GaussianNB"); ax[2].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/tuning_curves.png", dpi=130)
