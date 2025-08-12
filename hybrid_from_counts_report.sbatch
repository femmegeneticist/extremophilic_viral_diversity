#!/bin/bash
#SBATCH --job-name=hybrid_report_k4
#SBATCH --account=def-grandha8-ab
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/hybrid_report_%j.out
#SBATCH --error=logs/hybrid_report_%j.err
set -euo pipefail

# ---- Config (match your finished run) ----
K=4
OUTBASE="/home/vanderza/scratch/Thesis/hybrid_mldsp_k${K}"
COUNTS_DIR="$OUTBASE/counts_k${K}"
FEAT_DIR="$OUTBASE/features"
mkdir -p "$OUTBASE" "$FEAT_DIR" logs
export MPLBACKEND=Agg  # headless plotting on HPC

# ---- Env ----
module --force purge
module load StdEnv/2023
eval "$(conda shell.bash hook)"
conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env

# make vars visible to Python
export K OUTBASE COUNTS_DIR FEAT_DIR

# ---- Build report, confusion matrix, predictions, and tables ----
python - <<'PY'
import os, json, csv, numpy as np
from pathlib import Path
from itertools import product
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----- Read env -----
K         = int(os.environ["K"])
OUTBASE   = Path(os.environ["OUTBASE"])
COUNTS    = Path(os.environ["COUNTS_DIR"])
FEAT_DIR  = Path(os.environ["FEAT_DIR"])

# ----- Rebuild features from Jellyfish TSVs (also collect IDs) -----
vocab = ["".join(p) for p in product("ACGT", repeat=K)]
vindex = {k:i for i,k in enumerate(vocab)}

rows = []
for lbl in ["hot_springs","vent"]:
    d = COUNTS / lbl
    if d.exists():
        rows += [(fp,lbl) for fp in sorted(d.glob(f"*.k{K}.tsv"))]
if not rows:
    raise SystemExit("No count files found under " + str(COUNTS))

X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
y = np.array([lbl for _, lbl in rows], dtype=object)
ids = [fp.stem for fp,_ in rows]

for r,(fp,_) in enumerate(rows):
    total=0
    with open(fp) as f:
        for line in f:
            kmer, cnt = line.split()
            cnt = int(cnt); total += cnt
            i = vindex.get(kmer)
            if i is not None:
                X[r, i] += cnt
    if total>0:
        X[r] /= total

# Save features with IDs
np.savez(FEAT_DIR/f"features_k{K}_jellyfish_with_ids.npz",
         X=X, y=y, ids=np.array(ids), k=K, vocab=np.array(vocab))

# ----- CV summary (same settings as before) -----
clf = make_pipeline(StandardScaler(with_mean=True),
                    SVC(kernel="linear", probability=True, random_state=42))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
with open(OUTBASE/"cv_accuracy.txt","w") as f:
    f.write("fold_accs," + ",".join(f"{a:.4f}" for a in accs) + "\n")
    f.write(f"mean,{accs.mean():.4f}\nstd,{accs.std():.4f}\n")

# ----- Cross-validated predictions (for report files) -----
y_true_all, y_pred_all, prob_all, id_all = [], [], [], []
for tr, te in skf.split(X, y):
    Xt, Xv = X[tr], X[te]
    yt, yv = y[tr], y[te]
    ids_v = [ids[i] for i in te]
    clf.fit(Xt, yt)
    yhat = clf.predict(Xv)
    phat = clf.predict_proba(Xv)
    y_true_all.extend(yv.tolist())
    y_pred_all.extend(yhat.tolist())
    prob_all.extend(phat.tolist())
    id_all.extend(ids_v)

# Classification report
report = classification_report(y_true_all, y_pred_all, output_dict=True)
with open(OUTBASE/"classification_report.json","w") as f:
    json.dump(report, f, indent=2)

# Confusion matrix (fixed label order)
labels = ["hot_springs","vent"]
cm = confusion_matrix(y_true_all, y_pred_all, labels=labels)
np.savetxt(OUTBASE/"confusion_matrix.csv", cm, delimiter=",", fmt="%d")

# Confusion matrix PNG
fig = plt.figure(figsize=(4.2,3.6), dpi=200)
plt.imshow(cm, interpolation="nearest")
plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
plt.yticks(range(len(labels)), labels)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"K={K} Confusion Matrix")
plt.tight_layout()
fig.savefig(OUTBASE/"confusion_matrix.png", bbox_inches="tight")
plt.close(fig)

# Predictions CSV (id, true, pred, probs aligned to label order)
clf.fit(X, y)
order = list(clf.named_steps['svc'].classes_)
idx_hot = order.index("hot_springs")
idx_vent = order.index("vent")
with open(OUTBASE/"predictions.csv","w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id","true_label","pred_label","p_hot_springs","p_vent"])
    for sid, yt, yp, pr in zip(id_all, y_true_all, y_pred_all, prob_all):
        w.writerow([sid, yt, yp, f"{pr[idx_hot]:.6f}", f"{pr[idx_vent]:.6f}"])

# Paper-ready summaries
n_hot = int((y=="hot_springs").sum())
n_vent = int((y=="vent").sum())
N = len(y)
folds = ",".join(f"{a:.4f}" for a in accs)
mean_s, std_s = f"{accs.mean():.4f}", f"{accs.std():.4f}"

# CSV
with open(OUTBASE/f"hybrid_summary_k{K}.csv","w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset","k","N_hot_springs","N_vent","total","fold_accs","mean","std"])
    w.writerow(["Hybrid (Jellyfish→SVM)", K, n_hot, n_vent, N, folds, mean_s, std_s])

# Markdown
with open(OUTBASE/f"hybrid_summary_k{K}.md","w") as f:
    f.write("| Dataset | K | N (hot_springs) | N (vent) | Total | Fold Accuracies | Mean ± SD |\n")
    f.write("|---|---:|---:|---:|---:|---|---|\n")
    f.write(f"| Hybrid (Jellyfish→SVM) | {K} | {n_hot} | {n_vent} | {N} | {folds} | {mean_s} ± {std_s} |\n")

# LaTeX
with open(OUTBASE/f"hybrid_summary_k{K}.tex","w") as f:
    f.write("\\begin{tabular}{lrrrrl l}\n\\hline\n")
    f.write("Dataset & K & N(HS) & N(Vent) & Total & Fold Accs & Mean$\\pm$SD \\\\\n\\hline\n")
    f.write(f"Hybrid (Jellyfish$\\to$SVM) & {K} & {n_hot} & {n_vent} & {N} & {folds} & {mean_s}$\\pm${std_s} \\\\\n")
    f.write("\\hline\n\\end{tabular}\n")

print("Done. Wrote:",
      OUTBASE/"classification_report.json",
      OUTBASE/"confusion_matrix.csv",
      OUTBASE/"confusion_matrix.png",
      OUTBASE/"predictions.csv",
      OUTBASE/f"hybrid_summary_k{K}.csv",
      OUTBASE/f"hybrid_summary_k{K}.md",
      OUTBASE/f"hybrid_summary_k{K}.tex",
      OUTBASE/"features"/f"features_k{K}_jellyfish_with_ids.npz", sep="\n  - ")
PY
