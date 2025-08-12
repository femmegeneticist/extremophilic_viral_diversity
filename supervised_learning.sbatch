#!/bin/bash
#SBATCH --job-name=mldsp_sup_resume
#SBATCH --account=def-grandha8-ab
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=36G
#SBATCH --output=logs/mldsp_sup_resume_%j.out
#SBATCH --error=logs/mldsp_sup_resume_%j.err

module purge   # ensure no leftover modules (like StdEnv/2020 or jellyfish) bleed in

# --- User config ---
SRC_BASE="/home/vanderza/scratch/Thesis/classed_fastas"
LABEL_A="hot_springs_metagenome"
LABEL_B="hydrothermal_vent_metagenome"
K=4
OUTDIR="/home/vanderza/scratch/Thesis/mldsp_supervised_out_k${K}_resume"

# --- Environment ---
module load python/3.11

# init + activate your existing env
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/mambaforge/etc/profile.d/conda.sh" ]; then
  source "$HOME/mambaforge/etc/profile.d/conda.sh"
else
  eval "$(conda shell.bash hook)" || true
fi

conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env || {
  echo "ERROR: could not activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env"
  exit 1
}

mkdir -p "$OUTDIR" logs

# pass vars
export SRC_BASE LABEL_A LABEL_B K OUTDIR MPLBACKEND=Agg

python - <<'PY'
import os, sys, json, csv, itertools
from pathlib import Path
from collections import Counter
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

def log(s): print(s, flush=True)

SRC_BASE = Path(os.environ["SRC_BASE"])
LABEL_A  = os.environ["LABEL_A"]
LABEL_B  = os.environ["LABEL_B"]
K        = int(os.environ["K"])
OUTDIR   = Path(os.environ["OUTDIR"]); OUTDIR.mkdir(parents=True, exist_ok=True)

dirA = SRC_BASE / LABEL_A
dirB = SRC_BASE / LABEL_B

# --- Clear, correct directory check ---
log(f"Checking input directories:")
log(f"  A: {dirA}  exists={dirA.exists()}")
log(f"  B: {dirB}  exists={dirB.exists()}")
if not dirA.exists() or not dirB.exists():
    missing = []
    if not dirA.exists(): missing.append(str(dirA))
    if not dirB.exists(): missing.append(str(dirB))
    log("ERROR: Missing required directory(ies):")
    for m in missing: log(f"  - {m}")
    sys.exit(1)
else:
    log("OK: both directories found, proceeding.\n")

def read_fasta(fp):
    with open(fp, "rt", errors="ignore") as f:
        seq = []
        for line in f:
            if not line: continue
            if line[0] == '>':
                if seq:
                    yield ''.join(seq).upper()
                    seq = []
            else:
                seq.append(line.strip())
        if seq:
            yield ''.join(seq).upper()

def kmers(seq, k):
    for i in range(len(seq)-k+1):
        s = seq[i:i+k]
        if set(s) <= set("ACGT"):
            yield s

def build_vocab(k):
    return [''.join(p) for p in itertools.product('ACGT', repeat=k)]

def kmer_vec_from_file(fp, k, vocab_index):
    counts = Counter()
    total = 0
    for s in read_fasta(fp):
        for kmer in kmers(s, k):
            counts[kmer] += 1
            total += 1
    vec = np.zeros(len(vocab_index), dtype=np.float32)
    if total:
        for kmer, c in counts.items():
            i = vocab_index.get(kmer)
            if i is not None:
                vec[i] = c / total
    return vec, total

def load_dir(dirpath, label, k, vocab_index, n_jobs=16):
    files = sorted(Path(dirpath).glob("*.fasta"))
    out = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(kmer_vec_from_file)(fp, k, vocab_index) for fp in files
    )
    X = np.vstack([v for v,_ in out]) if out else np.zeros((0,len(vocab_index)), dtype=np.float32)
    n_bases = [t for _,t in out]
    y = np.array([label]*len(files))
    ids = [f.name for f in files]
    return X, y, ids, n_bases

vocab = build_vocab(K)
vocab_index = {k:i for i,k in enumerate(vocab)}

log("Scanning files…")
XA, yA, idA, nbA = load_dir(dirA, "hot_springs", K, vocab_index, n_jobs=16)
XB, yB, idB, nbB = load_dir(dirB, "vent",         K, vocab_index, n_jobs=16)

nA, nB = len(yA), len(yB)
log(f"Found FASTAs: hot_springs={nA}, vent={nB}")
if nA == 0 or nB == 0:
    log("ERROR: one class has 0 files; aborting.")
    sys.exit(1)

zeroA = sum(1 for t in nbA if t == 0)
zeroB = sum(1 for t in nbB if t == 0)
if zeroA or zeroB:
    log(f"WARNING: zero-valid-kmer files -> hot_springs={zeroA}, vent={zeroB}")

X = np.vstack([XA, XB])
y = np.concatenate([yA, yB])
ids = idA + idB

np.savez(OUTDIR/f"features_k{K}_raw.npz", X=X, y=y, ids=np.array(ids), k=K, vocab=np.array(vocab))
log(f"Saved features: {OUTDIR}/features_k{K}_raw.npz")

clf = make_pipeline(StandardScaler(with_mean=True),
                    SVC(kernel="linear", probability=True, random_state=42))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

log("Cross-validating…")
accs = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
with open(OUTDIR/"cv_accuracy.txt","w") as f:
    f.write("fold_accs," + ",".join(f"{a:.4f}" for a in accs) + "\n")
    f.write(f"mean,{accs.mean():.4f}\nstd,{accs.std():.4f}\n")
log(f"5-fold CV accuracy: {', '.join(f'{a:.3f}' for a in accs)} | mean={accs.mean():.3f} ± {accs.std():.3f}")

# gather CV preds
y_true_all, y_pred_all, prob_all = [], [], []
for tr, te in skf.split(X, y):
    Xt, Xv = X[tr], X[te]
    yt, yv = y[tr], y[te]
    clf.fit(Xt, yt)
    y_true_all.extend(yv.tolist())
    y_pred_all.extend(clf.predict(Xv).tolist())
    prob_all.extend(clf.predict_proba(Xv).tolist())

report = classification_report(y_true_all, y_pred_all, output_dict=True)
cm = confusion_matrix(y_true_all, y_pred_all, labels=["hot_springs","vent"])

with open(OUTDIR/"classification_report.json","w") as f:
    json.dump(report, f, indent=2)
np.savetxt(OUTDIR/"confusion_matrix.csv", cm, delimiter=",", fmt="%d")

# align prob columns
clf.fit(X, y)
order = list(clf.named_steps['svc'].classes_)
ch, cv = order.index("hot_springs"), order.index("vent")
with open(OUTDIR/"predictions.csv","w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id","true_label","pred_label","p_hot_springs","p_vent"])
    for sid, yt, yp, pr in zip(ids, y_true_all, y_pred_all, prob_all):
        w.writerow([sid, yt, yp, f"{pr[ch]:.6f}", f"{pr[cv]:.6f}"])

log("\n=== SUMMARY ===")
log(f"K={K} | N={len(y)} (hot_springs={int((y=='hot_springs').sum())}, vent={int((y=='vent').sum())})")
log(f"Zero-kmer files: hot_springs={zeroA}, vent={zeroB}")
log(f"CV mean acc={accs.mean():.3f} ± {accs.std():.3f}")
log("Outputs:")
for p in ["cv_accuracy.txt","classification_report.json","confusion_matrix.csv","predictions.csv",f"features_k{K}_raw.npz"]:
    log(f" - {OUTDIR}/{p}")
PY
