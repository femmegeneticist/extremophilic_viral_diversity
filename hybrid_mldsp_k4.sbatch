#!/bin/bash
#SBATCH --job-name=hybrid_mldsp_k4_resume
#SBATCH --account=def-grandha8-ab
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/hybrid_mldsp_%j.out
#SBATCH --error=logs/hybrid_mldsp_%j.err
set -euo pipefail

# ---- User config ----
K=4
SRC_BASE="/home/vanderza/scratch/Thesis/classed_fastas"
LABEL_A="hot_springs_metagenome"
LABEL_B="hydrothermal_vent_metagenome"
OUTBASE="/home/vanderza/scratch/Thesis/hybrid_mldsp_k${K}"
COUNTS_DIR="$OUTBASE/counts_k${K}"
FEAT_DIR="$OUTBASE/features"
TMPDIR_LOCAL="${SLURM_TMPDIR:-/scratch/$USER}/hybrid_mldsp_${SLURM_JOB_ID}"
mkdir -p "$OUTBASE" "$COUNTS_DIR"/{hot_springs,vent} "$FEAT_DIR" "$TMPDIR_LOCAL" logs

# ---- Env (conda jellyfish 2.2.10) ----
module --force purge
module load StdEnv/2023
eval "$(conda shell.bash hook)"
conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env

# ---- Build full mapping manifest: src \t label \t outfile ----
A_DIR="$SRC_BASE/$LABEL_A"; B_DIR="$SRC_BASE/$LABEL_B"
[[ -d "$A_DIR" && -d "$B_DIR" ]] || { echo "ERROR: missing $A_DIR or $B_DIR"; exit 1; }

MANIFEST="$OUTBASE/manifest_map_k${K}.tsv"
: > "$MANIFEST"

# hot_springs
find "$A_DIR" -type f \( -name '*.fasta' -o -name '*.fasta.gz' \) -print0 | \
xargs -0 -I{} bash -lc '
  p="{}"; b="$(basename "$p")";
  n="${b%.gz}"; n="${n%.fasta}";
  echo -e "$p\thot_springs\t'"$COUNTS_DIR"'/hot_springs/${n}.k'"$K"'.tsv"
' >> "$MANIFEST"

# vent
find "$B_DIR" -type f \( -name '*.fasta' -o -name '*.fasta.gz' \) -print0 | \
xargs -0 -I{} bash -lc '
  p="{}"; b="$(basename "$p")";
  n="${b%.gz}"; n="${n%.fasta}";
  echo -e "$p\tvent\t'"$COUNTS_DIR"'/vent/${n}.k'"$K"'.tsv"
' >> "$MANIFEST"

# Filter to remaining only, and sort so vent runs first
REMAIN="$OUTBASE/manifest_remaining_k${K}.tsv"
awk -F'\t' '!system("[[ -s \""$3"\" ]]") {next} {print}' "$MANIFEST" | \
  awk -F'\t' '{print ($2=="vent" ? "0" : "1")"\t"$0}' | sort -k1,1 -k3,3 | cut -f2- > "$REMAIN"

echo "Total mapped: $(wc -l < "$MANIFEST")"
echo "Remaining:    $(wc -l < "$REMAIN")"
echo "Preview remaining (first 5):"
head -n 5 "$REMAIN" || true

# ---- Parallel counting (resumable) ----
JOBS="$SLURM_CPUS_PER_TASK"   # parallel processes
JF_THREADS=1                  # 1 thread per process (better packing)
JF_HASH=1G

# absolute path to conda jellyfish
JELLY="$(command -v jellyfish || true)"
if [[ -z "$JELLY" ]]; then
  echo "ERROR: jellyfish not found in PATH after conda activate"; exit 1
fi
echo "Using jellyfish at: $JELLY"

# export vars so xargs/batch shells see them
export JELLY K JF_HASH JF_THREADS TMPDIR_LOCAL

rem_left=$(wc -l < "$REMAIN" || echo 0)
echo "Remaining lines: $rem_left"

if [[ "$rem_left" -gt 0 ]]; then
  # Feed src and out as separate args; run up to $JOBS in parallel
  cut -f1,3 "$REMAIN" | tr '\t' '\n' | \
  xargs -r -n2 -P "$JOBS" bash -c '
    set -e
    src="$1"; out="$2"
    mkdir -p "$(dirname "$out")"
    if [[ -s "$out" ]]; then
      echo "skip: $out"
      exit 0
    fi
    tmpjf="$TMPDIR_LOCAL/jf_${RANDOM}_${RANDOM}.jf"
    if [[ "$src" == *.gz ]]; then
      zcat "$src" | "$JELLY" count -m "$K" -C -s "$JF_HASH" -t "$JF_THREADS" -o "$tmpjf" /dev/fd/0
    else
      "$JELLY" count -m "$K" -C -s "$JF_HASH" -t "$JF_THREADS" -o "$tmpjf" "$src"
    fi
    "$JELLY" dump -c "$tmpjf" > "$out.tmp" && mv "$out.tmp" "$out"
    rm -f "$tmpjf"
  ' _
else
  echo "Nothing left to count; skipping jellyfish phase."
fi


# ---- Features + CV ----
export OUTBASE FEAT_DIR COUNTS_DIR K
python - <<'PY'
import os, numpy as np
from pathlib import Path
from itertools import product
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

K         = int(os.environ["K"])
OUTBASE   = Path(os.environ["OUTBASE"])
COUNTS    = Path(os.environ["COUNTS_DIR"])
FEAT_DIR  = Path(os.environ["FEAT_DIR"]); FEAT_DIR.mkdir(parents=True, exist_ok=True)

vocab = ["".join(p) for p in product("ACGT", repeat=K)]
vindex = {k:i for i,k in enumerate(vocab)}
rows=[]
for lbl in ["hot_springs","vent"]:
    d = COUNTS / lbl
    if d.exists():
        rows += [(fp,lbl) for fp in sorted(d.glob(f"*.k{K}.tsv"))]

if not rows:
    print("ERROR: No counts found; aborting."); raise SystemExit(1)

X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
y = np.array([lbl for _, lbl in rows], dtype=object)

for r,(fp,lbl) in enumerate(rows):
    total=0
    with open(fp) as f:
        for line in f:
            kmer, cnt = line.split()
            cnt = int(cnt); total += cnt
            idx = vindex.get(kmer)
            if idx is not None: X[r, idx] += cnt
    if total>0: X[r] /= total

np.savez(FEAT_DIR/f"features_k{K}_jellyfish.npz", X=X, y=y, k=K, vocab=np.array(vocab))
print("Saved:", FEAT_DIR/f"features_k{K}_jellyfish.npz")
print("Class counts:", {c:int((y==c).sum()) for c in np.unique(y)})

clf = make_pipeline(StandardScaler(with_mean=True), SVC(kernel="linear", random_state=42))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accs = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
with open(OUTBASE/"cv_accuracy.txt","w") as f:
    f.write("fold_accs," + ",".join([f"{a:.4f}" for a in accs]) + "\n")
    f.write(f"mean,{accs.mean():.4f}\nstd,{accs.std():.4f}\n")
print("5-fold accuracy:", ", ".join([f"{a:.3f}" for a in accs]), " | mean=", f"{accs.mean():.3f}", "±", f"{accs.std():.3f}")
PY
