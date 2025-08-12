#!/bin/bash
#SBATCH --job-name=cgr_tsne_k4
#SBATCH --account=def-grandha8-ab
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/cgr_tsne_%j.out
#SBATCH --error=logs/cgr_tsne_%j.err
set -euo pipefail

# ---- Config ----
K=4
OUTBASE="/home/vanderza/scratch/Thesis/hybrid_mldsp_k${K}"
COUNTS_DIR="$OUTBASE/counts_k${K}"
CGR_DIR="$OUTBASE/cgr_k${K}"
FIG_DIR="$OUTBASE/figures_k${K}"
mkdir -p "$CGR_DIR"/{hot_springs,vent} "$FIG_DIR" logs
export MPLBACKEND=Agg

# ---- Env ----
module --force purge
module load StdEnv/2023
eval "$(conda shell.bash hook)"
conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env

export K OUTBASE COUNTS_DIR CGR_DIR FIG_DIR

python - <<'PY'
import os, math, csv, numpy as np
from pathlib import Path
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Env ----------
K         = int(os.environ["K"])
COUNTS    = Path(os.environ["COUNTS_DIR"])
CGR_DIR   = Path(os.environ["CGR_DIR"])
FIG_DIR   = Path(os.environ["FIG_DIR"])
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- FCGR mapping ----------
# Classic FCGR corner bits:
# A=(0,0), C=(0,1), G=(1,1), T=(1,0)
xbit = {'A':0,'C':0,'G':1,'T':1}
ybit = {'A':0,'T':0,'C':1,'G':1}

side = 2**K  # FCGR resolution
def fcgr_from_counts_tsv(tsv_path):
    grid = np.zeros((side, side), dtype=np.float64)
    total = 0
    with open(tsv_path, 'r') as f:
        for line in f:
            kmer, cnt_s = line.split()
            c = int(cnt_s)
            # guard non-ACGT kmers (shouldn't happen with jellyfish -C)
            if any(ch not in xbit for ch in kmer): 
                continue
            # compute (x,y) index for this k-mer
            xb = 0
            yb = 0
            # s1..sK; most significant bit from first char
            for i,ch in enumerate(kmer):
                shift = K - i - 1
                xb |= (xbit[ch] << shift)
                yb |= (ybit[ch] << shift)
            grid [yb, xb] += c
            total += c
    if total > 0:
        grid /= total  # frequency FCGR
    return grid, total

# ---------- Scan files ----------
rows = []
for lbl in ["hot_springs","vent"]:
    d = COUNTS / lbl
    if d.exists():
        rows += [(fp, lbl) for fp in sorted(d.glob(f"*.k{K}.tsv"))]
if not rows:
    raise SystemExit(f"No count TSVs found under {COUNTS}")

# ---------- Build FCGRs + save PNGs ----------
X = np.zeros((len(rows), side*side), dtype=np.float32)
y = []
ids = []

for i,(fp,lbl) in enumerate(rows):
    fcgr, tot = fcgr_from_counts_tsv(fp)
    # Image contrast: log(1+p) helps visualize sparse grids
    img = np.log1p(fcgr)
    # save per-sample image
    out_png = (Path(os.environ["CGR_DIR"]) / lbl / (fp.stem + f".cgr_k{K}.png"))
    plt.figure(figsize=(2.4,2.4), dpi=200)
    plt.imshow(img, interpolation="nearest")
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close()

    # vector for t-SNE (use normalized FCGR without log)
    X[i,:] = fcgr.flatten().astype(np.float32)
    y.append(lbl)
    ids.append(fp.stem)

y = np.array(y, dtype=object)

# ---------- t-SNE ----------
# You can match your unsupervised parameters here if different
perplexity = 30
tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate='auto',
            init='pca', n_iter=1000, random_state=42, verbose=1)
Z = tsne.fit_transform(X)

# Save coordinates
coords_csv = FIG_DIR / f"tsne_fcgr_k{K}.csv"
with open(coords_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id","label","tsne_x","tsne_y"])
    for sid, lbl, (xv,yv) in zip(ids, y, Z):
        w.writerow([sid, lbl, f"{xv:.6f}", f"{yv:.6f}"])

# Plot t-SNE
colors = {"hot_springs": "tab:blue", "vent": "tab:orange"}
plt.figure(figsize=(5,4), dpi=200)
for lbl in ["hot_springs","vent"]:
    mask = (y==lbl)
    plt.scatter(Z[mask,0], Z[mask,1], s=12, alpha=0.85, label=lbl, edgecolors='none')
plt.legend(frameon=False, loc="best")
plt.title(f"t-SNE on FCGR (k={K}, perplexity={perplexity})")
plt.tight_layout()
plt.savefig(FIG_DIR / f"tsne_fcgr_k{K}.png", bbox_inches="tight")
plt.close()

print("Done.\n",
      f"FCGR PNGs -> {CGR_DIR}/<class>/*.cgr_k{K}.png\n",
      f"t-SNE PNG  -> {FIG_DIR}/tsne_fcgr_k{K}.png\n",
      f"t-SNE CSV  -> {coords_csv}", sep="")
PY

