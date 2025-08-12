#!/bin/bash
#SBATCH --job-name=avg_cgr_k4
#SBATCH --account=def-grandha8-ab
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/avg_cgr_%j.out
#SBATCH --error=logs/avg_cgr_%j.err
set -euo pipefail

# --- Config ---
K=4
OUTBASE="/home/vanderza/scratch/Thesis/hybrid_mldsp_k${K}"
COUNTS_DIR="$OUTBASE/counts_k${K}"
AVG_DIR="$OUTBASE/figures_k${K}/averages"
mkdir -p "$AVG_DIR" logs
export MPLBACKEND=Agg

# --- Env ---
module --force purge
module load StdEnv/2023
eval "$(conda shell.bash hook)"
conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env

export K COUNTS_DIR AVG_DIR

python - <<'PY'
import os, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K        = int(os.environ["K"])
COUNTS   = Path(os.environ["COUNTS_DIR"])
AVG_DIR  = Path(os.environ["AVG_DIR"]); AVG_DIR.mkdir(parents=True, exist_ok=True)

# FCGR index mapping for k-mers
xbit={'A':0,'C':0,'G':1,'T':1}
ybit={'A':0,'T':0,'C':1,'G':1}
side = 2**K

def fcgr_from_counts_tsv(tsv_path):
    G = np.zeros((side, side), dtype=np.float64)
    tot=0
    with open(tsv_path) as f:
        for line in f:
            kmer,cnt = line.split()
            c = int(cnt)
            if any(ch not in xbit for ch in kmer): 
                continue
            xb = yb = 0
            for i,ch in enumerate(kmer):
                sh = K - i - 1
                xb |= (xbit[ch] << sh)
                yb |= (ybit[ch] << sh)
            G[yb, xb] += c
            tot += c
    if tot>0: G /= tot
    return G

def save_img(grid, path, title=None, log_vis=True):
    img = np.log1p(grid) if log_vis else grid
    plt.figure(figsize=(3,3), dpi=250)
    plt.imshow(img, interpolation="nearest")
    plt.axis('off')
    if title: plt.title(title, pad=2)
    plt.tight_layout(pad=0)
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()

def save_csv(grid, path):
    np.savetxt(path, grid, delimiter=",")

# collect per-class FCGRs
class_names = ["hot_springs","vent"]
grids = {cls: [] for cls in class_names}
for cls in class_names:
    d = COUNTS/cls
    for fp in sorted(d.glob(f"*.k{K}.tsv")):
        grids[cls].append(fcgr_from_counts_tsv(fp))

# compute means
means = {}
for cls in class_names:
    if grids[cls]:
        means[cls] = np.mean(np.stack(grids[cls], axis=0), axis=0)
    else:
        means[cls] = np.zeros((side,side))

# overall mean
all_list = [g for cls in class_names for g in grids[cls]]
mean_all = np.mean(np.stack(all_list, axis=0), axis=0)

# difference map (vent - hot_springs)
diff = means["vent"] - means["hot_springs"]

# save images (log-contrast for visibility) + CSVs
save_img(means["hot_springs"], AVG_DIR/f"avg_fcgr_hot_springs_k{K}.png", title=f"Mean FCGR (hot_springs, k={K})")
save_img(means["vent"],        AVG_DIR/f"avg_fcgr_vent_k{K}.png",        title=f"Mean FCGR (vent, k={K})")
save_img(mean_all,             AVG_DIR/f"avg_fcgr_all_k{K}.png",         title=f"Mean FCGR (all, k={K})")

# For the diff image, center the colormap at 0
plt.figure(figsize=(3,3), dpi=250)
v = np.max(np.abs(diff)) or 1.0
plt.imshow(diff, vmin=-v, vmax=v, interpolation="nearest")
plt.axis('off'); plt.title(f"FCGR difference (vent - hot_springs, k={K})", pad=2)
plt.tight_layout(pad=0)
plt.savefig(AVG_DIR/f"diff_fcgr_vent_minus_hot_springs_k{K}.png", bbox_inches="tight", pad_inches=0)
plt.close()

save_csv(means["hot_springs"], AVG_DIR/f"avg_fcgr_hot_springs_k{K}.csv")
save_csv(means["vent"],        AVG_DIR/f"avg_fcgr_vent_k{K}.csv")
save_csv(mean_all,             AVG_DIR/f"avg_fcgr_all_k{K}.csv")
save_csv(diff,                 AVG_DIR/f"diff_fcgr_vent_minus_hot_springs_k{K}.csv")

print("Wrote:")
for p in [
    f"avg_fcgr_hot_springs_k{K}.png",
    f"avg_fcgr_vent_k{K}.png",
    f"avg_fcgr_all_k{K}.png",
    f"diff_fcgr_vent_minus_hot_springs_k{K}.png",
    f"avg_fcgr_hot_springs_k{K}.csv",
    f"avg_fcgr_vent_k{K}.csv",
    f"avg_fcgr_all_k{K}.csv",
    f"diff_fcgr_vent_minus_hot_springs_k{K}.csv",
]:
    print(" -", AVG_DIR/p)
PY
