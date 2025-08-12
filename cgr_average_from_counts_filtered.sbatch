#!/bin/bash
#SBATCH --job-name=avg_cgr_k4_filtered
#SBATCH --account=def-grandha8-ab
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/avg_cgr_filtered_%j.out
#SBATCH --error=logs/avg_cgr_filtered_%j.err
set -euo pipefail

# --- Config ---
K=4
OUTBASE="/home/vanderza/scratch/Thesis/hybrid_mldsp_k${K}"
COUNTS_DIR="$OUTBASE/counts_k${K}"
AVG_DIR="$OUTBASE/figures_k${K}/averages_filtered"
mkdir -p "$AVG_DIR" logs
export MPLBACKEND=Agg

# Optional: treat very low totals as “empty” too (e.g., < 100 kmers). Default 1.
MIN_TOTAL=1

# --- Env ---
module --force purge
module load StdEnv/2023
eval "$(conda shell.bash hook)"
conda activate /home/vanderza/scratch/thesis_env/conda_envs/mldsp_env

export K COUNTS_DIR AVG_DIR MIN_TOTAL

python - <<'PY'
import os, csv, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K         = int(os.environ["K"])
COUNTS    = Path(os.environ["COUNTS_DIR"])
AVG_DIR   = Path(os.environ["AVG_DIR"]); AVG_DIR.mkdir(parents=True, exist_ok=True)
MIN_TOTAL = int(os.environ.get("MIN_TOTAL","1"))

# FCGR mapping
xbit={'A':0,'C':0,'G':1,'T':1}
ybit={'A':0,'T':0,'C':1,'G':1}
side = 2**K

def fcgr_from_counts_tsv(tsv_path):
    G = np.zeros((side, side), dtype=np.float64)
    tot=0
    with open(tsv_path) as f:
        for line in f:
            kmer, cnt_s = line.split()
            c = int(cnt_s)
            if any(ch not in xbit for ch in kmer):  # safety
                continue
            xb = yb = 0
            for i,ch in enumerate(kmer):
                sh = K - i - 1
                xb |= (xbit[ch] << sh)
                yb |= (ybit[ch] << sh)
            G[yb, xb] += c
            tot += c
    # normalize to frequencies
    if tot > 0:
        G /= tot
    return G, tot

def save_img(grid, path, title=None, log_vis=True):
    img = np.log1p(grid) if log_vis else grid
    plt.figure(figsize=(3,3), dpi=250)
    plt.imshow(img, interpolation="nearest")
    plt.axis('off')
    if title: plt.title(title, pad=2)
    plt.tight_layout(pad=0)
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()

def save_csv(grid, path): np.savetxt(path, grid, delimiter=",")

classes = ["hot_springs","vent"]
report_rows = []
per_class_fcgrs = {c: [] for c in classes}
per_class_ids   = {c: [] for c in classes}

# Scan and filter
for cls in classes:
    d = COUNTS/cls
    for fp in sorted(d.glob(f"*.k{K}.tsv")):
        G, tot = fcgr_from_counts_tsv(fp)
        include = tot >= MIN_TOTAL
        report_rows.append([fp.stem, cls, tot, int(include)])
        if include:
            per_class_fcgrs[cls].append(G)
            per_class_ids[cls].append(fp.stem)

# Write report TSV
report_path = AVG_DIR/f"avg_filter_report_k{K}.tsv"
with open(report_path, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["id","label","total_kmers","included(1/0)"])
    w.writerows(report_rows)

# Compute means (filtered)
means = {}
counts_used = {}
for cls in classes:
    if per_class_fcgrs[cls]:
        means[cls] = np.mean(np.stack(per_class_fcgrs[cls], axis=0), axis=0)
        counts_used[cls] = len(per_class_fcgrs[cls])
    else:
        means[cls] = np.zeros((side,side))
        counts_used[cls] = 0

# Overall mean (filtered)
all_list = [G for cls in classes for G in per_class_fcgrs[cls]]
mean_all = np.mean(np.stack(all_list, axis=0), axis=0) if all_list else np.zeros((side,side))

# Difference map
diff = means["vent"] - means["hot_springs"]

# Save images + CSVs
save_img(means["hot_springs"], AVG_DIR/f"avg_fcgr_hot_springs_k{K}_filtered.png",
         title=f"Mean FCGR (hot_springs, k={K}, n={counts_used['hot_springs']})")
save_img(means["vent"],        AVG_DIR/f"avg_fcgr_vent_k{K}_filtered.png",
         title=f"Mean FCGR (vent, k={K}, n={counts_used['vent']})")
save_img(mean_all,             AVG_DIR/f"avg_fcgr_all_k{K}_filtered.png",
         title=f"Mean FCGR (all, k={K}, n={sum(counts_used.values())})")

# centered diff colormap
plt.figure(figsize=(3,3), dpi=250)
v = float(np.max(np.abs(diff))) or 1.0
plt.imshow(diff, vmin=-v, vmax=v, interpolation="nearest")
plt.axis('off'); plt.title(f"FCGR diff (vent - hot_springs, k={K})", pad=2)
plt.tight_layout(pad=0)
plt.savefig(AVG_DIR/f"diff_fcgr_vent_minus_hot_springs_k{K}_filtered.png",
            bbox_inches="tight", pad_inches=0)
plt.close()

save_csv(means["hot_springs"], AVG_DIR/f"avg_fcgr_hot_springs_k{K}_filtered.csv")
save_csv(means["vent"],        AVG_DIR/f"avg_fcgr_vent_k{K}_filtered.csv")
save_csv(mean_all,             AVG_DIR/f"avg_fcgr_all_k{K}_filtered.csv")
save_csv(diff,                 AVG_DIR/f"diff_fcgr_vent_minus_hot_springs_k{K}_filtered.csv")

print("Filter report:", report_path)
print("Saved images and CSVs to", AVG_DIR)
PY
