#!/bin/bash
#SBATCH --job-name=redownload_parallel
#SBATCH --account=def-grandha8-ab
#SBATCH --time=4:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=10
#SBATCH --output=logs/redownload_parallel_%j.out
#SBATCH --error=logs/redownload_parallel_%j.err

# === Setup ===
METADATA="/home/vanderza/scratch/Thesis/MMC1_Extremophile_Samples.csv"
DOWNLOAD_DIR="/home/vanderza/scratch/Thesis/fastq_downloads"
MERGED_DIR="${DOWNLOAD_DIR}/merged_fasta_clean"
TEMP_FASTQ="${DOWNLOAD_DIR}/temp_fastq"
TEMP_FASTA="${DOWNLOAD_DIR}/temp_fasta"
mkdir -p "$MERGED_DIR" "$TEMP_FASTQ" "$TEMP_FASTA" logs

SUCCESS_LOG="logs/successful_redownloads.txt"
FAIL_LOG="logs/failed_redownloads.txt"
> "$SUCCESS_LOG"
> "$FAIL_LOG"

# === Create a temp script for parallel jobs ===
WORKER_SCRIPT="$(mktemp)"
chmod +x "$WORKER_SCRIPT"

cat <<'EOF' > "$WORKER_SCRIPT"
#!/bin/bash

acc="$1"
MERGED_DIR="/home/vanderza/scratch/Thesis/fastq_downloads/merged_fasta_clean"
TEMP_FASTQ="/home/vanderza/scratch/Thesis/fastq_downloads/temp_fastq"
TEMP_FASTA="/home/vanderza/scratch/Thesis/fastq_downloads/temp_fasta"
SUCCESS_LOG="logs/successful_redownloads.txt"
FAIL_LOG="logs/failed_redownloads.txt"

# Skip if already present
if [[ -s "$MERGED_DIR/${acc}.fasta" ]] || ls /home/vanderza/scratch/Thesis/clas>
    echo "✅ Already exists: $acc" >> "$SUCCESS_LOG"
    exit 0
fi

urls=$(curl -s "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=$acc&>
IFS=';' read -ra links <<< "$(echo "$urls" | cut -f2)"

if [ "${#links[@]}" -eq 0 ]; then
    echo "❌ No links found for $acc" >> "$FAIL_LOG"
    exit 1
fi

# Use a unique temp file to avoid self-concatenation bugs
final_out="$(mktemp "${TEMP_FASTA}/${acc}_XXXXXX.fasta")"
success=0

for url in "${links[@]}"; do
    filename=$(basename "$url")
    local_gz="$TEMP_FASTQ/$filename"
    local_fastq="${local_gz%.gz}"
    local_fasta="${TEMP_FASTA}/${filename%.fastq.gz}.fasta"
    curl -s -L "https://$url" -o "$local_gz" && \
    gunzip -f "$local_gz" && \
    awk 'NR%4==1{printf(">%s\n", substr($0,2)); next} NR%4==2{print}' "$local_f>
    cat "$local_fasta" >> "$final_out" && \
    rm -f "$local_fastq" "$local_fasta" && success=1
done

if [ $success -eq 1 ] && [ -s "$final_out" ]; then
    mv "$final_out" "$MERGED_DIR/${acc}.fasta"
    echo "✅ Downloaded and merged: $acc" >> "$SUCCESS_LOG"
else
    echo "❌ Failed to download or convert: $acc" >> "$FAIL_LOG"
    rm -f "$final_out"
fi
EOF

# === Run in parallel ===
tail -n +2 "$METADATA" | cut -d',' -f1 | sort -u | parallel -j 10 "$WORKER_SCRI>

echo "🎉 Parallel redownload and conversion complete.
