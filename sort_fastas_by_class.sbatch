#!/bin/bash
#SBATCH --job-name=sort_fastas_by_class
#SBATCH --account=def-grandha8-ab
#SBATCH --time=1:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/sort_fastas_%j.out
#SBATCH --error=logs/sort_fastas_%j.err

# === Paths ===
METADATA_FILE="/home/vanderza/scratch/Thesis/MMC1_Extremophile_Samples.csv"
MERGED_FASTA_DIR="/home/vanderza/scratch/Thesis/fastq_downloads/merged_fasta_clean"
OUTPUT_DIR="/home/vanderza/scratch/Thesis/fastq_downloads/classed_fastas"

mkdir -p "$OUTPUT_DIR"
mkdir -p logs

LOG_DONE="logs/sort_fastas_already_sorted.txt"
LOG_MISSING="logs/sort_fastas_missing.txt"
LOG_MOVED="logs/sort_fastas_moved.txt"
> "$LOG_DONE"
> "$LOG_MISSING"
> "$LOG_MOVED"

# === Parse metadata and classify
tail -n +2 "$METADATA_FILE" | while IFS=',' read -r line; do
    accession=$(echo "$line" | cut -d',' -f1)
    environment=$(echo "$line" | cut -d',' -f15)  # Environmental Feature

    # Normalize label
    label=$(echo "$environment" | tr '[:upper:]' '[:lower:]' | tr ' ' '_' | tr -cd '[:alnum:]_-')
    src_file="${MERGED_FASTA_DIR}/${accession}.fasta"
    dest_dir="${OUTPUT_DIR}/${label}"
    dest_file="${dest_dir}/${accession}.fasta"

    if [[ -f "$dest_file" ]]; then
        echo "$accession already sorted to $label" >> "$LOG_DONE"
        continue
    fi

    if [[ -f "$src_file" ]]; then
        mkdir -p "$dest_dir"
        cp "$src_file" "$dest_file"
        echo "✅ Moved: $accession → $label" >> "$LOG_MOVED"
    else
        echo "❌ Missing: ${accession}.fasta" >> "$LOG_MISSING"
    fi
done
