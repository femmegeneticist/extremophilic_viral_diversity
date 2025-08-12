#!/bin/bash
#SBATCH --job-name=fastq2fasta
#SBATCH --account=def-yourusername         # ← replace this with your primary Compute Canada account
#SBATCH --partition=cpu
#SBATCH --time=4:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=fastq2fasta_%j.out
#SBATCH --error=fastq2fasta_%j.err

# Load seqtk (if available — adjust if needed)
module load seqtk

# Move to working directory
cd /home/vanderza/scratch/Thesis

# Create output directory
mkdir -p fastq_dowloads/converted_fasta

# Loop through .fastq.gz or .fq.gz files
for fq in fastq_dowloads/*.fastq.gz fastq_dowloads/*.fq.gz; do
  [ -e "$fq" ] || continue
  base=$(basename "$fq" .fastq.gz)
  base=$(basename "$base" .fq.gz)
  zcat "$fq" | seqtk seq -A - > "fastq_dowloads/converted_fasta/${base}.fasta"
done

echo "✅ FASTQ.GZ to FASTA conversion complete."
