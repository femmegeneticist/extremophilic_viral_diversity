#!/bin/bash
#SBATCH --account=def-grandha8-ab
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/fastqc_%j.out
#SBATCH --error=logs/fastqc_%j.err
#SBATCH --job-name=fastqc_check

# Load FastQC module
module load fastqc/0.11.9

# Create output directory
mkdir -p fastqc_results
mkdir -p logs

# Run FastQC on all FASTQ files in your folder
fastqc -t 4 -o fastqc_results fastq_downloads/*.fastq.gz
