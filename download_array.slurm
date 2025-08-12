#!/bin/bash
#SBATCH --job-name=fastq_array
#SBATCH --account=def-grandha8-ab
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --array=1-251
#SBATCH --output=logs/array_%A_%a.log

module load nixpkgs/16.09
module load wget

# Create folder
mkdir -p fastq_downloads

# Get the run ID corresponding to this array task
RUN_ID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" all_run_ids.txt)

# Query ENA for the FTP links
API_URL="https://www.ebi.ac.uk/ena/portal/api/filereport?accession=${RUN_ID}&result=read_run&fields=fastq_ftp&format=tsv"
FTP_LINKS=$(curl -s "$API_URL" | tail -n 1)

# Download
if [[ "$FTP_LINKS" != "" && "$FTP_LINKS" != "fastq_ftp" ]]; then
    IFS=';' read -ra URLS <<< "$FTP_LINKS"
    for url in "${URLS[@]}"; do
        wget -P fastq_downloads/ "https://$url"
    done
else
    echo "No valid FTP links found for $RUN_ID"
fi
