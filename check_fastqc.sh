#!/bin/bash

# Navigate to where your unzipped FastQC folders live
cd ~/your/path/to/fastqc_unzipped

# Create or overwrite a summary file
echo -e "Sample\tStatus\tModule" > ../fastqc_summary.tsv

# Loop through each summary.txt
for file in */summary.txt; do
  sample=$(basename $(dirname "$file") _fastqc)
  while IFS=$'\t' read -r status module _; do
    echo -e "${sample}\t${status}\t${module}" >> ../fastqc_summary.tsv
  done < "$file"
done

# Optional: count how many of each status type
echo "----- Module Status Counts -----"
cut -f2 ../fastqc_summary.tsv | sort | uniq -c
