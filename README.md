# Extremophilic Viral Diversity Analysis

This repository contains the scripts, configuration files, and documentation for the study **"Exploring Extremophilic Viral Diversity Through Machine Learning-Based Alignment-Free Methods"**.  
The analysis uses k-mer–based approaches for both supervised and unsupervised classification of viral genomes from extremophilic environments.

---

## 📂 Repository Structure

├── scripts/ # Python and R scripts used in the analysis
├── data/ # Placeholder for input FASTA files (not included due to size)
├── results/ # Output files (CGR images, t-SNE plots, accuracy reports)
├── figures/ # Final figures used in the manuscript
├── README.md # Project documentation
└── .gitignore # Ignore large data and temp files


---

## 🧪 Methods Overview

1. **Data Acquisition**
   - Viral genomic sequences sourced from Hou et al. (2024), ENA BioProjects [PRJNA956286](https://www.ebi.ac.uk/ena/browser/view/PRJNA956286) and [PRJNA956287](https://www.ebi.ac.uk/ena/browser/view/PRJNA956287).  
   - Environmental metadata used to classify sequences as **hot spring** or **hydrothermal vent**.

2. **Preprocessing**
   - Conversion to FASTA format.
   - Quality checks with [FastQC](https://www.bioinformatics.babraham.ac.uk/projects/fastqc/).  

3. **Unsupervised Learning (SEULTA)**
   - Chaos Game Representation (CGR) generation with k = 4.
   - Dimensionality reduction via t-SNE.
   - Clustering evaluation against known environment labels.

4. **Supervised Learning (MLDSP)**
   - k-mer frequency vectors (k = 4) extracted from FASTA sequences.
   - Classification with 5-fold cross-validation.
   - Accuracy, mean, and standard deviation reported.

---

## 📊 Results Summary

- **Supervised Learning (MLDSP)**: Mean accuracy 98.26% (σ = 2.54%), exceeding the 75.1% baseline.  
- **Unsupervised Learning (SEULTA)**: Environmental label agreement of 63%, 13% above random baseline.

---

## 🔗 Citation

If you use these scripts or methods in your research, please cite:

> Vanderzanden, A. (2025). *Exploring Extremophilic Viral Diversity Through Machine Learning-Based Alignment-Free Methods*. Unpublished manuscript.

---

## ⚠️ Notes

- Raw data not included due to licensing and file size limitations.
- SEULTA pipeline is currently unpublished; included scripts assume access to the author’s implementation.
- Ensure that all software dependencies match the versions in the `environment.yml` file for reproducibility.
