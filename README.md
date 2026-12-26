# Multimodal Machine Learning for Non-Routine ED Disposition After Winter Sports Injuries (NEISS, 2016–2025)

Reproducible analysis code, summary tables, figures, pre-scoring integrity manifests, and local research prototype for:

> **Incremental predictive value of clinical narratives for non-routine emergency department disposition after winter sports injuries: development and temporal validation in US NEISS records (2016–2025)**  
> Yang Jia¹, Weiming Zhao², Sifan Zhang¹  
> ¹ Winter Olympic College, Harbin Sport University, Harbin, 150008, China  
> ² Tourism College, Altay Vocational and Technical College, Altay, 836599, China  
> Correspondence: `yangjia4000@163.com`

---

## Overview

This repository implements an end-to-end, leakage-controlled modeling and temporal validation pipeline using public-use US Consumer Product Safety Commission (CPSC) National Electronic Injury Surveillance System (NEISS) annual archives (2016–2025) for four non-motorized winter sports (`3283` snow skiing, `5031` snowboarding, `3255` ice skating, and `1279` ice hockey):

- **Development cohort (2016–2022)**: 15,259 eligible ED visits (971 non-routine dispositions; 6.36%).
- **Temporal validation cohort (2023–2025)**: 7,808 eligible ED visits (595 non-routine dispositions; 7.62%).
- **Primary multimodal model (`Fusion-A`)**: Frozen `emilyalsentzer/Bio_ClinicalBERT` embeddings (max 160 WordPieces, 0% truncation) compressed to 64 fold-fit principal components and combined with coded predictors (excluding recorded race) in LightGBM with out-of-fold Platt calibration.
- **Key sensitivity & audit suites**: 2,000-resample hospital PSU cluster bootstrap, 5-fold `StratifiedGroupKFold` by PSU, within-PSU concordance, hospital-stratum adjustment and linear probe, 2019–2022 secondary injury fields ladder (Groups A–D), admission/fatality-only outcome, pre-diagnostic and earliest-input proxies, matched 64-D `TF-IDF (1–2 gram) + SVD + LightGBM` lexical baseline, exact coalition clinical-span Shapley values, and threshold workload analysis.

---

## Repository Structure

```text
neiss-winter-sports-multimodal-ed/
├── src/                         # End-to-end pipeline scripts (01–09 + submission_results.py)
├── app/                         # Local CPU Streamlit research prototype & pinned requirements
├── outputs/
│   ├── tables/                  # Machine-readable summary CSVs (Tables 1–3, S1–S7)
│   ├── figures/                 # Publication figures (Fig. 1–5, PDF & PNG) and plotting data
│   └── models/revision/         # Pre-scoring SHA-256 verification manifests & run metadata (JSON)
├── docs/
│   └── g1_ingestion_audit.csv   # Annual CPSC file ingestion counts and integrity summary
├── LICENSE                      # MIT License
└── README.md
```

> **Note on data and large artifacts**: Raw CPSC NEISS annual archives, intermediate `.parquet` cohorts, trained binary model weights, and row-level narrative audit logs are excluded from this repository. All summary results can be reproduced directly from official CPSC public-use downloads using the scripts below.

---

## Data Acquisition

1. Download the official public-use annual NEISS files for **2016–2025** from the CPSC archive:  
   https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data
2. Place the downloaded annual files into `data/raw/` at the repository root.

---

## Environment & Reproduction

Recorded reference environment (see Supplementary Table S3b):

- **OS / Hardware**: Windows, Intel Core i9-12900H, 32 GiB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB VRAM)
- **Runtime**: Python 3.12, PyTorch 2.7.1+cu118, Transformers 4.57.6, NumPy 2.4.6, pandas 3.0.6, PyArrow 26.0.1, scikit-learn 1.8.0, SciPy 1.18.1, joblib 1.6.0, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, Matplotlib 3.11.2
- **Pretrained encoder**: `emilyalsentzer/Bio_ClinicalBERT` (revision `3c22c28ae9c1619228e31dc7630645fee6081c98`)

Run scripts `01`–`07` in order from the repository root to reproduce the cleaned cohorts, trained models, summary CSV tables, figures, and local Streamlit prototype artifacts (the pinned `emilyalsentzer/Bio_ClinicalBERT` checkpoint at revision `3c22c28ae9c1619228e31dc7630645fee6081c98` downloads automatically if not cached locally):

```bash
python src/01_ingest_clean.py
python src/02_leakage_scrub.py
python src/02_leakage_scrub.py --narrative-format-audit
python src/03_train_tabular.py --threads 6
python src/04_train_multimodal.py --device cuda --threads 6
python src/05_evaluate_explain.py --full-rebuild --device cuda --threads 6
python src/06_plot_figures.py
python src/07_supplementary_tables.py
```

*(Note: `src/08_export_bmc_submission.py` and `src/09_verify_submission.py` are offline manuscript typesetting and Word-export verification utilities used when the private `manuscript/` Markdown drafts are present.)*

---

## Local Research Prototype (Streamlit)

After running scripts `01`–`05` to generate the locked primary model bundle under `outputs/models/revision/`, launch the local CPU research prototype with:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

> **Intended use disclaimer**: This codebase and research prototype are provided strictly for retrospective surveillance methodology and reproducibility research. They are **not** validated for real-time bedside emergency triage or clinical decision-making.

---

## License

This repository is released under the [MIT License](LICENSE).
