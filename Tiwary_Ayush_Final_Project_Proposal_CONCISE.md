# CHEM 169/269 Final Project Proposal
## Predicting Perovskite Solar Cell Stability from Composition and Fabrication Parameters

**Student:** Ayush Tiwary
**Date:** March 5, 2026
**Proposal Deadline:** Friday, March 6, 2026, 11:59 PM

---

## 1. Scientific Problem/Question

Perovskite solar cells have achieved >36% power conversion efficiency (PCE), rivaling silicon, but **long-term stability remains the critical bottleneck preventing commercialization**. Devices degrade under operational conditions (light, heat, humidity), with lifetimes measured in hundreds of hours versus the 25-year standard required for commercial solar panels.

**This project addresses:** Can machine learning predict device stability from chemical composition (ABX3 perovskite structure) and fabrication parameters (annealing conditions, solvents, device architecture)? Specifically, I will:
1. Predict PCE from composition and processing conditions (regression)
2. Classify devices as stable vs unstable based on degradation data (binary classification)
3. Use SHAP interpretability to validate predictions against known perovskite chemistry and extract actionable design rules

---

## 2. Motivation

As a PhD student in Materials Science at UC San Diego (Fenning Research Group), my research focuses on perovskite photovoltaics through synchrotron-based interface characterization and phase-field modeling. This project complements my experimental work by addressing a critical gap: **we currently lack predictive frameworks connecting composition + processing to long-term stability**.

While my lab work uses rigorous characterization (X-ray microscopy, structure-property probes) to study individual devices, the Perovskite Database's 43,000+ devices offer a macroscopic view revealing global trends impossible to capture experimentally. The machine learning aspect aligns with my broader interest in AI-assisted workflows that accelerate materials R&D.

**The goal is mechanistic understanding:** Which chemical and processing levers actually control stability? Can we identify underexplored composition space with Pareto-optimal performance (high efficiency AND high stability)?

---

## 3. Exact Dataset(s)

**Dataset:** Perovskite Database Project CSV export
**Source:** https://github.com/Jesperkemist/perovskitedatabase_data (Jacobsson et al., Nature Energy 2022, DOI: 10.1038/s41560-021-00941-3)
**File:** `Perovskite_database_content_all_data.csv` (83 MB, locally verified at `/Users/ayushtiwary/Desktop/Chem 269/Final Project/`)

**Dataset Statistics (Verified):**
- **43,398 devices × 410 features**
- **PCE (efficiency):** 42,396 samples (97.7% coverage), range 0-36.2%, mean 12.05%
- **Stability:** 7,376 samples (17% coverage) with `Stability_PCE_end_of_experiment` data
- **Compositions:** 465 unique formulations; top: MAPbI (27,117 devices, 62.5%)

**Key Features:**
- **Composition:** A/B/X-site ions (MA, FA, Cs, Pb, Sn, I, Br, Cl), stoichiometric coefficients, Goldschmidt tolerance factor
- **Fabrication:** Annealing temp/time, solvents (DMF, DMSO), deposition method (spin-coating, blade-coating), atmosphere (N2, air)
- **Architecture:** ETL/HTL materials (TiO2, SnO2, Spiro-OMeTAD), device structure (n-i-p, p-i-p), layer thicknesses

**Feasibility:** 83 MB fits in Colab (12.7 GB RAM), XGBoost trains in ~10 minutes, sufficient samples for train/val/test splits.

---

## 4. Computational Approach

### Preprocessing & Feature Engineering
- **Composition:** Parse ABX3 formulas (e.g., "Cs0.05FA0.79MA0.16PbI2.49Br0.51") into ion counts, stoichiometric ratios, ionic radii, electronegativity, tolerance factor, mixed-halide flags
- **Fabrication:** One-hot encode categorical (solvents, methods, atmosphere), normalize continuous (temps, times, thicknesses), median imputation for missing values
- **Architecture:** Binary presence/absence for ETL/HTL materials, architecture type encoding
- **Final feature count:** ~150-200 features after encoding

### Baseline Models
1. **XGBoost Regression (PCE prediction):**
   - Target: `JV_default_PCE` (42,396 samples)
   - Temporal split: Train on pre-2020 papers, test on 2022+ (prevents citation leakage)
   - Metrics: RMSE, MAE, R²

2. **XGBoost Classification (Stability prediction):**
   - Target: Binary stable (final PCE ≥ 80% initial) vs unstable (< 80%)
   - 7,376 samples with stability data
   - Handle class imbalance with SMOTE or class weights
   - Metrics: ROC-AUC, Precision-Recall AUC, F1 score

3. **Random Forest Comparison:** Validate XGBoost performance gains

### Stretch Goal: SHAP Interpretability (High Priority)
- Compute SHAP values for feature importance
- **Chemical validation:** Check if top features align with known mechanisms:
  - Cs content → stability ↑ (ionic radius stabilization)
  - Mixed I/Br halides → PCE ↑, stability ↓ (phase segregation tradeoff)
  - N2 atmosphere → stability ↑ (prevents oxidation)
- Generate actionable design rules: "Devices with >10% Cs show 1.5× higher T80 stability"

### Optional Stretch Goals (Descope if Time-Limited)
- **Multi-task learning:** Joint neural network predicting PCE AND stability (tests if shared representations help)
- **Contrastive learning:** Learn composition embeddings, visualize stable/unstable clustering via UMAP

**Expected Outputs:**
- Performance comparison tables (XGBoost vs Random Forest for both tasks)
- SHAP beeswarm plots showing top 20 features with directionality
- Predicted vs actual scatter plots, ROC/PR curves, confusion matrix
- Chemical design rules document (top 5 insights with effect sizes)

---

## 5. Final Route + Solution Plan

**Custom Route:** "The Perovskite Stability Ascent" (Grade 5.12a)

**Exercises:**
0. **Data Exploration:** Load 43K devices, visualize PCE distributions, characterize stability data sparsity, identify missing value patterns
1. **Composition Feature Engineering:** Parse ABX3 formulas into chemical features, compute tolerance factor, validate with known stable compositions
2. **Fabrication Encoding:** One-hot encode solvents/methods/atmosphere, normalize temperatures, handle missing data
3. **XGBoost PCE Baseline:** Train regression model, evaluate with temporal split, analyze residuals
4. **Stability Classification:** Train binary classifier, handle class imbalance, optimize threshold
5. **SHAP Interpretability:** Compute feature importance, validate against known chemistry, extract design rules

**Deliverables:**
- Jupyter notebook with all exercises and markdown explanations
- GitHub repository with README summarizing results
- Performance tables and publication-quality figures (SHAP plots, predictions, ROC curves)
- Chemical design rules summary (3-5 pages)

---

## 6. Risks and Backup Plan

| Risk | Mitigation | Backup |
|------|-----------|--------|
| **Sparse stability data (4.2% T80 coverage)** | Use `Stability_PCE_end_of_experiment` (17% coverage) for binary classification | Predict "stability measured" vs "not measured" (100% coverage) to analyze selection bias |
| **Composition parsing fails** | Use chemparse/pymatgen libraries, validate on top 10 compositions | One-hot encode top 50 compositions as categorical, "Rare" for others |
| **SHAP contradicts known chemistry** | Investigate data entry errors, check feature engineering | Report as "unexpected finding", propose experimental validation |
| **Colab timeout/memory** | XGBoost is efficient; use batch processing for neural networks | Subsample to 20K devices (stratified by composition) |
| **Multi-task underperforms** | Valid research finding (task conflict) | Focus on single-task baselines, report negative result |

**Decision Checkpoint:** By March 8, if composition parsing success rate < 70%, pivot to backup dataset (Materials Project Band Gap).

**Descoping Strategy:**
- **Must complete:** Exercises 0-4 (baselines) + Exercise 5 (SHAP)
- **Optional:** Multi-task learning, contrastive learning
- **Skip:** Graph neural networks (time-intensive, low priority)

---

## Summary

This project applies machine learning to the Perovskite Database (43,398 devices) to predict solar cell stability from composition and fabrication parameters. Using XGBoost baselines and SHAP interpretability, I will validate predictions against known perovskite chemistry and extract actionable design rules. The work directly complements my PhD research on perovskite interfaces and aligns with course themes of molecular representation, property prediction, and model interpretability.

**Timeline:** Proposal due March 6, final submission March 17 (12 days; ~8-10 hours estimated work).
