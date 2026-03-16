# Predicting Perovskite Solar Cell Efficiency and Stability Using Machine Learning

**Ayush Tiwary** | CHEM 169/269 — Machine Learning for Molecules and Materials | UC San Diego | March 2026

---

## Summary

This project applies machine learning to the [Perovskite Database Project](https://www.perovskitedatabase.com/) — 43,398 solar cell devices with 410 raw features from 16,000+ published papers spanning 2009–2024 — to predict device efficiency (PCE) and stability from chemical composition and fabrication parameters. We engineer 110 chemically meaningful features, train and compare five model architectures (XGBoost, LightGBM, Random Forest, stacking ensemble, MLP neural network), and extract interpretable design rules using SHAP analysis. The best model achieves test R² = 0.671 for PCE regression and ROC-AUC = 0.678 for stability classification. Crucially, SHAP analysis recovers known perovskite chemistry — methylammonium degrades stability, lead-free compositions carry a quantifiable efficiency penalty, and SnO₂ ETLs benefit both PCE and longevity — validating that the model learns real structure-property relationships, not statistical noise.

## Problem and Motivation

Perovskite solar cells have achieved certified efficiencies of 27% (single-junction) and 33.6% (tandem with silicon), rivaling decades-old silicon technology. However, **long-term stability remains the critical barrier to commercialization** — devices degrade through methylammonium volatilization above 85°C, halide ion migration causing hysteresis, moisture intercalation forming irreversible hydrate phases, and interfacial reactions increasing contact resistance.

This project asks: **Can machine learning predict which compositions and processing conditions produce stable, high-efficiency devices?** And more importantly: **Do the ML-derived insights align with known perovskite chemistry?**

As a PhD student in Materials Science & Engineering, UC San Diego, my research focuses on perovskite photovoltaics. This project complements my experimental work by mining 15 years of published perovskite data to identify global composition-stability trends that no single lab could observe alone.

## Data Source

**Dataset:** Perovskite Database Project CSV export (`Perovskite_database_content_all_data.csv`, 83 MB)

**Source:** Jacobsson, T.J. et al., "An open-access database and analysis tool for perovskite solar cells based on the FAIR data principles," *Nature Energy* **7**, 107–115 (2022). [DOI: 10.1038/s41560-021-00941-3](https://doi.org/10.1038/s41560-021-00941-3)

**Key statistics:**
- 43,398 devices from 16,000+ peer-reviewed papers (2009–2024)
- 410 raw features per device
- PCE data: 42,396 devices (97.7% coverage), mean 12.05%, range 0–36.2%
- Stability data: 7,376 devices (17% coverage), ~49% stable / ~51% unstable at 80% retention threshold
- 465 unique perovskite compositions, dominated by MAPbI₃ (62.5%)

## Computational Approach

### Feature Engineering (110 features from 410 raw columns)

| Category | Count | Examples |
|----------|-------|---------|
| Composition | 39 | Stoichiometric fractions (9 ions), physics descriptors (tolerance factor, octahedral factor, ionic radii, electronegativity difference, A-site radius variance), binary flags |
| Fabrication | 9 | Annealing temperature/time, band gap, layer thicknesses, deposition steps |
| Additives | 12 | Cl passivation, SnF₂, alkali doping (Rb, KI), PEAI, passivators |
| Excess components | 5 | PbI₂ excess, MAI excess, stoichiometric flag, ETL layer count |
| Device architecture | 45 | ETL/HTL materials, back contact, substrate, atmosphere, solvents, deposition methods (one-hot encoded) |

Features were selected using domain-driven criteria: we excluded free-text fields, target-adjacent variables (Voc, Jsc, FF — which are components of PCE and would constitute data leakage), redundant encodings, and columns with >90% missingness.

### Model Comparison

| Model | Test R² (PCE) | Test RMSE | Test ROC-AUC (Stability) |
|-------|--------------|-----------|--------------------------|
| **Stacking Ensemble** | **0.674** | **2.99%** | — |
| XGBoost (Optuna-tuned) | 0.671 | 3.00% | **0.678** |
| LightGBM (Optuna-tuned) | 0.668 | 3.02% | — |
| MLP Neural Network | 0.574 | 3.41% | — |
| Random Forest | 0.512 | 3.66% | — |

- Hyperparameter tuning: Optuna Bayesian optimization (50 trials, 3-fold inner CV)
- Evaluation: 5-fold cross-validation (CV R² = 0.643 ± 0.005)
- Uncertainty: LightGBM quantile regression for 90% prediction intervals

### Interpretability
- SHAP values for global feature importance and directionality
- SHAP interaction analysis for non-additive feature couplings
- Chemical validation against published perovskite literature
- Classifier calibration (Brier score analysis)
- Actionable design rules with quantified effect sizes

## Route Design

**Custom Route: "The Perovskite Stability Ascent"** ([ROUTE_PROMPT.md](ROUTE_PROMPT.md))

| Exercise | Description | Status |
|----------|-------------|--------|
| 0 | Data exploration and target characterization | ✓ Completed |
| 1 | Composition feature engineering (ABX₃ parsing + physics descriptors) | ✓ Completed |
| 2 | Fabrication encoding (additives, excess components, architecture) | ✓ Completed |
| 3 | XGBoost PCE regression with Optuna tuning + model comparison | ✓ Completed |
| 4 | Stability classification with class imbalance handling | ✓ Completed |
| 5 | SHAP interpretability + chemical validation table | ✓ Completed |
| 6 | Advanced diagnostics (ablation, UMAP, learning curves, error analysis) | ✓ Completed |
| 7 | Advanced modeling (stacking, MLP, SHAP interactions, calibration, uncertainty) | ✓ Completed |
| 8 | Actionable design rules synthesis | ✓ Completed |

## Results

### Key Findings

1. **Fabrication dominates efficiency, composition dominates stability.** Feature ablation: fabrication alone R² = 0.496 vs. composition alone R² = 0.302. The full 110-feature model (R² = 0.552 in ablation CV) outperforms both.

2. **Multi-cation compositions are the strongest PCE predictor.** Number of A-site cations (SHAP importance 0.795) outranks every other feature — FA/Cs/MA triple-cation blends consistently outperform single-cation MAPbI₃.

3. **Perovskite additives are the strongest stability predictor.** Number of additives (SHAP importance 0.273) is the top stability feature — Cl⁻, alkali metals, and PEAI passivate grain boundary defects.

4. **Lead-free compositions carry a −4.0 PCE point penalty** — the single largest SHAP effect, reflecting the Sn²⁺ → Sn⁴⁺ oxidation problem.

5. **SnO₂ ETL benefits both PCE (+1.5 points) and stability (+0.3)** — unlike TiO₂, it does not photocatalyze perovskite decomposition under UV.

6. **Methylammonium degrades stability** (SHAP importance 0.177, negative direction) — quantifying MA⁺'s well-known thermal volatility above 85°C.

### Design Rules from SHAP

**For maximum PCE:** Use lead-based multi-cation compositions → DMSO co-solvent → anti-solvent quenching → SnO₂ ETL → perovskite additives.

**For maximum stability:** Minimize MA⁺ content → include grain-boundary passivators → carbon back contacts → SnO₂ ETL → optimize ETL thickness.

### Figures

The notebook generates 22+ publication-quality figures including SHAP beeswarm plots, parity plots, ROC/PR curves, UMAP composition space visualization, learning curves, feature ablation charts, classifier calibration diagrams, prediction interval plots, and design rule visualizations.

## Interpretation, Limitations, and Next Steps

### Why R² = 0.67 is meaningful
PCE depends on factors absent from any database — exact film morphology, grain boundary density, precursor purity, lab-specific humidity. Inter-lab variability alone accounts for 1–2% PCE difference for nominally identical devices. Explaining two-thirds of variance from composition and processing parameters demonstrates the model captures real chemistry.

### Limitations
1. **Observational, not causal:** SHAP identifies associations across 43K devices, not controlled experiments. Design rules are high-confidence hypotheses, not guaranteed outcomes.
2. **Stability label noise:** The 80% retention threshold aggregates diverse aging protocols — a device tested for 100 hours and one tested for 10,000 hours receive the same binary label.
3. **Composition imbalance:** MAPbI₃ comprises 62.5% of the dataset. Predictions for rare compositions carry higher uncertainty.
4. **Publication bias:** Champion devices are over-represented; failed experiments are rarely published.

### Future Directions
1. **Temporal validation** — train on pre-2020 data, test on 2022–2024 to assess forward prediction
2. **Multi-task learning** — jointly train PCE and stability to leverage shared representations
3. **Conformal prediction** — distribution-free coverage guarantees for prediction intervals
4. **Computational descriptors** — integrate DFT-calculated formation energies and band structures

## Reproducibility

### Requirements
```
Python 3.12+
pandas, numpy, matplotlib, seaborn
scikit-learn, xgboost, lightgbm
optuna, shap, umap-learn
```

### Setup and execution
```bash
# Clone and enter the repository
git clone <repo-url>
cd "Final Project"

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm optuna shap umap-learn jupyter

# On macOS, XGBoost requires OpenMP
brew install libomp

# Run the notebook
jupyter notebook Tiwary_Ayush_Perovskite_Stability_Prediction.ipynb
```

**Expected runtime:** ~50 minutes (Optuna hyperparameter tuning dominates execution time)

**Data:** Download `Perovskite_database_content_all_data.csv` from the [Perovskite Database Project](https://www.perovskitedatabase.com/) or the [Zenodo archive](https://zenodo.org/records/5834699).

## Repository Structure

```
Final Project/
├── Tiwary_Ayush_Perovskite_Stability_Prediction.ipynb   # Main notebook (85 cells)
├── Perovskite_database_content_all_data.csv              # Dataset (83 MB)
├── perovskite_structure.png                              # ABX₃ crystal structure diagram
├── device_architecture.png                               # Solar cell device stack diagram
├── degradation_mechanisms.png                            # Degradation pathways diagram
├── ROUTE_PROMPT.md                                       # Custom climbing route prompt
├── README.md                                             # This file
└── figures/                                              # Auto-generated plot outputs
```
