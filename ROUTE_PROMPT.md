# The Perovskite Ascent

* **RouteID:** Custom
* **Wall:** Final Project
* **Routesetter:** Ayush Tiwary
* **Dataset:** Perovskite Database Project (Jacobsson et al., *Nature Energy* 2022) — 43,398 devices, 410 features
* **Prerequisites:** Comfortable with pandas, scikit-learn, XGBoost. Familiarity with SHAP is helpful but not required.

🧗 Start climbing!

---

## Why this route exists

Perovskite solar cells have gone from 3.8% to 27% efficiency in just 15 years — the fastest improvement of any photovoltaic technology. But they degrade. Moisture, heat, and light break them down, and nobody fully understands which compositions and fabrication choices make a device last.

This route attacks the problem with data. The Perovskite Database contains 43,398 devices from 16,000+ papers, each with its chemical formula, processing conditions, architecture, and measured performance. Instead of running experiments one at a time, you'll train ML models on the entire field's collective output and extract design rules that no single lab could discover alone.

By the end, you'll know whether machine learning can actually predict solar cell performance — and more importantly, *why* certain compositions work better than others.

## What you'll be able to do after this route

By the end, you can:

* Parse chemical formulas (ABX₃ perovskites) into ML-ready features with physics-based descriptors
* Engineer features from messy real-world data (mixed units, missing values, free-text fields)
* Train, tune, and compare gradient boosting models (XGBoost, LightGBM) using Bayesian optimization
* Interpret models with SHAP and validate that learned patterns match established chemistry
* Build stacking ensembles, calibrate classifiers, and quantify prediction uncertainty
* Extract actionable design rules from feature importance — bridging ML predictions to experimental guidance

## Key definitions

**ABX₃ Perovskite**
A crystal structure where A = monovalent cation (MA⁺, FA⁺, Cs⁺), B = divalent metal (Pb²⁺, Sn²⁺), X = halide (I⁻, Br⁻, Cl⁻). The B-site sits in an octahedral cage of X anions, with A-site cations in the voids between octahedra.

**Goldschmidt Tolerance Factor**
$t = \frac{r_A + r_X}{\sqrt{2}(r_B + r_X)}$ — predicts whether a composition forms a stable perovskite. $t \approx 0.8\text{–}1.0$ is the stable range.

**PCE (Power Conversion Efficiency)**
The percentage of incident solar energy converted to electricity. The headline metric for solar cells.

**SHAP (SHapley Additive exPlanations)**
A game-theory-based method that assigns each feature a contribution to each prediction. The only attribution method with guaranteed consistency and accuracy.

**Stacking Ensemble**
An ensemble method that trains multiple base models (e.g., XGBoost + LightGBM + Random Forest) and combines their predictions with a meta-learner (e.g., Ridge regression).

---

## Exercise 8: Design Rules

**Goal:** Synthesize SHAP analysis into concrete, experimentally actionable recommendations.

Extract the top SHAP features for both PCE and stability. For each feature, compute the mean SHAP value difference between high and low feature values — this quantifies the expected impact. Present as a decision-support table: "If you do X, expect Y% change in PCE."

**Questions:**

* Do any design rules contradict each other? (e.g., a feature that helps PCE but hurts stability)
* Which rules would be easiest for an experimentalist to implement tomorrow?
* Are there rules that surprised you — things the data says that you wouldn't have guessed from chemistry alone?

**Success check:**

* Design rules table with quantified effect sizes
* Visualization of top rules for PCE and stability
* You can articulate which recommendations are actionable vs. which need more data

🧗 Summit!

---

## Exercise 7: Advanced Modeling

**Goal:** Push beyond single models with ensembles, neural networks, calibration, and uncertainty.

Build a stacking ensemble (XGBoost + LightGBM + Random Forest, Ridge meta-learner). Train an MLP neural network as a deep learning baseline. Compute SHAP interaction values to find synergistic feature pairs. Calibrate the stability classifier with isotonic regression. Implement quantile regression for 90% prediction intervals.

**Questions:**

* Does the stacking ensemble beat the best individual model? By how much?
* Why do tree-based models outperform the neural network on this tabular data?
* When the model says "70% stable," is that probability reliable? How do you check?
* What does a wide prediction interval tell an experimentalist?

**Success check:**

* Stacking ensemble results (R² and ROC-AUC)
* MLP comparison table
* SHAP interaction plot with top feature pairs
* Calibration reliability diagram
* Uncertainty quantification plot with coverage statistics

🤸 Deadpoint up

---

## Exercise 6: Advanced Diagnostics

**Goal:** Stress-test your models before trusting them.

**Feature ablation:** Retrain using only composition features, only fabrication features, and the full set. Which group contributes more? **UMAP:** Project the 110-feature space to 2D. Do devices with similar compositions cluster together? **Learning curves:** Plot training and validation scores vs. dataset size. Is the model overfitting, underfitting, or data-limited? **Error analysis:** Where does the model fail? Are errors random or systematic?

**Questions:**

* Is PCE driven more by "what it's made of" or "how it was made"?
* What does the train-validation gap tell you about model capacity?
* If validation score is still rising at full training size, what should you do?
* Do the worst predictions share any characteristics?

**Success check:**

* Feature ablation bar chart with R² for each subset
* UMAP scatter plot colored by composition family
* Learning curves for both PCE and stability models
* Error analysis with distribution and Q-Q plots

🧱 Stem up

---

## Exercise 5: SHAP Interpretability

**Goal:** Understand *why* the models make their predictions — and validate against known chemistry.

Compute SHAP values for both the PCE regressor and stability classifier. Generate beeswarm plots (top 20 features). Create dependence plots for the top 6 stability features. **Critically:** check whether the model's top features align with established perovskite chemistry literature.

**Questions:**

* Does the model think MA content helps or hurts stability? Does this match the literature?
* Is lead-free (Sn-based) good or bad for PCE according to SHAP? Why, chemically?
* Are there any top SHAP features that surprise you — things you wouldn't have predicted from chemistry?
* If a SHAP feature contradicts known science, what should you conclude — the model is wrong, or the model found something new?

**Success check:**

* SHAP beeswarm plots for PCE and stability
* Top 20 features table with importance values
* SHAP dependence plots for key features
* Chemical validation table: SHAP finding → chemical explanation → literature support

🤚 Undercling up

---

## Exercise 4: Stability Classification

**Goal:** Predict whether a device will be stable (≥80% PCE retention).

Define binary labels from the continuous retention data. Train an XGBoost classifier with Optuna tuning (50 trials, stratified CV). Handle class imbalance with `scale_pos_weight`. Evaluate with ROC-AUC, PR-AUC, and confusion matrix.

**Questions:**

* Why is stability harder to predict than PCE?
* What does ROC-AUC = 0.68 mean in practical terms?
* The confusion matrix shows trade-offs between false positives and false negatives. Which is worse for a solar cell manufacturer — predicting a bad device is good, or predicting a good device is bad?

**Success check:**

* Tuned stability classifier with Optuna
* ROC curve, PR curve, and confusion matrix
* 5-fold stratified CV results
* You can explain why stability prediction is harder than PCE

🦵 Layback up

---

## Exercise 3: XGBoost PCE Regression

**Goal:** Predict how efficient a solar cell will be from its 110 features.

Split data 80/20. Tune XGBoost with Optuna (50 trials, 3-fold inner CV). Train LightGBM and Random Forest for comparison. Evaluate all models with R², RMSE, MAE, and 5-fold cross-validation. Plot parity plots (predicted vs. measured).

**Questions:**

* What does R² = 0.67 mean? Is that good for this problem?
* The train R² is higher than test R². How much gap is acceptable before you worry about overfitting?
* Why does Random Forest perform worse than XGBoost and LightGBM?
* Looking at the parity plot, where does the model struggle most?

**Success check:**

* Optuna-tuned XGBoost, LightGBM, and Random Forest
* Comparison table with R², RMSE, CV scores
* Parity plots for all three models
* Train vs. test R² gap reported

🦵 Toe hook up

---

## Exercise 2: Fabrication and Architecture Encoding

**Goal:** Encode how the solar cell was made — not just what it's made of.

Extract continuous features (annealing temperature/time, band gap, layer thicknesses). Parse perovskite additives into chemically grouped boolean flags (Cl passivation, SnF₂ for Sn stabilization, alkali doping, 2D capping agents). Extract excess component information (PbI₂ excess, stoichiometric flag). One-hot encode categoricals (atmosphere, solvents, deposition method, ETL/HTL materials, architecture, substrate).

**Questions:**

* Why does "how you make it" matter as much as "what it's made of"?
* Some fabrication parameters have many categories (e.g., 50+ solvents). How do you decide which to keep?
* What's the risk of one-hot encoding a feature with too many categories?

**Success check:**

* Continuous, boolean, additive, excess, and categorical features extracted
* Total feature count: ~110
* Feature breakdown printed and verified

🦶 Smear up

---

## Exercise 1: Composition Feature Engineering

**Goal:** Turn chemical formulas into numbers a model can learn from.

Parse ABX₃ compositions into stoichiometric fractions (MA_frac, FA_frac, Cs_frac, etc.). Compute physics-based descriptors: Goldschmidt tolerance factor $t$, octahedral factor $\mu$, weighted ionic radii, electronegativity difference $\Delta\chi_{\text{B–X}}$, A-site radius variance. Create binary flags for mixed-cation, mixed-halide, inorganic, and lead-free compositions.

**Questions:**

* Why use continuous fractions instead of just binary "has_FA" flags?
* What chemical information does the tolerance factor encode that composition flags don't?
* A composition with $t = 0.95$ vs. $t = 0.85$ — which is more structurally stable, and why?

**Success check:**

* Composition parser works on all major families (MAPbI, CsFAMAPbBrI, FAMAPbI, etc.)
* 39 composition features extracted (9 fractions + 20 flags + 10 physics descriptors)
* Box plots showing composition effects on PCE

💪 Mantle up

---

## Exercise 0: Data Exploration

**Goal:** Understand the dataset before touching any ML.

Load the Perovskite Database (43,398 devices, 410 columns). Identify target variables: PCE for efficiency, PCE retention for stability. Assess data coverage — how many devices have PCE? How many have stability data? Visualize the PCE distribution, analyze composition diversity, and map missing values.

**Questions:**

* How many unique compositions are in the dataset? Is that a lot?
* One composition dominates. Which one, and what percentage of devices use it?
* Stability data is available for only ~17% of devices. Is that enough to train a model?
* Looking at the missing value heatmap, which features are most and least complete?

**Success check:**

* Dataset loaded and shape printed
* PCE histogram and year-vs-PCE scatter
* Top 10 compositions listed with counts
* Missing value analysis for key features
* Stability subset created with class balance reported

🦶 First move

---

## Background: Perovskite Solar Cells

Perovskite solar cells use metal-halide compounds with the ABX₃ crystal structure. The A-site (MA⁺, FA⁺, Cs⁺) sits in the voids between corner-sharing BX₆ octahedra (B = Pb²⁺ or Sn²⁺, X = I⁻, Br⁻, or Cl⁻). This structure is remarkably tunable — mixing ions on each site changes the band gap, charge transport, and stability.

Since the first 3.8% device in 2009, perovskites have reached 27% efficiency (single junction) and 33.6% in tandems with silicon. The key barrier to commercialization is **stability**: these devices degrade through methylammonium volatility, halide migration, moisture sensitivity, and interfacial reactions.

The Perovskite Database Project compiles 43,398 device records from 16,000+ published papers, making it possible to study composition-performance relationships at a scale no single lab could achieve.

🧗 Base Camp — Start here and climb your way up!
