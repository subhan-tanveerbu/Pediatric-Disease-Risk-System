# Pediatric Disease Risk Stratification System

**Course:** AIC-301 Machine Learning Semester Design Project (CCP)  
**Project:** Machine Learning-Based Pediatric Disease Risk Stratification System  
**Implementation:** Python 3.11, scikit-learn, Streamlit, CPU-only

> **Safety and scope:** This is an academic decision-support prototype trained on synthetic DDXPlus data. It is not a medical device, does not provide a diagnosis, and must not be used for patient care. Synthetic-data performance is not evidence of clinical validity.

## 1. Assignment alignment

The implementation addresses the assignment's stated requirements: pediatric age filtering (age ≤ 12), structured evidence preprocessing, derived features, multiple classical ML algorithms, hyperparameter tuning, 5-fold CV, confusion matrices, accuracy/precision/recall/F1, high-risk recall, CPU latency, feature importance, demographic analysis, and an interactive prediction interface.

The assignment's six explicitly named High-Risk pathologies are mapped to the binary High Risk group:
- Pneumonia
- Bronchiolitis
- Croup
- Whooping cough
- Epiglottitis
- Anaphylaxis

All other pathologies are labelled **Not High-Risk**, not medically Low Risk. The assignment does not provide a validated low/moderate/high mapping for every other DDXPlus condition. A clinician-reviewed mapping would be required before using more granular severity labels.

## 2. Dataset and citation

DDXPlus is a synthetic dataset (approximately 1.3 million patients, 49 pathologies, 223 evidences) released under CC-BY. The official English release is linked from https://mila-iqia.github.io/ddxplus/ and hosted on Figshare. Downloading is a separate explicit step because the data files are large.

Run:
```powershell
python -m src.data_download
```

The script obtains the English release files from the Figshare article API. Expected files:
- `release_evidences.json`
- `release_conditions.json`
- `release_train_patients.zip`
- `release_validate_patients.zip`
- `release_test_patients.zip`

If the upstream article changes, follow the official dataset page and update `ARTICLE_ID` in `src/data_download.py`. Do not substitute an unofficial dataset without documenting it.

**Dataset paper:**  
Abacha, A. B., et al. (2022). *A large-scale dataset for automatic differential diagnosis*. NeurIPS Datasets and Benchmarks. Cite the original paper and dataset release in your final report.  
Official dataset: https://mila-iqia.github.io/ddxplus/  
GitHub documentation: https://github.com/mila-iqia/ddxplus

## 3. Windows setup (Python 3.11)

Open PowerShell in this folder:
```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Run the experiment

Download data first, then:
```powershell
python -m src.train
```

For a small pipeline smoke test (not final academic results):
```powershell
python -m src.train --max-train-rows 20000 --models LogisticRegression DecisionTree
```
A capped run is for debugging only. It must not be presented as the final experiment.

Then generate reports:
```powershell
python -m src.evaluate_report
python -m src.explainability
```

Launch interface:
```powershell
streamlit run app.py
```

Run unit tests:
```powershell
pytest -q
```

## 5. Experimental protocol

1. Use the official train/validation/test partitions.
2. Filter each partition to AGE ≤ 12 before model development.
3. Fit feature vocabulary, imputation, and scaling on training data only.
4. Tune each estimator using stratified 5-fold CV on the training partition.
5. Use validation results for model comparison and selection.
6. Refit selected configurations on train + validation.
7. Evaluate the held-out test partition once. Do not tune against test results.
8. Report CV mean ± standard deviation, validation and test results separately.
9. Measure CPU inference latency after a warm-up. Report hardware, sample count, and timing methodology.

The pipeline compares two feature strategies:
- Baseline: age, sex, and observed evidence tokens.
- Engineered: baseline plus evidence count, symptom count, antecedent count, and age-band feature.

The evidence count, symptom count, and antecedent count are derived from the evidence tokens. The antecedent classification comes from the released evidence metadata. The model vocabulary is learned only from the training data.

Class imbalance is addressed through estimator `class_weight` settings. Resampling is not applied by default, avoiding synthetic oversampling of high-dimensional evidence tokens. If resampling is later tested, it must occur inside each training fold only.

## 6. Models and tuning

Four CPU-compatible classical models are implemented:
- Logistic Regression
- Decision Tree
- Random Forest
- Linear SVM (`LinearSVC`)

Grid search uses 5-fold `StratifiedKFold` with fixed random seed 42. The primary tuning scorer is assignment-defined High-Risk recall. Accuracy and weighted F1 are also recorded. This choice prioritizes the assignment's high-risk sensitivity requirement; it can reduce precision or overall accuracy, which must be discussed.

## 7. Metrics and interpretation

Generated artefacts are written to:
- `reports/tables/model_comparison.csv`
- `reports/tables/cross_validation.csv`
- `reports/tables/classification_report_*.csv`
- `reports/tables/bias_*.csv`
- `reports/tables/latency_*.csv`
- `reports/tables/permutation_importance_*.csv`
- `reports/figures/confusion_*.png`

No performance result is prefilled. The test-target flags are computed only after execution. A model meets the assignment's numerical constraints only if measured held-out test accuracy ≥ 0.85, High-Risk recall ≥ 0.92, and CPU latency ≤ 2,000 ms per patient.

**Important implementation note:** `LinearSVC` does not produce calibrated class probabilities. The interface therefore does not display its decision score as confidence. For probability-based confidence, use a probability-capable estimator or add calibration using validation data without touching the test set.

Permutation importance reports the change in High-Risk recall after permuting one feature at a time. It is global model reliance, not causality. For an individual prediction, the interface displays the exact selected evidence and output; do not claim these inputs are causal explanations. The interface also computes local evidence-ablation impacts: it removes each selected evidence token in turn and measures the change in the selected-class score. This is an approximate model-sensitivity explanation, not causality or clinical reasoning.

## 8. Bias and ethics

The evaluation script reports performance by sex and age bands 0–2, 3–5, 6–9, and 10–12. Inspect subgroup sizes and confidence intervals before interpreting gaps. The rubric asks that gaps greater than five percentage points be identified and mitigation be measured. This repository produces the subgroup metrics but does not automatically claim mitigation. If a gap is observed, test a justified method (e.g., reweighting) on training data, compare before/after subgroup metrics, and retain the untouched test set for final confirmation.

Ethical concerns include synthetic-to-real distribution shift, under-representation of demographic subgroups, false reassurance, missed high-risk cases, over-reliance by junior staff, and the difference between model confidence and clinical certainty. Human clinical assessment remains essential.

## 9. Known limitations to resolve during experiments

- DDXPlus is synthetic; no PIMS records are included.
- Filtering to age ≤ 12 changes class prevalence and may leave limited examples for some pathologies. The dataset audit must report this.
- The assignment gives six high-risk examples but does not define a severity tier for all remaining diseases; therefore the implementation uses a binary risk mapping.
- A predicted non-high-risk disease does not rule out a serious condition.
- The initial UI asks users to select evidence items. For categorical/multi-choice evidence, a value is selected after the evidence is chosen. Review the evidence dependency metadata before using it as a clinical workflow.
- Hyperparameter searches can be computationally expensive on the full pediatric dataset. Use the capped run only for debugging, then run full experiments for submission.
- If a target is not achieved, document the result and investigate class support, errors, thresholds, and trade-offs. Never change the held-out test set to force a target.

## 10. Report checklist

Include:
- Dataset source, licence, citation, and synthetic-data limitation.
- Raw and pediatric row counts and class distribution per split.
- Missing-value analysis and evidence parsing validation.
- At least two engineered features and the feature-strategy comparison.
- Class imbalance strategy and rationale.
- Search grids, random seed, and 5-fold CV mean ± SD.
- Validation and held-out test metrics for every model.
- Confusion matrices and per-class error analysis.
- High-Risk recall and support count.
- CPU hardware and latency protocol.
- Global feature importance and individual explanation examples.
- Age/sex subgroup metrics, gap analysis, and measured mitigation if required.
- Model selection rationale and limitations.
- Similarity/originality and external citations according to course policy.

## 11. Viva preparation

Be ready to explain:
1. Why the pediatric filter is applied before training.
2. Why train/validation/test splits are kept separate.
3. Why stratified 5-fold CV is used.
4. Why High-Risk recall is prioritized during tuning.
5. How class weights address imbalance.
6. Why resampling must occur only within training folds.
7. Why accuracy alone is insufficient.
8. What a confusion matrix reveals about missed High-Risk cases.
9. Why DDXPlus cannot establish clinical validity.
10. Why model confidence is not the same as probability of safety.
11. How subgroup performance gaps are calculated.
12. Why CPU latency must be measured on the target hardware.

## 12. Reproducibility

- Fixed random seed: 42.
- Python version: 3.11.
- Preserve raw data and record its release/version.
- Do not overwrite the original dataset.
- Keep logs and generated CSVs/figures for the final report.
- Record CPU model, RAM, OS, package versions, and experiment command.
