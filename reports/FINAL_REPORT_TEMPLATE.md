# Academic Report — Final Submission Template

> **Do not submit this template with blank or invented experimental results.** Populate every bracketed field from actual run artefacts.

## Cover page
- Project title: Machine Learning-Based Pediatric Disease Risk Stratification System
- Course: AIC-301 Machine Learning
- Semester: Spring 2026
- Instructor: Nabia Khalid
- Student name(s): [Add names and IDs]
- Submission date: [Date]

## Abstract
[Summarize the objective, DDXPlus synthetic dataset, pediatric cohort, algorithms, evaluation protocol, measured results, and limitations. State clearly that this is not clinically validated.]

## 1. Introduction and problem definition
[Describe the assignment's illustrative pediatric outpatient triage context. Do not present the illustrative PIMS patient-load figures as official hospital statistics.]

## 2. Dataset description and acquisition
- Official DDXPlus English release and CC-BY licence.
- Cite the dataset paper and release.
- Report original train/validation/test row counts.
- Report pediatric (AGE ≤ 12) row counts and exclusions.
- Report class distribution and support for each split.
- Describe the synthetic-data limitation.

## 3. Preprocessing and feature engineering
- EVIDENCES parsing and validation.
- Missing age handling and categorical sex representation.
- Evidence token encoding and scaling.
- Derived features: evidence count, symptom count, antecedent count, age band.
- Compare baseline and engineered feature strategies using validation recall/F1.
- Explain class imbalance and class-weight strategy.
- Describe leakage prevention.

## 4. Experimental methodology
- Models: Logistic Regression, Decision Tree, Random Forest, Linear SVM.
- Search spaces and selected hyperparameters.
- Stratified 5-fold CV, fixed random seed 42.
- Validation model selection.
- Train+validation refit and untouched test evaluation.
- CPU hardware/software environment.

## 5. Results
Insert generated `model_comparison.csv` and `cross_validation.csv`.
For each model report:
- CV High-Risk recall mean ± SD.
- Validation accuracy, precision, recall, F1, High-Risk recall.
- Test accuracy, precision, recall, F1, High-Risk recall.
- CPU latency in milliseconds.
- Whether each assignment constraint was met.

## 6. Confusion matrix and error analysis
Insert each confusion matrix. Discuss false negatives for the six assignment High-Risk diseases, class-wise weaknesses, and support counts.

## 7. Interpretability
Insert global permutation-importance results. Provide local ablation explanation examples. Explain that importance is model association/sensitivity, not causality.

## 8. Bias and ethics
Report age and sex subgroup sample sizes and metrics. Identify gaps greater than five percentage points. If mitigation was applied, show before/after results and explain that it was fitted using training data only. Discuss synthetic-to-real shift, missed High-Risk cases, false reassurance, and over-reliance.

## 9. System implementation and latency
Describe Streamlit inputs, output, disclaimer, CPU inference, and measured latency protocol. Include screenshots from the actual running app.

## 10. Model selection and trade-offs
Justify selection using measured held-out results, recall, accuracy, precision, interpretability, and latency. If no model meets all three client thresholds, state that explicitly and explain the next steps.

## 11. Limitations and future work
Discuss synthetic data, lack of PIMS records, unvalidated risk mapping for non-High-Risk conditions, evidence elicitation/dependency limitations, probability calibration, and need for prospective clinical validation.

## 12. Conclusion
[Summarize actual findings only. Do not claim clinical safety or deployment readiness.]

## References
1. DDXPlus official dataset: https://mila-iqia.github.io/ddxplus/
2. DDXPlus repository: https://github.com/mila-iqia/ddxplus
3. DDXPlus paper: *A large-scale dataset for automatic differential diagnosis*, NeurIPS Datasets and Benchmarks (2022).
4. Scikit-learn documentation: https://scikit-learn.org/stable/
5. Streamlit documentation: https://docs.streamlit.io/
