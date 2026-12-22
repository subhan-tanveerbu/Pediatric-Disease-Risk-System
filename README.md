# Pediatric Disease Risk Stratification System

An Explainable Machine Learning System for Pediatric Disease Prediction and High-Risk Disease Identification.

## Project Overview

The **Pediatric Disease Risk Stratification System** is a machine learning-based application designed to predict potential diseases in pediatric patients (age 0–12 years) using patient symptoms, medical evidence, age, and gender.

The system focuses on identifying high-risk pediatric diseases while providing fast predictions and interpretable results through a Streamlit web interface.

**Project Objectives:**
- Predict pediatric diseases using classical Machine Learning algorithms.
- Identify potentially high-risk diseases.
- Achieve high recall for high-risk disease detection.
- Compare multiple ML models.
- Evaluate model performance using 5-fold cross-validation.
- Analyze feature importance and model explainability.
- Evaluate age and gender-related prediction bias.
- Provide a user-friendly Streamlit interface.

## Dataset

**Dataset:** DDXPlus

The project uses pediatric patient records extracted from the DDXPlus dataset.

| Dataset | Original Records | Pediatric Records |
|---|---:|---:|
| Training | 1,025,602 | 132,757 |
| Validation | 132,448 | 17,110 |
| Testing | 134,529 | 17,366 |

- Age restriction: 0–12 years.
- Number of disease classes: 42.
- Input features include age, gender, symptoms, and medical evidence.

## High-Risk Diseases

The system specifically evaluates the following high-risk conditions:

1. Pneumonia
2. Bronchiolitis
3. Croup
4. Whooping Cough
5. Epiglottitis
6. Anaphylaxis

## Machine Learning Algorithms

Four classical machine learning algorithms were explored:

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification model |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning algorithm |
| Linear SVM | Classification using a linear decision boundary |

### Feature Engineering

Two feature strategies were evaluated:

- **Baseline Features:** Age, gender, and medical evidence indicators.
- **Engineered Features:** Baseline features with additional symptom counts, evidence counts, antecedent counts, and age bands.

The models use a preprocessing and classification pipeline to reduce data leakage.

## Model Evaluation Results

The following are the recorded leakage-fixed evaluation results:

| Model | Accuracy | High-Risk Recall | Latency |
|---|---:|---:|---:|
| Linear SVC (Engineered) | 99.84% | 100.00% | 2.176 ms |
| Linear SVC (Baseline) | 99.83% | 99.96% | 1.8703 ms |
| Decision Tree (Engineered) | 98.30% | 99.22% | 2.3544 ms |
| Decision Tree (Baseline) | 98.02% | 98.82% | 1.8622 ms |

*Results are from the recorded leakage-fixed evaluation. Latency represents the measured prediction latency.*

## Results and Visualizations

The following section displays the project's generated PNG graphs.

Place your actual result images inside the `reports/leakage_fixed/figures/` directory using these filenames:

### 1. Model Performance Comparison

![Model Performance Comparison](reports/leakage_fixed/figures/model_comparison.png)

### 2. Accuracy Comparison

![Accuracy Comparison](reports/leakage_fixed/figures/accuracy_comparison.png)

### 3. High-Risk Recall Comparison

![High Risk Recall](reports/leakage_fixed/figures/high_risk_recall.png)

### 4. Confusion Matrix

![Confusion Matrix](reports/leakage_fixed/figures/confusion_matrix.png)

### 5. Feature Importance

![Feature Importance](reports/leakage_fixed/figures/feature_importance.png)

### 6. Model Evaluation Dashboard

![Model Evaluation Dashboard](reports/leakage_fixed/figures/evaluation_dashboard.png)

*Note: These image paths are expected filenames. Replace them with the actual generated PNG filenames if your graphs use different names.*

## Application Interface

The project includes a Streamlit interface that allows users to:

- Enter patient age and gender.
- Select available medical evidence and symptoms.
- Generate disease predictions.
- View predicted pathology.
- Review risk classification and confidence where supported.
- Explore model analytics and evaluation results.

### Application Screenshot

![Streamlit Application](reports/leakage_fixed/figures/streamlit_dashboard.png)

## Technologies Used

- Python 3.11
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Structure

```text
Pediatric_Disease_Risk_System/
│
├── app.py
├── config.py
├── requirements.txt
│
├── src/
│   ├── train.py
│   └──
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│   └── leakage_fixed/
│       ├── figures/
│       └── tables/
│
└── README.md
```

## Installation and Execution

### 1. Clone Repository

```bash
git clone https://github.com/subhan-tanveerbu/Pediatric-Disease-Risk-System.git
cd Pediatric-Disease-Risk-System
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Evaluation Criteria

The project evaluates:

- Classification Accuracy
- High-Risk Recall
- Five-Fold Cross-Validation
- Prediction Latency
- Feature Importance
- Age and Gender Bias
- Model Performance Comparison

## Important Disclaimer

This project is developed for academic and educational purposes. It is an experimental machine learning prototype and is not intended to replace professional medical diagnosis or clinical decision-making.

## Author

**Subhan Tanveer**

BS Artificial Intelligence  
Bahria University Islamabad

GitHub: [subhan-tanveerbu](https://github.com/subhan-tanveerbu)

---

**Pediatric Disease Risk Stratification System | Machine Learning Semester Project**