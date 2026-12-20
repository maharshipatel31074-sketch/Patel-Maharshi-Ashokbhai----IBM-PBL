# Smart Healthcare Recommendation System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-red)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An **educational AI/ML decision-support system** that predicts the probability of 30-day hospital readmission for diabetic patients using real historical hospitalization data from the UCI Machine Learning Repository.

> ⚠️ **Disclaimer:** This is an educational project. It is NOT a certified medical device and must not be used for clinical decision-making. All suggestions are general and informational.

---

## Features

- 🔮 **Readmission Risk Prediction** — Predict 30-day readmission probability from patient hospitalization data
- 📊 **Risk Classification** — High / Moderate / Low risk categories with probability scores
- 💡 **Follow-up Recommendations** — Context-aware, non-prescriptive care suggestions
- 📈 **Analytics Dashboard** — Model performance, feature importance, risk distribution
- 🗂 **Prediction History** — Save, review and export prediction records
- 🤖 **Multiple ML Models** — Logistic Regression, Random Forest, Gradient Boosting

---

## Dataset

**UCI Diabetes 130-US Hospitals for Years 1999-2008**

| Attribute   | Value |
|-------------|-------|
| Source      | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) |
| Records     | 101,766 patient encounters |
| Features    | 50 columns |
| Target      | 30-day readmission (`<30` = readmitted) |
| License     | CC BY 4.0 |
| Citation    | Clore, M., et al. (2014). Diabetes 130-US Hospitals for Years 1999-2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J |

---

## Project Structure

```
Smart_Healthcare_Recommendation/
│
├── app.py                  # Streamlit dashboard
├── train_model.py          # Model training script
├── requirements.txt        # Python dependencies
├── README.md
├── LICENSE
│
├── dataset/
│   ├── diabetic_data.csv   # UCI dataset (original)
│   └── IDS_mapping.csv     # ID mappings
│
├── models/
│   └── best_model.joblib   # Saved trained model
│
├── src/
│   ├── preprocessing.py    # Data pipeline
│   ├── prediction.py       # Inference engine
│   ├── recommendation.py   # Recommendation engine
│   └── evaluation.py       # Metrics & visualisation
│
├── results/
│   ├── model_metrics.json  # Evaluation metrics
│   └── model_comparison.csv
│
├── tests/
│   └── test_app.py         # Pytest test suite
│
└── screenshots/            # Application screenshots
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

This will:
- Load and preprocess the UCI dataset (101,766 records)
- Train Logistic Regression, Random Forest, and Gradient Boosting
- Select the best model based on ROC-AUC
- Save the trained model to `models/best_model.joblib`
- Save evaluation metrics to `results/`

Training typically takes 2–5 minutes depending on your machine.

### 3. Launch the application

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

### 4. Run tests

```bash
pytest tests/test_app.py -v
```

---

## Model Performance

After training, performance metrics are saved to `results/model_comparison.csv`. The best model is selected based on ROC-AUC on a held-out test set.

Models trained:
1. **Logistic Regression** — Baseline linear classifier
2. **Random Forest** — Ensemble of decision trees (200 estimators)
3. **Gradient Boosting** — Sequential boosting (200 estimators)

Class imbalance is handled via class weighting (positive class ≈ 11%).

---

## Application Pages

| Page | Description |
|------|-------------|
| 📊 Dashboard | Overview metrics, risk distribution, model comparison |
| 🔮 Patient Prediction | Input patient data, generate risk prediction |
| 💡 Recommendations | View structured follow-up suggestions |
| 📈 Analytics | Model performance charts, feature importance |
| ℹ️ About | System description, dataset attribution, tech stack |

---

## Data Preprocessing

- Replace `?` missing values with `NaN`
- Drop high-missingness columns (weight, payer_code, medical_specialty)
- Remove patient identifiers (encounter_id, patient_nbr)
- Exclude sensitive demographic columns (race, gender) per fairness policy
- Map ICD-9 diagnosis codes to 15 broad categories
- Ordinal encode categorical features
- Standardize numeric features
- **Patient-level train/test split** to prevent leakage across encounters from the same patient
- Class weight adjustment for imbalanced target (~89% not readmitted, ~11% readmitted <30d)

---

## Technologies

- **Python 3.8+**
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — ML models, preprocessing
- **imbalanced-learn** — Class imbalance handling
- **Streamlit** — Web dashboard
- **Plotly** — Interactive charts
- **Joblib** — Model serialisation
- **Pytest** — Automated testing
- **ReportLab** — PDF report generation

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

**Dataset**: The UCI Diabetes dataset is licensed under CC BY 4.0.  
Attribution: Clore, M., et al. (2014). Diabetes 130-US Hospitals for Years 1999-2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

---

## Acknowledgements

- UCI Machine Learning Repository for providing the dataset
- The original dataset contributors: Beata Strack, Jonathan P. DeShazo, Chris Gennings, et al.
  "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records."
  BioMed Research International, 2014.
