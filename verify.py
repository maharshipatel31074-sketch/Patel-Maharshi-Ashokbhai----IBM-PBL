import os, json, joblib, zipfile, sys

base = r'c:\IBM PBL\Smart_Healthcare_Recommendation'

required_files = [
    'app.py', 'train_model.py', 'requirements.txt', 'README.md', 'LICENSE',
    'project_report.pdf', 'generate_report.py',
    'dataset/diabetic_data.csv', 'dataset/IDS_mapping.csv',
    'models/best_model.joblib',
    'src/preprocessing.py', 'src/prediction.py',
    'src/recommendation.py', 'src/evaluation.py',
    'results/model_metrics.json', 'results/model_comparison.csv',
    'tests/test_app.py',
]

print('=== File Verification ===')
all_ok = True
for f in required_files:
    path = os.path.join(base, f)
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0
    status = 'OK' if exists else 'MISSING'
    if not exists:
        all_ok = False
    print(f'  [{status}] {f} ({size:,} bytes)')

print()
print('=== Model Verification ===')
bundle = joblib.load(os.path.join(base, 'models/best_model.joblib'))
print(f'  Model name: {bundle["model_name"]}')
print(f'  Feature count: {len(bundle["feature_names"])}')
print(f'  Has preprocessor: {bundle["preprocessor"] is not None}')

sys.path.insert(0, base)
from src.prediction import predict_readmission
patient = {
    'time_in_hospital': 5, 'num_lab_procedures': 60, 'num_procedures': 2,
    'num_medications': 15, 'number_outpatient': 0, 'number_emergency': 1,
    'number_inpatient': 2, 'number_diagnoses': 8,
    'age': '[60-70)', 'admission_type_id': '1', 'discharge_disposition_id': '1',
    'admission_source_id': '7', 'max_glu_serum': '>200', 'A1Cresult': '>7',
    'change': 'Ch', 'diabetesMed': 'Yes', 'insulin': 'Up', 'metformin': 'Steady',
    'repaglinide':'No','nateglinide':'No','chlorpropamide':'No','glimepiride':'No',
    'acetohexamide':'No','glipizide':'No','glyburide':'No','tolbutamide':'No',
    'pioglitazone':'No','rosiglitazone':'No','acarbose':'No','miglitol':'No',
    'troglitazone':'No','tolazamide':'No','glyburide-metformin':'No',
    'glipizide-metformin':'No','glimepiride-pioglitazone':'No',
    'metformin-rosiglitazone':'No','metformin-pioglitazone':'No',
    'diag_1_category': 'Endocrine', 'diag_2_category': 'Circulatory',
    'diag_3_category': 'Unknown',
}
result = predict_readmission(patient, bundle=bundle)
print(f'  Test prediction: {result["probability"]:.4f} -> {result["risk_category"]}')

from src.recommendation import generate_recommendations
recs = generate_recommendations(patient, result)
print(f'  Recommendations generated: {recs["total_count"]}')

print()
print('=== Metrics Verification ===')
with open(os.path.join(base, 'results/model_metrics.json')) as f:
    metrics = json.load(f)
for mname, m in metrics.items():
    print(f'  {mname}: ROC-AUC={m["roc_auc"]:.4f}, F1={m["f1"]:.4f}, Recall={m["recall"]:.4f}')

print()
print('=== ZIP Verification ===')
zip_path = r'c:\IBM PBL\Smart_Healthcare_Recommendation_Project.zip'
size_mb = os.path.getsize(zip_path) / 1024 / 1024
print(f'  ZIP size: {size_mb:.2f} MB')
with zipfile.ZipFile(zip_path) as zf:
    print(f'  ZIP files: {len(zf.namelist())}')
    bad = zf.testzip()
    print(f'  ZIP integrity: {"OK" if bad is None else f"ERROR: {bad}"}')

print()
print('ALL CHECKS PASSED' if all_ok else 'SOME FILES MISSING - review above')
