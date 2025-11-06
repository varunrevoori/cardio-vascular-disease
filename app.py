import pandas as pd
import numpy as np

# Cleveland
cle = pd.read_csv("Heart_disease_cleveland_new.csv")
cle = cle.rename(columns={
    'age':'age',
    'sex':'sex',
    'trestbps':'systolic_bp',
    'chol':'cholesterol',
    'fbs':'glucose',
    'num':'target'
})
cle['target'] = cle['target'].apply(lambda x: 1 if x>0 else 0)
cle['diastolic_bp'] = cle['systolic_bp'] * 0.66  # approximate if missing
cle['smoking'] = 0  # Cleveland doesn’t have smoking
cle['bmi'] = np.nan
cle['diabetes'] = (cle['glucose'] == 1).astype(int)

# Framingham
fra = pd.read_csv("framingham.csv")
fra = fra.rename(columns={
    'sysBP':'systolic_bp',
    'diaBP':'diastolic_bp',
    'totChol':'cholesterol',
    'glucose':'glucose',
    'TenYearCHD':'target'
})
fra['smoking'] = (fra['cigsPerDay'] > 0).astype(int)
if 'diabetes' not in fra.columns:
    fra['diabetes'] = 0
if 'bmi' not in fra.columns and 'BMI' in fra.columns:
    fra['bmi'] = fra['BMI']
if 'sex' not in fra.columns:
    if 'male' in fra.columns:
        fra['sex'] = fra['male']
    else:
        fra['sex'] = np.nan

# Cardiovascular
car = pd.read_csv("cardio_train.csv", sep=';')
car = car.rename(columns={
    'age':'age',
    'gender':'sex',
    'ap_hi':'systolic_bp',
    'ap_lo':'diastolic_bp',
    'cholesterol':'cholesterol',
    'gluc':'glucose',
    'smoke':'smoking',
    'cardio':'target'
})
car['sex'] = car['sex'].apply(lambda x: 1 if x==2 else 0)  # normalize

# Standardize age units if needed (Cardio dataset age is in days)
car['age'] = car['age'] / 365
if 'diabetes' not in car.columns and 'glucose' in car.columns:
    # crude proxy: high glucose as diabetes indicator if no explicit column
    car['diabetes'] = (car['glucose'] >= 2).astype(int)
if 'bmi' not in car.columns:
    car['bmi'] = np.nan
common_features = ['age', 'sex', 'systolic_bp', 'diastolic_bp', 'cholesterol',
                   'glucose', 'smoking', 'diabetes', 'bmi', 'target']

combined = pd.concat([cle[common_features], fra[common_features], car[common_features]],
                     axis=0, ignore_index=True)
combined.fillna(combined.median(), inplace=True)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

X = combined.drop('target', axis=1)
y = combined['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply SMOTE to handle imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# --- Modular pipeline run on the combined DataFrame ---
from ml.main import run_df

if __name__ == "__main__":
    # Quick checkpoint run (limited combos); set quick=False for full search
    run_df(combined, quick=True)
