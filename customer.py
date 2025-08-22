# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import warnings
warnings.filterwarnings('ignore')

# 2. Load Dataset
df = pd.read_csv('telco_churn.csv')  # Replace with your actual CSV path
print(df.head())
print(df.info())
print(df['Churn'].value_counts())  # to see label balance :contentReference[oaicite:0]{index=0}

# 3. Handle Missing Values and Convert Types
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True) :contentReference[oaicite:1]{index=1}

# 4. Encode Categorical Variables
categorical_cols = df.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('Churn')
categorical_cols.remove('customerID') if 'customerID' in categorical_cols else None

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Encode target
df['Churn'] = LabelEncoder().fit_transform(df['Churn'])

# 5. Split Features and Target
features = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
X = features
y = df['Churn']

# 6. Train-Test Split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y) :contentReference[oaicite:2]{index=2}

# 7. Feature Scaling (if needed)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 8. Train Multiple Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    print(f'\n=== {name} ===')
    print(classification_report(y_test, y_pred))
    if y_proba is not None:
        print("ROC‑AUC:", roc_auc_score(y_test, y_proba))

# 9. Confusion Matrix Visualization for Best Model (assuming Random Forest)
best_model = models['Random Forest']
y_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix — Random Forest')
plt.show()

# 10. Feature Importance (for tree‑based models)
importances = best_model.feature_importances_
feat_names = features.columns
feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=feat_imp, y=feat_imp.index)
plt.title('Feature Importance — Random Forest')
plt.show()

# 11. (Optional) Hyperparameter Tuning via GridSearch
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
}
gs = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='f1')
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
print("Best F1 score:", gs.best_score_)
