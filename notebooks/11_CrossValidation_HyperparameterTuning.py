import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report

url = "https://raw.githubusercontent.com/Salma-AZIZ/IP302/main/data/titanic.csv"
df = pd.read_csv(url)

print(df.head())
df.info()
print(df.describe())

features = ['Age', 'Sex', 'Pclass', 'Fare', 'SibSp', 'Parch', 'Embarked']
df_sub = df[features].copy()
df_sub['Family_Size'] = df_sub['SibSp'] + df_sub['Parch'] + 1
df_sub.drop(columns=['SibSp', 'Parch'], inplace=True)
df_encoded = pd.get_dummies(df_sub, columns=['Sex', 'Embarked'], drop_first=True)

X = df_encoded
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

imputer = SimpleImputer(strategy='median')
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_model = LogisticRegression(max_iter=1000, random_state=42)
cv_scores = cross_val_score(lr_model, X_train_imp, y_train, cv=skf, scoring='accuracy')
print("Logistic Regression CV Accuracies:", cv_scores)
print("Logistic Regression Mean CV Accuracy:", cv_scores.mean())

depths = [3, 5, 10, 15]
scoring_metrics = ['accuracy', 'precision', 'recall', 'f1']
results_list = []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    scores = cross_validate(dt, X_train_imp, y_train, cv=skf, scoring=scoring_metrics, return_train_score=True)
    row = {'max_depth': d}
    for m in scoring_metrics:
        row[f'train_{m}'] = scores[f'train_{m}'].mean()
        row[f'val_{m}'] = scores[f'test_{m}'].mean()
    results_list.append(row)

cv_df = pd.DataFrame(results_list)
print("\nDecision Tree Depth Results:\n", cv_df.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for idx, m in enumerate(scoring_metrics):
    axes[idx].plot(cv_df['max_depth'], cv_df[f'train_{m}'], marker='o', label='Train')
    axes[idx].plot(cv_df['max_depth'], cv_df[f'val_{m}'], marker='s', label='Validation')
    axes[idx].set_title(f'{m.capitalize()} Learning Curve')
    axes[idx].set_xlabel('max_depth')
    axes[idx].set_ylabel(m)
    axes[idx].legend()

plt.tight_layout()
plt.savefig("dt_learning_curves.png")
plt.close()

rf = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_features': [None, 'sqrt', 'log2'],
    'max_depth': [10, 20, 30, None]
}

grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=skf, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_imp, y_train)

print("\nBest RF Params:", grid_search.best_params_)
print("Best RF CV Score:", grid_search.best_score_)

best_rf = grid_search.best_estimator_
y_pred_rf = best_rf.predict(X_test_imp)
print("\nTuned Random Forest Test Report:\n", classification_report(y_test, y_pred_rf))

ensemble_models = {
    'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
}

print("\nEnsemble Cross-Validation Results:")
for name, model in ensemble_models.items():
    cv_res = cross_validate(model, X_train_imp, y_train, cv=skf, scoring=['accuracy', 'precision', 'recall', 'f1'])
    print(f"{name} -> Acc: {cv_res['test_accuracy'].mean():.4f}, Prec: {cv_res['test_precision'].mean():.4f}, Rec: {cv_res['test_recall'].mean():.4f}, F1: {cv_res['test_f1'].mean():.4f}")
