import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    auc
)

url = "https://raw.githubusercontent.com/Salma-AZIZ/IP302/main/data/titanic.csv"
df = pd.read_csv(url)

print(df.head())
df.info()
print(df.describe())

selected_features = ['Age', 'Sex', 'Pclass', 'Fare', 'SibSp', 'Parch', 'Embarked']
df_features = df[selected_features].copy()
df_features['Family_Size'] = df_features['SibSp'] + df_features['Parch'] + 1
df_features.drop(columns=['SibSp', 'Parch'], inplace=True)

X = df_features
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = ['Age', 'Fare', 'Pclass', 'Family_Size']
cat_cols = ['Sex', 'Embarked']

num_imputer = SimpleImputer(strategy='median')
X_train_num = pd.DataFrame(
    num_imputer.fit_transform(X_train[num_cols]),
    columns=num_cols,
    index=X_train.index
)
X_test_num = pd.DataFrame(
    num_imputer.transform(X_test[num_cols]),
    columns=num_cols,
    index=X_test.index
)

cat_imputer = SimpleImputer(strategy='most_frequent')
X_train_cat_imp = pd.DataFrame(
    cat_imputer.fit_transform(X_train[cat_cols]),
    columns=cat_cols,
    index=X_train.index
)
X_test_cat_imp = pd.DataFrame(
    cat_imputer.transform(X_test[cat_cols]),
    columns=cat_cols,
    index=X_test.index
)

encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_train_cat_enc = pd.DataFrame(
    encoder.fit_transform(X_train_cat_imp),
    columns=encoder.get_feature_names_out(cat_cols),
    index=X_train.index
)
X_test_cat_enc = pd.DataFrame(
    encoder.transform(X_test_cat_imp),
    columns=encoder.get_feature_names_out(cat_cols),
    index=X_test.index
)

X_train_final = pd.concat([X_train_num, X_train_cat_enc], axis=1)
X_test_final = pd.concat([X_test_num, X_test_cat_enc], axis=1)

dt_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
ada_model = AdaBoostClassifier(n_estimators=50, random_state=42)
gb_model = GradientBoostingClassifier(random_state=42)
xgb_model = XGBClassifier(random_state=42, eval_metric='logloss')

models = {
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
    "AdaBoost": ada_model,
    "Gradient Boosting": gb_model,
    "XGBoost": xgb_model
}

def evaluate_models(models_dict, X_tr, y_tr, X_te, y_te):
    results = []
    plt.figure(figsize=(8, 6))
    
    for name, model in models_dict.items():
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        
        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred)
        rec = recall_score(y_te, y_pred)
        f1 = f1_score(y_te, y_pred)
        roc_auc = roc_auc_score(y_te, y_prob)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "AUC": roc_auc
        })
        
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")
        
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ensemble_roc_comparison.png")
    plt.close()
    
    return pd.DataFrame(results)

comparison_df = evaluate_models(models, X_train_final, y_train, X_test_final, y_test)
print("\nModel Comparison Summary:")
print(comparison_df.to_string(index=False))

best_model_name = comparison_df.sort_values(by="AUC", ascending=False).iloc[0]["Model"]
best_model = models[best_model_name]
print(f"\nBest Performing Model based on AUC: {best_model_name}")

importances = best_model.feature_importances_
feature_names = X_train_final.columns
feat_imp_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df)
plt.title(f"Feature Importances ({best_model_name})")
plt.tight_layout()
plt.savefig("best_model_feature_importance.png")
plt.close()
