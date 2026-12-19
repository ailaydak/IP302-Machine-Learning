import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV, ElasticNet, ElasticNetCV, LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedianHouseValue'] = housing.target

print(df.head())
df.info()
print(df.describe())
print(df.isnull().sum())

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.tight_layout()
plt.savefig('california_corr.png')
plt.close()

X = df[housing.feature_names]
y = df['MedianHouseValue']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

lasso = Lasso(random_state=42)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)

lasso_cv = LassoCV(cv=5, random_state=42)
lasso_cv.fit(X_train_scaled, y_train)
y_pred_lasso_cv = lasso_cv.predict(X_test_scaled)
print("LassoCV alpha:", lasso_cv.alpha_)
print("LassoCV coefs:", dict(zip(housing.feature_names, lasso_cv.coef_)))

ridge = Ridge(random_state=42)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)

ridge_cv = RidgeCV(cv=5)
ridge_cv.fit(X_train_scaled, y_train)
y_pred_ridge_cv = ridge_cv.predict(X_test_scaled)
print("RidgeCV alpha:", ridge_cv.alpha_)

elastic = ElasticNet(random_state=42)
elastic.fit(X_train_scaled, y_train)
y_pred_elastic = elastic.predict(X_test_scaled)

elastic_cv = ElasticNetCV(cv=5, random_state=42)
elastic_cv.fit(X_train_scaled, y_train)
y_pred_elastic_cv = elastic_cv.predict(X_test_scaled)
print("ElasticNetCV alpha:", elastic_cv.alpha_, "l1_ratio:", elastic_cv.l1_ratio_)

dt_reg = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=42)
dt_reg.fit(X_train_scaled, y_train)
y_pred_dt = dt_reg.predict(X_test_scaled)

plt.figure(figsize=(18, 8))
plot_tree(dt_reg, feature_names=housing.feature_names, filled=True, max_depth=3, fontsize=8)
plt.tight_layout()
plt.savefig('dt_regressor_tree.png')
plt.close()

rf_reg = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf_reg.fit(X_train_scaled, y_train)
y_pred_rf = rf_reg.predict(X_test_scaled)

gb_reg = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
gb_reg.fit(X_train_scaled, y_train)
y_pred_gb = gb_reg.predict(X_test_scaled)

predictions = {
    'LinearRegression': y_pred_lr,
    'Lasso_Default': y_pred_lasso,
    'LassoCV': y_pred_lasso_cv,
    'Ridge_Default': y_pred_ridge,
    'RidgeCV': y_pred_ridge_cv,
    'ElasticNet_Default': y_pred_elastic,
    'ElasticNetCV': y_pred_elastic_cv,
    'DecisionTreeRegressor': y_pred_dt,
    'RandomForestRegressor': y_pred_rf,
    'GradientBoostingRegressor': y_pred_gb
}

rows = []
for name, preds in predictions.items():
    rows.append({
        'Model': name,
        'MSE': mean_squared_error(y_test, preds),
        'R2': r2_score(y_test, preds)
    })

summary_df = pd.DataFrame(rows).sort_values(by='MSE')
print("\nComparison:\n", summary_df.to_string(index=False))

plt.figure(figsize=(10, 5))
sns.barplot(x='R2', y='Model', data=summary_df)
plt.tight_layout()
plt.savefig('regularisation_r2_comparison.png')
plt.close()
