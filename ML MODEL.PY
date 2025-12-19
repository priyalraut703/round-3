# =====================================
# DUPLICATE LISTING ML PROJECT
# Classification + Regression + EDA
# =====================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    r2_score,
    mean_squared_error
)

import warnings
warnings.filterwarnings("ignore")

# =====================================
# 1. LOAD DATASET
# =====================================
df = pd.read_csv("preprocessed data 3.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# =====================================
# 2. TARGET COLUMN
# =====================================
target_col = "is_duplicate_listing"

print("\nTarget Distribution:")
print(df[target_col].value_counts(normalize=True))

# =====================================
# 3. VISUALIZATIONS (EDA)
# =====================================

# Target distribution
plt.figure(figsize=(6,4))
sns.countplot(x=target_col, data=df)
plt.title("Duplicate vs Non-Duplicate Listings")
plt.show()

# Discount distribution
plt.figure(figsize=(6,4))
sns.histplot(df["discount"], bins=30, kde=True)
plt.title("Discount Distribution")
plt.show()

# Selling price vs MRP
plt.figure(figsize=(6,4))
sns.scatterplot(
    x="selling_price",
    y="mrp",
    hue=target_col,
    data=df,
    alpha=0.6
)
plt.title("Selling Price vs MRP")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()

# =====================================
# 4. FEATURES & TARGET
# =====================================
X = df.drop(columns=[target_col])
y = df[target_col]

# =====================================
# 5. TRAIN–TEST SPLIT
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

# =====================================
# 6. CLASSIFICATION MODEL
# =====================================
clf = RandomForestClassifier(
    n_estimators=250,
    max_depth=10,
    min_samples_leaf=8,
    min_samples_split=10,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

clf.fit(X_train, y_train)

# Predictions
y_train_pred = clf.predict(X_train)
y_test_pred = clf.predict(X_test)

print("\n===== CLASSIFICATION RESULTS =====")
print("Train Accuracy:", round(accuracy_score(y_train, y_train_pred), 4))
print("Test Accuracy :", round(accuracy_score(y_test, y_test_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =====================================
# 7. REGRESSION MODEL
# Predict duplicate probability score
# =====================================

# Create a regression target (soft score)
df["duplicate_score"] = (
    0.25 * df["brand_match"] +
    0.20 * df["title_similarity"] +
    0.15 * df["image_hash_match"] +
    0.10 * df["category_match"] +
    0.10 * df["seller_overlap"] +
    0.20 * df["price_similarity"]
)

X_reg = df.drop(columns=["is_duplicate_listing", "duplicate_score"])
y_reg = df["duplicate_score"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.25,
    random_state=42
)

reg = RandomForestRegressor(
    n_estimators=250,
    max_depth=10,
    min_samples_leaf=8,
    random_state=42,
    n_jobs=-1
)

reg.fit(Xr_train, yr_train)

yr_pred = reg.predict(Xr_test)

print("\n===== REGRESSION RESULTS =====")
print("R² Score:", round(r2_score(yr_test, yr_pred), 4))
print("RMSE:", round(np.sqrt(mean_squared_error(yr_test, yr_pred)), 4))

# Regression visualization
plt.figure(figsize=(6,4))
plt.scatter(yr_test, yr_pred, alpha=0.5)
plt.xlabel("Actual Duplicate Score")
plt.ylabel("Predicted Duplicate Score")
plt.title("Regression: Actual vs Predicted")
plt.show()

# =====================================
# 8. FEATURE IMPORTANCE (CLASSIFIER)
# =====================================
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": clf.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feature_importance)
plt.title("Feature Importance (Classification)")
plt.show()
