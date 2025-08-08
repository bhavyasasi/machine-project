# Customer Churn Prediction - Jupyter Notebook Version

# 🛠 Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 📂 Step 2: Load the Dataset
df = pd.read_csv("customer_churn.csv")  # Make sure this file is in the same directory

# 📊 Step 3: Exploratory Data Analysis
print("--- Dataset Shape ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Optional: Visualize class distribution
sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()

# 📌 Step 4: Data Preprocessing
# Encode categorical features
df_encoded = df.copy()

# Label Encode binary categories
to_encode = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
le = LabelEncoder()
for col in to_encode:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# One-hot encode other categorical variables
df_encoded = pd.get_dummies(df_encoded, drop_first=True)

# Handle missing or invalid values if any
# (you can fillna, drop rows, or impute depending on dataset quality)

# Feature scaling
scaler = StandardScaler()
# 📌 Drop NaNs from X and sync y
X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

# Drop rows where any X value is NaN
X = X.dropna()
y = y.loc[X.index]

# 🔍 Check what's left
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Any NaNs in X?", X.isnull().sum().sum())

# ✅ Scale X
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ✅ Now split the data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 🤖 Step 6: Model Training
model = LogisticRegression()
model.fit(X_train, y_train)

# 🔍 Step 7: Model Evaluation
y_pred = model.predict(X_test)

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Accuracy Score ---")
print(accuracy_score(y_test, y_pred))

# 📈 Step 8: Visualize Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
