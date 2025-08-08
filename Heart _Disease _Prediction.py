# Heart Disease Prediction - Jupyter Notebook Version

# 🛠 Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 📂 Step 2: Load the Dataset
df = pd.read_csv("heart_disease.csv")  # Make sure this file is in your project folder

# 📊 Step 3: EDA - Explore the Data
print("--- Shape of Data ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Visualize class distribution
sns.countplot(x='disease', data=df)
plt.title("Heart Disease Class Distribution")
plt.show()

# Visualize correlation heatmap (numeric only)
plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ✅ Step 4: Preprocessing
# Drop rows with missing values (or handle them with imputation if preferred)
df.dropna(inplace=True)

# Drop non-numeric columns like dates if present
df = df.select_dtypes(include=[np.number])

X = df.drop("disease", axis=1)
y = df["disease"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🔀 Step 5: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 🤖 Step 6: Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 🎯 Step 7: Evaluate Model
y_pred = model.predict(X_test)

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Accuracy Score ---")
print(accuracy_score(y_test, y_pred))

# 📈 Step 8: Confusion Matrix Plot
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix - Heart Disease")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
