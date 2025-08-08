# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
# Replace with your actual path if needed
df = pd.read_csv('housing.csv')  # You can rename your dataset as 'housing.csv'

# Display the first few rows
print("Initial Data Preview:\n", df.head())

# ----------------------------
# Exploratory Data Analysis (EDA)
# ----------------------------
print("\nSummary Statistics:\n", df.describe())

# Visualize correlation
plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

# Distribution of median house value
sns.histplot(df['median_house_value'], bins=50, kde=True)
plt.title("Distribution of Median House Value")
plt.xlabel("House Value")
plt.ylabel("Frequency")
plt.show()

# ----------------------------
# Data Preprocessing
# ----------------------------
# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Handle missing values (example: fill with median)
df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

# Encode categorical variable
df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

# ----------------------------
# Simple Linear Regression
# ----------------------------
# Predict house value based on income only
X_simple = df[['median_income']]
y = df['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)

y_pred_simple = simple_model.predict(X_test)

print("\n--- Simple Linear Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred_simple))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_simple)))
print("R^2 Score:", r2_score(y_test, y_pred_simple))

# Plot regression line
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred_simple, color='red', label='Predicted')
plt.title("Simple Linear Regression")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.legend()
plt.show()

# ----------------------------
# Multiple Linear Regression
# ----------------------------
# Predict house value using multiple features
features = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
            'total_bedrooms', 'population', 'households', 'median_income'] + \
           [col for col in df.columns if 'ocean_proximity' in col]

X = df[features]
y = df['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

multi_model = LinearRegression()
multi_model.fit(X_train, y_train)

y_pred_multi = multi_model.predict(X_test)

print("\n--- Multiple Linear Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred_multi))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_multi)))
print("R^2 Score:", r2_score(y_test, y_pred_multi))
