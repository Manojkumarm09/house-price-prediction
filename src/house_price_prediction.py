"""
Dataset Inspection Summary:
- Target variable: price
- Important features: location, size, total_sqft, bath
- Columns like society and availability have many missing values
  and will be removed during preprocessing.
"""

import os
from matplotlib.lines import lineStyles
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np





# Get absolute path of project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Correct dataset path
DATA_PATH = os.path.join(BASE_DIR, 'data', 'bengaluru_house_prices.csv')

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("\nColumn names:")
print(df.columns)

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())
# Drop unnecessary columns
df = df.drop(['area_type', 'availability', 'society'], axis=1)

print("\nColumns after dropping unnecessary ones:")
print(df.columns)
# Fill missing values
df['bath'] = df['bath'].fillna(df['bath'].median())
df['balcony'] = df['balcony'].fillna(df['balcony'].median())
df['location'] = df['location'].fillna(df['location'].mode()[0])

# Drop rows where critical values are missing
df = df.dropna(subset=['size', 'total_sqft'])

print("\nMissing values after cleaning:")
print(df.isnull().sum())
# Convert size column to number of bedrooms
def convert_size_to_bhk(size):
    try:
        return int(size.split()[0])
    except:
        return None

df['bhk'] = df['size'].apply(convert_size_to_bhk)

# Drop original size column
df = df.drop('size', axis=1)


# Convert total_sqft to numeric
def convert_sqft_to_num(x):
    try:
        if '-' in x:
            a, b = x.split('-')
            return (float(a) + float(b)) / 2
        return float(x)
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)

# Drop rows where conversion failed
df = df.dropna(subset=['total_sqft'])
print("total_sqft dtype:", df['total_sqft'].dtype)
print("Any non-numeric sqft left?",
      df['total_sqft'].apply(lambda x: isinstance(x, str)).sum())


print("\nUnique BHK values:")
print(df['bhk'].unique())
print("\nFinal dataset shape:", df.shape)
print("\nFinal dataset preview:")

sns.set(style="whitegrid")
plt.figure(figsize=(8, 5))
sns.histplot(df['price'], bins=50, kde=True)
plt.xlabel("House Price (in Lakhs)")
plt.ylabel("Count")
plt.title("Distribution of House Prices")
plt.show()


plt.figure(figsize=(8, 5))
plt.scatter(df['total_sqft'], df['price'], alpha=0.5)
plt.xlabel("Total Square Feet")
plt.ylabel("House Price (in Lakhs)")
plt.title("Area vs House Price")
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x='bhk', y='price', data=df)
plt.xlabel("Number of Bedrooms (BHK)")
plt.ylabel("Average Price (Lakhs)")
plt.title("Average Price by BHK")
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(x='bath', y='price', data=df)
plt.xlabel("Number of Bathrooms")
plt.ylabel("Average Price (Lakhs)")
plt.title("Average Price by Number of Bathrooms")
plt.show()

top_locations = df['location'].value_counts().head(10).index

plt.figure(figsize=(10, 5))
sns.barplot(
    x='location',
    y='price',
    data=df[df['location'].isin(top_locations)]
)
plt.xticks(rotation=45)
plt.xlabel("Location")
plt.ylabel("Average Price (Lakhs)")
plt.title("Average Price in Top 10 Locations")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df[['price', 'total_sqft', 'bhk', 'bath']].corr(),
            annot=True,cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
# Separate features and target
X = df.drop('price', axis=1)
y = df['price']

print("Features shape:", X.shape)
print("Target shape:", y.shape)
# One-hot encode location
X = pd.get_dummies(X, columns=['location'], drop_first=True)

print("Features after encoding:", X.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("Model training completed")
# Predict on test data
y_pred = model.predict(X_test)

print("Sample predictions:", y_pred[:5])


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()


residuals = y_test - y_pred
y_log = np.log1p(y)


plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

print(df.head(10))

"""
Conclusion:
The Linear Regression model successfully predicts house prices based on
area, number of bedrooms, bathrooms, and location. The model demonstrates
reasonable accuracy and highlights the importance of property size and
location in price estimation.
"""

