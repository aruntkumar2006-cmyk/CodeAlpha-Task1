# ==========================================
# Car Price Prediction using Machine Learning
# ==========================================

# Step 1: Import Required Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("car data.csv")

# Step 3: Display First 5 Rows
print("First 5 Rows of Dataset:")
print(df.head())

# Step 4: Check Dataset Information
print("\nDataset Information:")
print(df.info())

# Step 5: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Convert Categorical Columns into Numeric
encoder = LabelEncoder()

categorical_columns = ['Car_Name', 'Fuel_Type', 'Selling_type', 'Transmission']

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

# Step 7: Define Features and Target
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Step 8: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 9: Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 10: Predict on Test Data
y_pred = model.predict(X_test)

# Step 11: Evaluate Model
print("\nModel Performance")
print("-------------------------")
print("R2 Score :", r2_score(y_test, y_pred))
print("Mean Absolute Error :", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error :", mean_squared_error(y_test, y_pred))

# Step 12: Compare Actual vs Predicted Prices
result = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices")
print(result.head(10))

# Step 13: Plot Actual vs Predicted Prices
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Price")
plt.grid(True)
plt.show()
