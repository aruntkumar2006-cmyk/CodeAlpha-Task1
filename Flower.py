# Import Required Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Load Iris Dataset
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add Target Column
df["Species"] = iris.target

# Convert Target Numbers into Flower Names
df["Species"] = df["Species"].replace({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})
# Display Dataset
print("========== FIRST 5 RECORDS ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== SPECIES COUNT ==========")
print(df["Species"].value_counts())

# Data Visualization
plt.figure(figsize=(6,4))
df["Species"].value_counts().plot(kind="bar")

plt.title("Number of Flowers in Each Species")
plt.xlabel("Species")
plt.ylabel("Count")

plt.show()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)
# Prediction
y_pred = model.predict(X_test)
# Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, y_pred))
# Predict New Flower

print("\n========== NEW FLOWER PREDICTION ==========")

sample_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample_flower)
print("\nNew Flower Prediction:")
print("Flower Measurements:", sample_flower)
print("Predicted Species:", iris.target_names[prediction][0])
