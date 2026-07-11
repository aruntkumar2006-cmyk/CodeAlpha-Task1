# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("Unemployment in india.csv")

# Display first 5 rows
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove Missing Values
df = df.dropna()

# Remove Duplicate Rows
df = df.drop_duplicates()

# Rename Columns (Optional)
df.columns = df.columns.str.strip()

# Convert Date Column
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Basic Statistics
print("\nStatistical Summary:")
print(df.describe())

# Average Unemployment Rate
print("\nAverage Unemployment Rate:")
print(df['Estimated Unemployment Rate (%)'].mean())

# Highest Unemployment State
highest = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
print("\nHighest Unemployment States:")
print(highest.head())

# Lowest Unemployment State
lowest = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values()
print("\nLowest Unemployment States:")
print(lowest.head())

# -------------------------------
# Visualization 1 - Line Plot
# -------------------------------
plt.figure(figsize=(12,6))
sns.lineplot(x='Date',
             y='Estimated Unemployment Rate (%)',
             data=df)
plt.title("Unemployment Rate Over Time")
plt.xticks(rotation=45)
plt.show()

# -------------------------------
# Visualization 2 - Bar Plot
# -------------------------------
plt.figure(figsize=(12,6))
sns.barplot(x=highest.index[:10],
            y=highest.values[:10])
plt.xticks(rotation=90)
plt.title("Top 10 States with Highest Unemployment")
plt.show()

# -------------------------------
# Visualization 3 - Histogram
# -------------------------------
plt.figure(figsize=(8,5))
plt.hist(df['Estimated Unemployment Rate (%)'], bins=20)
plt.title("Distribution of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# Visualization 4 - Box Plot
# -------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(y=df['Estimated Unemployment Rate (%)'])
plt.title("Box Plot of Unemployment Rate")
plt.show()

# -------------------------------
# Visualization 5 - Heatmap
# -------------------------------
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# COVID-19 Impact Analysis
# -------------------------------
covid = df[df['Date'] >= '2020-03-01']

print("\nAverage Unemployment During COVID-19:")
print(covid['Estimated Unemployment Rate (%)'].mean())

plt.figure(figsize=(12,6))
sns.lineplot(data=covid,
             x='Date',
             y='Estimated Unemployment Rate (%)')
plt.title("COVID-19 Impact on Unemployment")
plt.xticks(rotation=45)
plt.show()

print("\nAnalysis Completed Successfully!")
