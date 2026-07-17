# ==========================================================
# PRODIGY INFOTECH
# DATA SCIENCE INTERNSHIP
# TASK-02
# TITANIC DATASET - DATA CLEANING & EXPLORATORY DATA ANALYSIS
# ==========================================================

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------
# CREATE SCREENSHOTS FOLDER
# -----------------------------

if not os.path.exists("../screenshots"):
    os.makedirs("../screenshots")

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("../dataset/train.csv")

print("="*60)
print(" TITANIC DATASET LOADED SUCCESSFULLY ")
print("="*60)

print("\nFirst Five Rows")
print(df.head())

print("\nLast Five Rows")
print(df.tail())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns.tolist())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nStatistical Summary")
print(df.describe())
# ==========================================================
# DATA CLEANING
# ==========================================================

print("\nCleaning Dataset...")

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column because it contains too many missing values
df.drop(columns=["Cabin"], inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning")
print(df.shape)
# ==========================================================
# BASIC EDA
# ==========================================================

print("\nPassenger Survival Count")
print(df["Survived"].value_counts())

print("\nPassenger Gender Count")
print(df["Sex"].value_counts())

print("\nPassenger Class Count")
print(df["Pclass"].value_counts())

print("\nEmbarkation Count")
print(df["Embarked"].value_counts())

print("\nAverage Age")
print(df["Age"].mean())

print("\nAverage Fare")
print(df["Fare"].mean())
# ==========================================================
# AGE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(10,6))

plt.hist(df["Age"], bins=30,
         color="skyblue",
         edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.savefig("../screenshots/age_distribution.png")

plt.show()
# ==========================================================
# SURVIVAL COUNT
# ==========================================================

plt.figure(figsize=(6,5))

sns.countplot(
    x="Survived",
    data=df
)

plt.title("Passenger Survival Count")

plt.savefig("../screenshots/survival_count.png")

plt.show()
# ==========================================================
# GENDER DISTRIBUTION
# ==========================================================

plt.figure(figsize=(6,5))

sns.countplot(
    x="Sex",
    data=df,
    hue="Sex",
    legend=False
)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.savefig("../screenshots/gender_distribution.png")

plt.show()
# ==========================================================
# SURVIVAL BY GENDER
# ==========================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Sex",
    hue="Survived",
    data=df
)

plt.title("Survival Based on Gender")
plt.xlabel("Gender")
plt.ylabel("Passengers")

plt.savefig("../screenshots/survival_gender.png")

plt.show()
# ==========================================================
# PASSENGER CLASS
# ==========================================================

plt.figure(figsize=(6,5))

sns.countplot(
    x="Pclass",
    data=df,
    hue="Pclass",
    legend=False
)

plt.title("Passenger Class Distribution")
plt.xlabel("Class")
plt.ylabel("Passengers")

plt.savefig("../screenshots/passenger_class.png")

plt.show()
# ==========================================================
# SURVIVAL BY PASSENGER CLASS
# ==========================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Pclass",
    hue="Survived",
    data=df
)

plt.title("Passenger Class vs Survival")

plt.savefig("../screenshots/class_survival.png")

plt.show()
# ==========================================================
# FARE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(10,6))

plt.hist(
    df["Fare"],
    bins=40,
    color="orange",
    edgecolor="black"
)

plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")

plt.savefig("../screenshots/fare_distribution.png")

plt.show()
# ==========================================================
# AGE BOXPLOT
# ==========================================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df["Age"]
)

plt.title("Age Boxplot")

plt.savefig("../screenshots/age_boxplot.png")

plt.show()
# ==========================================================
# FARE BOXPLOT
# ==========================================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df["Fare"]
)

plt.title("Fare Boxplot")

plt.savefig("../screenshots/fare_boxplot.png")

plt.show()
# ==========================================================
# CORRELATION HEATMAP
# ==========================================================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.savefig("../screenshots/correlation_heatmap.png")

plt.show()
# ==========================================================
# PAIRPLOT
# ==========================================================

pair = sns.pairplot(
    df[["Age","Fare","Pclass","Survived"]],
    hue="Survived"
)

pair.savefig("../screenshots/pairplot.png")

plt.show()
# ==========================================================
# EMBARKED PASSENGERS
# ==========================================================

plt.figure(figsize=(6,5))

sns.countplot(
    x="Embarked",
    data=df
)

plt.title("Passengers by Embarked Port")

plt.savefig("../screenshots/embarked_distribution.png")

plt.show()
# ==========================================================
# SURVIVAL BY EMBARKED
# ==========================================================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Embarked",
    hue="Survived",
    data=df
)

plt.title("Embarked vs Survival")

plt.savefig("../screenshots/embarked_survival.png")

plt.show()
# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "="*60)
print("EDA COMPLETED SUCCESSFULLY")
print("="*60)

print("\nKey Insights")

print("--------------------------------------")
print("1. Female passengers had a higher survival rate.")
print("2. First-class passengers survived more often.")
print("3. Most passengers were between 20 and 40 years old.")
print("4. Fare distribution is highly skewed.")
print("5. Passenger class strongly influenced survival.")
print("6. Age had some influence on survival.")
print("7. Embarkation point showed moderate impact.")
print("--------------------------------------")

print("\nAll visualizations have been saved in the screenshots folder.")

print("\nProject Completed Successfully.")
print("="*60)