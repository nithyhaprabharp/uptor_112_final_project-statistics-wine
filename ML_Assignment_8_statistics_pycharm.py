

# Project : Statistical Analysis & Simple Classification Modeling on the Wine Dataset

print("\n----- ASSIGNMENT 8 -Statistical Analysis & Simple Classification Modeling on the Wine Dataset -------\n")



# import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix


# ------------------------------------------------------------
# 1. Load the Wine Dataset
# ------------------------------------------------------------

df = pd.read_csv("Wine.csv", header=None)

# Add column names manually (Wine dataset has 14 columns)
df.columns = [
    "Class", "Alcohol", "Malic_Acid", "Ash", "Alcalinity_of_Ash", "Magnesium",
    "Total_Phenols", "Flavanoids", "Nonflavanoid_Phenols", "Proanthocyanins",
    "Color_Intensity", "Hue", "OD280/OD315", "Proline"
]

print(" Dataset Loaded Successfully")
print(df.head())
print("\n------------------------------------------------------------\n")

# ------------------------------------------------------------
# 2. Choose a numeric column for statistics
# Example: Alcohol content
# ------------------------------------------------------------

col = "Alcohol"
print(f" Selected Column for Statistics: {col}\n")

# ------------------------------------------------------------
# 3. Compute 10+ Statistical Measures
# ------------------------------------------------------------

# 1. Mean
mean_val = df[col].mean()

# 2. Median
median_val = df[col].median()

# 3. Mode
mode_val = df[col].mode()[0]

# 4. Standard Deviation
std_val = df[col].std()

# 5. Variance
var_val = df[col].var()

# 6. Range
range_val = df[col].max() - df[col].min()

# 7. Skewness
skew_val = df[col].skew()

# 8. Kurtosis
kurt_val = df[col].kurt()

# 9. Quantiles
q25 = df[col].quantile(0.25)
q50 = df[col].quantile(0.50)
q75 = df[col].quantile(0.75)

# 10. Interquartile Range (IQR)
iqr_val = q75 - q25

# 11. Correlation with another feature
corr_val = df[col].corr(df["Proline"])

# 12. Covariance with another feature
cov_val = df[col].cov(df["Proline"])

# ------------------------------------------------------------
# 4. Print All Statistics
# ------------------------------------------------------------

print("---- STATISTICAL ANALYSIS RESULTS----\n\n")
print(f"Mean: {mean_val}")
print(f"Median: {median_val}")
print(f"Mode: {mode_val}")
print(f"Standard Deviation: {std_val}")
print(f"Variance: {var_val}")
print(f"Range: {range_val}")
print(f"Skewness: {skew_val}")
print(f"Kurtosis: {kurt_val}")
print(f"25th Percentile (Q1): {q25}")
print(f"50th Percentile (Q2): {q50}")
print(f"75th Percentile (Q3): {q75}")
print(f"IQR (Q3 - Q1): {iqr_val}")
print(f"Correlation with Proline: {corr_val}")
print(f"Covariance with Proline: {cov_val}")

print("\n Completed: 10+ Statistical Measures Computed Successfully!")


# ------------------------------------------------------------
#  VISUALIZING ALL STATISTICS IN A BAR CHART
# ------------------------------------------------------------

# Create a dictionary of all computed statistics
stats_dict = {
    "Mean": mean_val,
    "Median": median_val,
    "Mode": mode_val,
    "Std Dev": std_val,
    "Variance": var_val,
    "Range": range_val,
    "Skewness": skew_val,
    "Kurtosis": kurt_val,
    "Q1 (25%)": q25,
    "Q2 (50%)": q50,
    "Q3 (75%)": q75,
    "IQR": iqr_val,
    "Corr w/ Proline": corr_val,
    "Cov w/ Proline": cov_val
}

# Convert to DataFrame for easy plotting
stats_df = pd.DataFrame(list(stats_dict.items()), columns=["Statistic", "Value"])

plt.figure(figsize=(14, 6))
sns.barplot(data=stats_df, x="Statistic", y="Value",hue="Statistic", palette="viridis")
plt.xticks(rotation=45, ha="right")
plt.title(f"Statistical Summary for Column: {col}")
plt.ylabel("Value")
plt.tight_layout()
plt.show()



# Multiple Plots -distribution of Alcohol across all wine samples

plt.figure(figsize=(14,5))

# Histogram
plt.subplot(1,3,1)
sns.histplot(df[col], kde=True, color='purple')
plt.title(f"Histogram of {col}")

# Boxplot
plt.subplot(1,3,2)
sns.boxplot(y=df[col], color='orange')
plt.title(f"Boxplot of {col}")

# KDE Plot
plt.subplot(1,3,3)
sns.kdeplot(df[col], fill=True, color='green')
plt.title(f"KDE Plot of {col}")

plt.tight_layout()
plt.show()








# ✅ 2. Split Features and Target
# ------------------------------------------------------------
X = df.drop("Class", axis=1)   # Features
y = df["Class"]                # Target (wine type: 1, 2, 3)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# ------------------------------------------------------------
# ✅ 3. Scale Features
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------
# ✅ 4. Train Logistic Regression Model
# ------------------------------------------------------------
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# ------------------------------------------------------------
# ✅ 5. Predictions
# ------------------------------------------------------------
y_pred = model.predict(X_test_scaled)

print("\n📊 Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------------------------------------------------
# ✅ 6. Confusion Matrix Visualization
# ------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.title("Confusion Matrix - Wine Classification")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
