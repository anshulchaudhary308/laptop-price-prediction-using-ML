
# Predictive Analysis Project: Laptop Price Prediction



# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor



# Step 1: Load Dataset

df = pd.read_csv(r"C:\Users\Anshul_Chaudhary\Downloads\laptopData.csv")
df.dropna(how="all", inplace=True)

print("Dataset Loaded Successfully\n")
print(df.head())



# Step 2: Data Preprocessing


# Fill missing numeric values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert RAM to numeric
df["Ram"] = df["Ram"].str.replace("GB", "").astype(int)


# Create Memory_Name 

def extract_memory_type(x):
    x = str(x)
    if "SSD" in x:
        return "SSD"
    elif "HDD" in x:
        return "HDD"
    elif "Flash" in x:
        return "Flash"
    else:
        return "Other"

df["Memory_Name"] = df["Memory"].apply(extract_memory_type)



# Step 3: Exploratory Data Analysis


print("\n===== EDA =====\n")
print("Shape:", df.shape)
print("\nInfo:\n")
print(df.info())
print("\nSummary:\n")
print(df.describe())

# Price Distribution
plt.figure()
plt.hist(df["Price"], bins=30)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

# Price by RAM
plt.figure()
df.groupby("Ram")["Price"].mean().plot(kind="bar")
plt.title("Average Price by RAM")
plt.show()

# FIXED BOXPLOT 
plt.figure(figsize=(8, 5))
df.boxplot(column="Price", by="Memory_Name")
plt.title("Price by Memory Type")
plt.suptitle("")
plt.show()

# Scatter Plot
plt.figure()
plt.scatter(df["Ram"], df["Price"])
plt.title("Price vs RAM")
plt.xlabel("RAM")
plt.ylabel("Price")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
corr = df.select_dtypes(include=np.number).corr()
plt.imshow(corr)
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation Heatmap")
plt.show()


# ===============================
# Step 4: Create Price Category
# ===============================
df["Price_Category"] = pd.cut(
    df["Price"], bins=3, labels=["Low", "Medium", "High"]
)

# Plot Category Distribution
plt.figure()
df["Price_Category"].value_counts().plot(kind="bar")
plt.title("Price Category Distribution")
plt.show()



# Step 5: Encoding (AFTER EDA)

encoder = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = encoder.fit_transform(df[col])



# PART A: CLASSIFICATION


X_cls = df.drop(["Price", "Price_Category"], axis=1)
y_cls = df["Price_Category"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

scaler = StandardScaler()
Xc_train_scaled = scaler.fit_transform(Xc_train)
Xc_test_scaled = scaler.transform(Xc_test)

# Models
lr = LogisticRegression(max_iter=2000)
knn = KNeighborsClassifier()
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(random_state=42)

# Train
lr.fit(Xc_train_scaled, yc_train)
knn.fit(Xc_train_scaled, yc_train)
dt.fit(Xc_train, yc_train)
rf.fit(Xc_train, yc_train)

# Predict
lr_pred = lr.predict(Xc_test_scaled)
knn_pred = knn.predict(Xc_test_scaled)
dt_pred = dt.predict(Xc_test)
rf_pred = rf.predict(Xc_test)

# Evaluation
print("\nClassification Accuracy:")
print("Logistic Regression:", accuracy_score(yc_test, lr_pred))
print("KNN:", accuracy_score(yc_test, knn_pred))
print("Decision Tree:", accuracy_score(yc_test, dt_pred))
print("Random Forest:", accuracy_score(yc_test, rf_pred))

print("\nClassification Report (Random Forest):")
print(classification_report(yc_test, rf_pred))

# Confusion Matrix
cm = confusion_matrix(yc_test, rf_pred)
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()



# PART B: REGRESSION


X_reg = df.drop(["Price", "Price_Category"], axis=1)
y_reg = df["Price"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Models
lin = LinearRegression()
dt_reg = DecisionTreeRegressor(random_state=42)
rf_reg = RandomForestRegressor(random_state=42)

# Train
lin.fit(Xr_train, yr_train)
dt_reg.fit(Xr_train, yr_train)
rf_reg.fit(Xr_train, yr_train)

# Predict
lin_pred = lin.predict(Xr_test)
dt_pred = dt_reg.predict(Xr_test)
rf_pred = rf_reg.predict(Xr_test)

# Plot
plt.figure()
plt.scatter(yr_test, rf_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Random Forest Prediction")
plt.show()

# Metrics
print("\nRegression Results:")
print("Linear R2:", r2_score(yr_test, lin_pred))
print("Decision Tree R2:", r2_score(yr_test, dt_pred))
print("Random Forest R2:", r2_score(yr_test, rf_pred))

print("\nRandom Forest Errors:")
print("MAE:", mean_absolute_error(yr_test, rf_pred))
print("MSE:", mean_squared_error(yr_test, rf_pred))


