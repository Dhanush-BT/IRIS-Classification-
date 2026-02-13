import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ===================== 1. Load & Inspect Dataset =====================

df = pd.read_csv("WEEK-1/IRIS/Iris.csv")

df.head()
df.info()
df["Species"].value_counts()
df.describe()

# Drop unnecessary ID column
df = df.drop("Id", axis=1)

# ===================== 2. Exploratory Data Analysis =====================

# Pairwise relationships between all features
sns.pairplot(df)
plt.show()

# Correlation heatmap between numeric features
drop_species = df.drop("Species", axis=1)
plt.figure(figsize=(10,6))
sns.heatmap(drop_species.corr(), annot=True)
plt.show()

# Feature separation visualizations
sns.scatterplot(x=df["SepalLengthCm"], y=df["SepalWidthCm"], hue=df["Species"])
plt.show()

sns.scatterplot(x=df["PetalLengthCm"], y=df["PetalWidthCm"], hue=df["Species"])
plt.show()

# ===================== 3. Label Encoding =====================

from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
df["Species"] = label_encoder.fit_transform(df["Species"])

# ===================== 4. Distribution Check =====================

plt.figure(figsize=(10,6))

plt.subplot(1,2,1)
sns.boxplot(x=df["Species"], y=df["SepalLengthCm"])
plt.title("Sepal Length")

plt.subplot(1,2,2)
sns.boxplot(x=df["Species"], y=df["PetalLengthCm"])
plt.title("Petal Length")

plt.show()

# ===================== 5. Train-Test Split & Scaling =====================

X = df.drop("Species", axis=1)
y = df["Species"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=15
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===================== 6. Gaussian Naive Bayes =====================

from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(X_train_scaled, y_train)
y_pred_gnb = gnb.predict(X_test_scaled)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_gnb))
print(confusion_matrix(y_test, y_pred_gnb))
print(classification_report(y_test, y_pred_gnb))

# ===================== 7. Logistic Regression =====================

from sklearn.linear_model import LogisticRegression
logistic = LogisticRegression()
logistic.fit(X_train_scaled, y_train)
y_pred_log = logistic.predict(X_test_scaled)

print("Logistic Accuracy:", accuracy_score(y_test, y_pred_log))
print(confusion_matrix(y_test, y_pred_log))
print(classification_report(y_test, y_pred_log))

# ===================== 8. Hyperparameter Tuning (Logistic) =====================

import warnings
warnings.filterwarnings("ignore")

params = {
    "penalty": ["l1", "l2", "elasticnet"],
    "C": [100, 10, 1, 0.1, 0.01],
    "solver": ["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"]
}

from sklearn.model_selection import GridSearchCV, StratifiedKFold
cv = StratifiedKFold()
grid = GridSearchCV(logistic, params, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_train_scaled, y_train)

y_pred_grid = grid.predict(X_test_scaled)
print("Tuned Logistic Accuracy:", accuracy_score(y_test, y_pred_grid))
print("Best Params:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

# ===================== 9. Support Vector Machine =====================

from sklearn.svm import SVC
svc = SVC()

param_grid = {
    "kernel": ["rbf", "linear", "poly", "sigmoid"],
    "C": [0.1, 1, 10, 100, 1000],
    "gamma": ["auto", "scale"]
}

grid_svc = GridSearchCV(svc, param_grid, cv=5)
grid_svc.fit(X_train_scaled, y_train)

y_pred_grid_svc = grid_svc.predict(X_test_scaled)

print("SVM Accuracy:", accuracy_score(y_test, y_pred_grid_svc))
print("Best SVM Params:", grid_svc.best_params_)
print("Best SVM CV Score:", grid_svc.best_score_)
