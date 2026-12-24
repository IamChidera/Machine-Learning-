# -*- coding: utf-8 -*-
"""
Created on Sat Oct 25 10:25:35 2025

@author: Chidera
"""

# ✅ Best-practice example for the Iris dataset

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='species')

# Optional: standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data into training (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train the model
model = LogisticRegression(max_iter=200)  # max_iter ensures convergence
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("✅ IRIS CLASSIFICATION RESULTS")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict a custom sample
custom_sample = [[5.1, 3.5, 1.4, 0.2]]  # Example: first iris sample
custom_pred = model.predict(custom_sample)
print(f"\nPredicted species for {custom_sample[0]}: {iris.target_names[custom_pred[0]]}")

