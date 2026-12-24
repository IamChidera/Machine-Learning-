# -*- coding: utf-8 -*-
"""
Created on Sat Oct 25 10:26:04 2025

@author: Chidera
"""
import numpy as np
from sklearn.datasets import load_iris
from collections import Counter

# Load the Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Labels

# Split dataset into train/test manually (80% train, 20% test)
np.random.seed(42)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
split_idx = int(0.8 * len(indices))

X_train, X_test = X[indices[:split_idx]], X[indices[split_idx:]]
y_train, y_test = y[indices[:split_idx]], y[indices[split_idx:]]

# k-NN from scratch
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def predict_knn(X_train, y_train, sample, k=3):
    # Calculate distances to all training points
    distances = [euclidean_distance(sample, x) for x in X_train]
    # Get indices of k nearest neighbors
    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = y_train[nearest_indices]
    # Return the most common class
    return Counter(nearest_labels).most_common(1)[0][0]

# Test predictions on test set
y_pred = np.array([predict_knn(X_train, y_train, x, k=5) for x in X_test])

# Evaluate accuracy
accuracy = np.mean(y_pred == y_test)
print("🔥 SCRATCH k-NN RESULTS")
print(f"Accuracy: {accuracy:.4f}")

# Predict a custom sample
custom_sample = np.array([5.1, 3.5, 1.4, 0.2])
custom_pred = predict_knn(X_train, y_train, custom_sample, k=5)
print(f"\nPredicted species for {custom_sample}: {iris.target_names[custom_pred]}")
