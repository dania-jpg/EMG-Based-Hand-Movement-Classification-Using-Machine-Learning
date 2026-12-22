import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

# Resolve paths relative to repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
processed_dir = os.path.join(REPO_ROOT, "data", "processed")
results_dir = os.path.join(REPO_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

features_sensor = np.load(os.path.join(processed_dir, "features.npy"))
labels_sensor = np.load(os.path.join(processed_dir, "labels.npy"))

# Split sensor data into train/test (stratified 80/20)
X_train, X_test, y_train, y_test = train_test_split(
    features_sensor,
    labels_sensor,
    test_size=0.2,
    stratify=labels_sensor,
    random_state=42,
)

# Normalize features (zero mean, unit variance)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Optimized KNN with hyperparameter tuning
param_grid = {
    "n_neighbors": [3, 5, 7, 9],                    # Number of neighbors to consider
    "weights": ["uniform", "distance"],             # Weighting strategy
    "metric": ["euclidean", "manhattan", "minkowski"],  # Distance metric
}

knn = KNeighborsClassifier()

# Grid search with 5-fold stratified cross-validation
print("Starting hyperparameter tuning...")
start_tuning_time = time.time()

grid_search = GridSearchCV(
    knn,
    param_grid,
    cv=StratifiedKFold(5),
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train_scaled, y_train)

end_tuning_time = time.time()
tuning_time = end_tuning_time - start_tuning_time
print(f"Hyperparameter tuning completed in {tuning_time:.2f} seconds.")

best_knn = grid_search.best_estimator_

# Cross-validation results
cv_scores = cross_val_score(
    best_knn,
    X_train_scaled,
    y_train,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
)
print(f"Optimized Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean() * 100:.2f}%")
print(f"Best parameters: {grid_search.best_params_}")

# Final evaluation
print("Training the best model...")
start_train_time = time.time()
best_knn.fit(X_train_scaled, y_train)
end_train_time = time.time()
train_time = end_train_time - start_train_time
print(f"Training completed in {train_time:.2f} seconds.")

print("Testing the best model...")
start_test_time = time.time()
y_pred = best_knn.predict(X_test_scaled)
end_test_time = time.time()
test_time = end_test_time - start_test_time
print(f"Testing completed in {test_time:.2f} seconds.")

test_accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix visualization
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=np.unique(y_test),
    yticklabels=np.unique(y_test),
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (KNN)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "knn_confusion_matrix.png"), dpi=150)
plt.show()

# Feature importance using permutation importance
print("Calculating feature importance using permutation importance...")
start_importance_time = time.time()

result = permutation_importance(
    best_knn,
    X_test_scaled,
    y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)

feature_importances = result.importances_mean

feature_names = [
    "WL",       # Waveform Length
    "VAV",      # Variance
    "STD",      # Standard Deviation
    "RMS",      # Root Mean Square
    "MAX",      # Maximum Value
    "MAV",      # Mean Absolute Value
    "LOG_VAR",  # Log-Variance
]

plt.figure(figsize=(10, 6))
plt.bar(feature_names, feature_importances)
plt.title("Feature Importances (Permutation Importance - KNN)")
plt.xlabel("Feature Name")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "knn_feature_importance.png"), dpi=150)
plt.show()

end_importance_time = time.time()
importance_time = end_importance_time - start_importance_time
print(f"Feature importance calculation completed in {importance_time:.2f} seconds.")

total_time = tuning_time + train_time + test_time + importance_time
print(f"\nTotal time taken: {total_time:.2f} seconds.")
