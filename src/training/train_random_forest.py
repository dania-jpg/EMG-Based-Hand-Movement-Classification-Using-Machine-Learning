import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Resolve paths relative to repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
processed_dir = os.path.join(REPO_ROOT, "data", "processed")
results_dir = os.path.join(REPO_ROOT, "results")
models_dir = os.path.join(REPO_ROOT, "models")
os.makedirs(results_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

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

# Calculate balanced class weights
class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weights = dict(zip(np.unique(y_train), class_weights))
print("Class Weights:", class_weights)

# Optimized Random Forest with hyperparameter tuning
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"],
}

rf = RandomForestClassifier(
    class_weight=class_weights,
    random_state=42,
)

# Grid search with 5-fold stratified cross-validation
print("Starting hyperparameter tuning...")
start_tuning_time = time.time()

grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=StratifiedKFold(5),
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train_scaled, y_train)

end_tuning_time = time.time()
tuning_time = end_tuning_time - start_tuning_time
print(f"Hyperparameter tuning completed in {tuning_time:.2f} seconds.")

best_rf = grid_search.best_estimator_

# Cross-validation results
cv_scores = cross_val_score(
    best_rf,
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
best_rf.fit(X_train_scaled, y_train)
end_train_time = time.time()
train_time = end_train_time - start_train_time
print(f"Training completed in {train_time:.2f} seconds.")

print("Testing the best model...")
start_test_time = time.time()
y_pred = best_rf.predict(X_test_scaled)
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
plt.title("Confusion Matrix (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "rf_confusion_matrix.png"), dpi=150)
plt.show()

# Feature importance analysis
feature_names = [
    "WL",       # Waveform Length
    "VAV",      # Variance (labeled VAV in report)
    "STD",      # Standard Deviation
    "RMS",      # Root Mean Square
    "MAX",      # Maximum Value
    "MAV",      # Mean Absolute Value
    "LOG_VAR",  # Log-Variance
]
feature_importances = best_rf.feature_importances_
plt.figure(figsize=(10, 6))
plt.bar(feature_names, feature_importances)
plt.title("Feature Importances (Random Forest)")
plt.xlabel("Feature Name")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "rf_feature_importance.png"), dpi=150)
plt.show()

total_time = tuning_time + train_time + test_time
print(f"\nTotal time taken: {total_time:.2f} seconds.")

# Save the best model and scaler
model_path = os.path.join(models_dir, "best_random_forest_model.pkl")
scaler_path = os.path.join(models_dir, "standard_scaler.pkl")
joblib.dump(best_rf, model_path)
joblib.dump(scaler, scaler_path)

print(f"Model saved to: {model_path}")
print(f"Scaler saved to: {scaler_path}")
