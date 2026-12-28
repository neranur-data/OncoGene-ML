import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load the dataset
df = pd.read_csv("data/processed/final_dataset.csv")

# Define features, target and patient groups
X = df.drop(columns=[
    "Sample_ID",
    "Sample_Title",
    "Tissue_Type",
    "Patient_ID",
    "Target"
])

y = df["Target"]
groups = df["Patient_ID"]

# Reproduce the previous patient-based split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Build the Logistic Regression pipeline
lr_pipeline = Pipeline([
    ("selection", SelectKBest(f_classif, k=100)),
    ("scaling", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train the model
lr_pipeline.fit(X_train, y_train)

print("\nLogistic Regression trained successfully.")

from sklearn.ensemble import RandomForestClassifier

# Build the Random Forest pipeline
rf_pipeline = Pipeline([
    ("selection", SelectKBest(f_classif, k=100)),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train the model
rf_pipeline.fit(X_train, y_train)

print("\nRandom Forest trained successfully.")

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_score
)

# Define patient-based cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Compare the models
models = {
    "Logistic Regression": lr_pipeline,
    "Random Forest": rf_pipeline
}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring="accuracy"
    )

    print(f"\n{name}")
    print("CV Scores:", scores.round(4))
    print(f"Mean Accuracy: {scores.mean():.2%}")
    print(f"Standard Deviation: {scores.std():.2%}")


    # Final predictions on the held-out test set
y_pred = rf_pipeline.predict(X_test)

print("\nActual Labels:")
print(y_test.to_numpy())

print("\nPredicted Labels:")
print(y_pred)

# Evaluate final model performance
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Non-Tumor", "Tumor"]
))

# Visualize the confusion matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Non-Tumor", "Tumor"],
    cmap="Blues"
)

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()

# Save the trained Random Forest pipeline
import joblib
from pathlib import Path

Path("models").mkdir(exist_ok=True)

joblib.dump(
    rf_pipeline,
    "models/random_forest_pipeline.joblib"
)

print("\nModel saved successfully.")