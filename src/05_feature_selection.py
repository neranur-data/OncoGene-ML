import pandas as pd

# Load the dataset
df = pd.read_csv("data/processed/final_dataset.csv")

# Inspect samples from the same patient
patient_counts = df["Patient_ID"].value_counts()

print("Total Samples:", len(df))
print("Unique Patient IDs:", df["Patient_ID"].nunique())

print("\nSamples per Patient:")
print(patient_counts.value_counts().sort_index())

# Inspect repeated patient IDs
paired_samples = df[
    df["Patient_ID"].duplicated(keep=False)
]

print("\nRepeated Patient IDs:")
print(paired_samples[
    ["Patient_ID", "Sample_Title", "Tissue_Type"]
].sort_values("Patient_ID").head(10))

from sklearn.model_selection import GroupShuffleSplit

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

# Split data by patient groups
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

# Check patient overlap
train_patients = set(groups.iloc[train_idx])
test_patients = set(groups.iloc[test_idx])

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nPatient Overlap:")
print(len(train_patients & test_patients))

from sklearn.feature_selection import SelectKBest, f_classif

# Select the top 100 features using training data
selector = SelectKBest(score_func=f_classif, k=100)

X_train_selected = selector.fit_transform(X_train, y_train)

# Apply the same feature selection to test data
X_test_selected = selector.transform(X_test)

# Retrieve selected feature names
selected_features = X_train.columns[selector.get_support()]

print("\nSelected Feature Count:", len(selected_features))
print("Training Shape:", X_train_selected.shape)
print("Testing Shape:", X_test_selected.shape)

print("\nFirst 10 Selected Features:")
print(selected_features[:10].tolist())

# Save selected probe set IDs
pd.DataFrame({
    "Probe_Set_ID": selected_features
}).to_csv("results/selected_features.csv", index=False)

print("\nSelected features saved successfully.")