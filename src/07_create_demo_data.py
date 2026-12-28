import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# Load the processed dataset
df = pd.read_csv("data/processed/final_dataset.csv")

# Reproduce the original patient-level split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

_, test_idx = next(
    splitter.split(df, df["Target"], df["Patient_ID"])
)

# Select five held-out samples
demo = df.iloc[test_idx].head(5).copy()

# Remove labels and patient metadata
demo = demo.drop(columns=[
    "Sample_Title",
    "Tissue_Type",
    "Patient_ID",
    "Target"
])

# Save the demo dataset
Path("data/demo").mkdir(parents=True, exist_ok=True)

demo.to_csv(
    "data/demo/demo_gene_expression.csv",
    index=False
)

print("Demo dataset created successfully.")
print("Demo dataset shape:", demo.shape)