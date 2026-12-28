import pandas as pd

# Load processed datasets
expression = pd.read_csv("data/processed/gene_expression.csv")
metadata = pd.read_csv("data/processed/metadata.csv")

# Merge datasets using Sample_ID
df = expression.merge(
    metadata,
    on="Sample_ID",
    how="inner",
    validate="one_to_one"
)

# Inspect merged dataset
print("\nMerged Dataset Shape:")
print(df.shape)

print("\nTarget Distribution:")
print(df["Target"].value_counts())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Save the final dataset
df.to_csv("data/processed/final_dataset.csv", index=False)

print("\nFinal dataset saved successfully.")