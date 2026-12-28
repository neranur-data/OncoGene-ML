import gzip

# Inspect the original dataset
with gzip.open(
    "data/raw/GSE10072_series_matrix.txt.gz", "rt"
) as file:
    for _ in range(10):
        print(file.readline().strip())

import pandas as pd

# Load gene expression matrix
df = pd.read_csv(
    "data/raw/GSE10072_series_matrix.txt.gz",
    sep="\t",
    comment="!",
    compression="gzip"
)

# Inspect dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display the first five rows
print(df.head())

# Set probe IDs as index and transpose the matrix
df = df.set_index("ID_REF").T

print("\nTransposed Dataset Shape:")
print(df.shape)

print(df.head())

# Check missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Check data types
print("\nData Types:")
print(df.dtypes.value_counts())

# Save the expression matrix for future analysis
df.index.name = "Sample_ID"

df.to_csv("data/processed/gene_expression.csv")

print("\nGene expression dataset saved successfully.")