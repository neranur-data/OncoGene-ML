import gzip
import csv
import pandas as pd

file_path = "data/raw/GSE10072_series_matrix.txt.gz"

# Extract sample metadata
with gzip.open(file_path, "rt") as file:
    for row in csv.reader(file, delimiter="\t"):

        # Skip empty rows
        if not row:
            continue

        if row[0] == "!Sample_geo_accession":
            sample_ids = row[1:]

        elif row[0] == "!Sample_source_name_ch1":
            tissue_types = row[1:]

        elif row[0] == "!Sample_title":
            sample_titles = row[1:]

# Create metadata dataframe
metadata = pd.DataFrame({
    "Sample_ID": sample_ids,
    "Sample_Title": sample_titles,
    "Tissue_Type": tissue_types
})

# Inspect metadata
print(metadata.head(10))

print("\nDataset Shape:")
print(metadata.shape)

print("\nTissue Distribution:")
print(metadata["Tissue_Type"].value_counts())


# Extract patient identifiers from sample titles
metadata["Patient_ID"] = metadata["Sample_Title"].str.split("_").str[-1]

# Inspect patient information
print("\nPatient Information:")
print(metadata.head(10))

print("\nNumber of Unique Patient IDs:")
print(metadata["Patient_ID"].nunique())

# Create binary target variable
metadata["Target"] = metadata["Tissue_Type"].map({
    "Adenocarcinoma of the Lung": 1,
    "Normal Lung Tissue": 0
})

# Check target distribution
print("\nTarget Distribution:")
print(metadata["Target"].value_counts())

# Check for missing target values
print("\nMissing Target Values:")
print(metadata["Target"].isnull().sum())

# Save metadata for future analysis
metadata.to_csv("data/processed/metadata.csv", index=False)

print("\nMetadata saved successfully.")
