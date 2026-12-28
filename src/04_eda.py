import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the prepared dataset
df = pd.read_csv("data/processed/final_dataset.csv")

# Inspect the dataset
print("Dataset Shape:")
print(df.shape)

print("\nTarget Distribution:")
print(df["Target"].value_counts())

# Visualize target distribution
sns.countplot(data=df, x="Target")

plt.title("Lung Tissue Distribution")
plt.xlabel("Tissue Type")
plt.ylabel("Number of Samples")
plt.xticks([0, 1], ["Non-Tumor", "Tumor"])

plt.tight_layout()
plt.savefig("results/target_distribution.png")
plt.show()

# Select gene expression features
X = df.drop(columns=[
    "Sample_ID",
    "Sample_Title",
    "Tissue_Type",
    "Patient_ID",
    "Target"
])

# Visualize gene expression distribution
plt.figure(figsize=(10, 5))

sns.histplot(X.to_numpy().flatten(), bins=50, kde=True)

plt.title("Gene Expression Distribution")
plt.xlabel("Expression Value")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("results/expression_distribution.png")
plt.show()

from sklearn.decomposition import PCA

# Reduce expression features to two components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Create PCA dataframe
pca_df = pd.DataFrame(
    X_pca, columns=["PC1", "PC2"]
)

pca_df["Tissue"] = df["Target"].map({
    0: "Non-Tumor",
    1: "Tumor"
})

# Visualize tissue separation
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Tissue",
    s=70
)

plt.title("PCA of Lung Tissue Samples")
plt.tight_layout()
plt.savefig("results/pca_visualization.png")
plt.show()