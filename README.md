# 🧬 OncoGene-ML

## Live Application

[Launch OncoGene-ML](https://oncogene-ml.streamlit.app/)

An interactive bioinformatics and machine learning
application for lung tissue classification.
### Lung Cancer Gene Expression Classification Using Machine Learning

## Project Overview

OncoGene-ML is a bioinformatics and machine learning
research project designed to classify lung tissue samples
as tumor or non-tumor using gene expression data.

The project integrates genomic data processing,
exploratory data analysis, feature selection,
supervised machine learning, patient-level validation,
and an interactive Streamlit application.

## Research Objective

To investigate whether gene expression patterns can
distinguish lung adenocarcinoma tissue from non-tumor
lung tissue using machine learning techniques.

## Dataset

The dataset was obtained from the NCBI Gene Expression
Omnibus (GEO).

- Accession: GSE10072
- Platform: GPL96 (Affymetrix HG-U133A)
- Data type: Microarray gene expression
- Normalization: Robust Multi-array Average (RMA)
- Total tissue samples: 107
- Unique patient identifiers: 74
- Tumor samples: 58
- Non-tumor samples: 49
- Probe sets: 22,283
- Selected features: 100

Dataset:
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE10072

## Project Workflow

```mermaid
flowchart TD
    A[NCBI GEO Dataset] --> B[Data Preparation]
    B --> C[Metadata Extraction]
    C --> D[Exploratory Data Analysis]
    D --> E[Patient-Level Train-Test Split]
    E --> F[Feature Selection]
    F --> G[Machine Learning]
    G --> H[Model Evaluation]
    H --> I[Streamlit Application]
```

## Exploratory Data Analysis

Exploratory analysis was performed to investigate
class distribution, gene expression patterns,
and sample-level variation.

### Tissue Distribution

![Tissue Distribution](results/target_distribution.png)

### Gene Expression Distribution

![Expression Distribution](results/expression_distribution.png)

### Principal Component Analysis

![PCA](results/pca_visualization.png)

PCA revealed substantial separation between tumor
and non-tumor tissue samples in this research cohort.

PCA was used for exploratory visualization only,
not as an input to the classification models.

## Machine Learning Methodology

### Supervised Learning

Two classification algorithms were evaluated:

- Logistic Regression
- Random Forest

### Feature Selection

SelectKBest with ANOVA F-test was used to select
100 informative probe sets from 22,283 available
probe sets.

### Data Leakage Prevention

Some patients contributed both tumor and non-tumor
tissue samples.

To reduce patient-level data leakage:

- GroupShuffleSplit was used for train-test splitting.
- Patient identifiers were used as grouping variables.
- Training set: 83 tissue samples.
- Test set: 24 tissue samples.
- Patient overlap between training and test sets: 0.
- Feature selection was fitted on training data only.
- Scikit-learn pipelines were used during validation.
- StratifiedGroupKFold was used for 5-fold
  cross-validation.

## Model Performance

### Cross-Validation Results

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 98.67% | 2.67% |
| Random Forest | 100.00% | 0.00% |

Random Forest was selected based on its
cross-validation performance.

### Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 95.83% |
| Precision (Tumor) | 92.86% |
| Recall (Tumor) | 100.00% |
| F1-Score (Tumor) | 96.30% |
| Specificity | 90.91% |

The model correctly classified 23 of 24
held-out tissue samples.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

- True Positives: 13
- True Negatives: 10
- False Positives: 1
- False Negatives: 0

These results represent performance within a single
research dataset, not clinical diagnostic performance.

## Interactive Streamlit Application

The application provides a user-friendly interface
for interacting with the trained machine learning model.

### Application Features

- CSV file upload
- Input data validation
- Gene expression classification
- Sample-level predictions
- Prediction summary
- Interactive visualization
- Downloadable prediction results
- Model performance dashboard

The application requires compatible RMA-normalized
GPL96 gene expression data containing all 22,283
required probe sets.

## Project Structure

```text
OncoGene-ML/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   ├── processed/
│   └── demo/
├── models/
├── results/
└── src/
    ├── 01_data_loading.py
    ├── 02_metadata_extraction.py
    ├── 03_data_merging.py
    ├── 04_eda.py
    ├── 05_feature_selection.py
    ├── 06_model_training.py
    └── 07_create_demo_data.py
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib


## Installation and Usage

Python 3.11 is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/neranur-data/OncoGene-ML.git
cd OncoGene-ML
```

### 2. Create a virtual environment

```bash
conda create -n oncogene-ml python=3.11 -y
conda activate oncogene-ml
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

### 5. Run a demonstration

First, download and prepare the original dataset
by following the Reproducing the Analysis section.

Then generate the demo dataset:

```bash
python src/07_create_demo_data.py
```

Upload the generated file:

```text
data/demo/demo_gene_expression.csv
```

Click Predict to generate classification results.

The demo contains five held-out tissue samples.
It is intended for application demonstration,
not external validation.

The dataset files are not distributed with this
repository.

## Reproducing the Analysis

Download the original dataset:

```bash
mkdir -p data/raw data/processed results models

curl -L "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE10nnn/GSE10072/matrix/GSE10072_series_matrix.txt.gz" \
-o data/raw/GSE10072_series_matrix.txt.gz
```

Run the analysis scripts sequentially:

```bash
python src/01_data_loading.py
python src/02_metadata_extraction.py
python src/03_data_merging.py
python src/04_eda.py
python src/05_feature_selection.py
python src/06_model_training.py
python src/07_create_demo_data.py
```

## Scientific Limitations

- Relatively small sample size.
- High-dimensional gene expression data.
- Single research cohort and microarray platform.
- Original expression data were normalized before
  the machine learning train-test split.
- No independent external validation.
- Potential batch effects and population-specific bias.
- Selected probe sets are not clinically validated
  biomarkers.
- Input validation cannot independently verify
  biological or normalization compatibility.

The reported performance should not be interpreted
as evidence of clinical diagnostic accuracy.

## Future Improvements

- External validation using independent datasets.
- Biological interpretation of selected probe sets.
- DNA repair gene expression analysis.
- Smoking-associated gene expression analysis.
- Differential gene expression analysis.
- Pathway enrichment analysis.
- Explainable AI using SHAP.
- Integration with additional genomic data sources.

## References

- NCBI Gene Expression Omnibus: GSE10072
- Original study: PubMed PMID 18297132
- Scikit-learn documentation
- Streamlit documentation

https://pubmed.ncbi.nlm.nih.gov/18297132/

## Disclaimer

This project is intended exclusively for research
and educational purposes.

It is not a clinically validated diagnostic tool
and must not be used for patient diagnosis or
treatment decisions.

## Author

**Nera Ina, Ph.D.**

Medical Biochemistry | Bioinformatics |
Data Science | Software Development
