# Thyroid disease classification

Classifying patients as negative, hypothyroid or hyperthyroid from their laboratory tests and clinical records. Two of the three classes are rare, and many values are missing, some of them for reasons that say something about the patient. The notebooks go from preparing the data and choosing a metric to two baselines, gradient boosting and a neural network.

An exercise in machine learning, not a diagnostic tool.

## The data

The [Thyroid Disease dataset on Kaggle](https://www.kaggle.com/datasets/emmanuelfwerr/thyroid-disease-data), which comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/102/thyroid+disease) (Ross Quinlan, Garavan Institute; CC BY 4.0): 9,172 patient records with thyroid hormone measurements (TSH, T3, TT4, T4U, FTI, TBG), clinical conditions and treatments, and whether each test was measured. The original diagnosis codes are grouped into three classes:

| Class | Records | Share |
| --- | --- | --- |
| negative | 8,264 | 90.1% |
| hypothyroid | 667 | 7.3% |
| hyperthyroid | 241 | 2.6% |

`src/data_loader.py` downloads the data with `kagglehub` the first time it runs: the repository stores no data.

## The notebooks

Read them in order:

| Notebook | Content |
| --- | --- |
| [01_data_preparation](01_data_preparation.ipynb) | Loading and cleaning the data, grouping the diagnoses into three classes, distributions by class, which values are missing and why, correlations |
| [02_metrics_deep_dive](02_metrics_deep_dive.ipynb) | Why accuracy misleads when nine patients in ten are negative, what each kind of mistake costs, and the metric used from here on: the macro F2 score of the two disease classes |
| [03_baseline_models](03_baseline_models.ipynb) | Two baselines under cross-validation: logistic regression with simple imputation, and a random forest that takes missing values as they are; classification reports and confusion matrices |
| [04_xgboost](04_xgboost.ipynb) | Gradient boosting with XGBoost, a randomized hyperparameter search, and class weights that make training care about the rare classes |
| [05_neural_network](05_neural_network.ipynb) | A feed-forward network in PyTorch, with missing values filled with zero and flagged, a class-weighted loss, training curves and cross-validation |

## The code in `src/`

The notebooks share four modules:

- `data_loader.py`: downloads the data and returns it with the three classes (`load_thyroid_data_3_classes`), whole or already split into training and test sets.
- `preprocessing.py`: three preprocessing pipelines, one per way of handling missing values: simple imputation, missing values left to the model, and zero imputation with flags.
- `metrics.py`: the macro F2 score of the disease classes, and a scorer for scikit-learn's cross-validation and searches.
- `visualization.py`: histograms of each feature by class.

## Setup

Python 3.13 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Without uv, inside an environment: `pip install -r requirements.txt`. PyTorch is only needed by `05_neural_network`; on a computer without an NVIDIA GPU, install its CPU build first, which is much smaller: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Extend this example

- Tune a decision threshold for each class instead of predicting the most probable one, and check whether calibrating the probabilities first changes the result.
- Explain the best model with permutation importance or SHAP values, and write a short model card: a one-page summary of what the model is for, how it was evaluated and where it fails.
- Add the network's cross-validated score to the comparison table at the end of `05_neural_network`, which now says only "see CV above".

This repository is one of the worked examples of [avidaldo/ai](https://github.com/avidaldo/ai).
