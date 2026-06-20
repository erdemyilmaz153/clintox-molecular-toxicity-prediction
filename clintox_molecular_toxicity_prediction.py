'''
Molecular Toxicity Prediction

Dataset:
ClinTox SMILES Dataset

Objective:
Predict molecular toxicity using chemical descriptors generated from SMILES strings.

Models:
- Logistic Regression (L2 Regularization)
- Random Forest

Evaluation:
- 5-fold Stratified K-Fold CV
- Accuracy, Precision, Recall, F1

Best Result:
Logistic Regression with class weighting achieved the highest mean cross-validation F1 score (~0.24) and substantially
improved recall for the minority class.
'''

import pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
pd.set_option('display.expand_frame_repr', False)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from rdkit import Chem
from rdkit.Chem import Descriptors


# 1. Problem definition

# Predicting molecular toxicity using chemical descriptors generated from SMILES strings.


# 2. Data loading

df = pd.read_csv('clintox.csv')
print(df.head())

print(df.shape) # (1484, 3)
print(df.columns.tolist()) # just 3 columns; chemical descriptors need to be generated from SMILES.

# 3. Chemical descriptor generation from SMILES & Preprocessing

print(df.isnull().sum().sum()) # no missing values

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol)
    }


descriptor_list = df["smiles"].apply(calculate_descriptors)

valid_mask = descriptor_list.notna()

print("Total molecules:", len(df))
print("Invalid molecules:", (~valid_mask).sum())

df = df.loc[valid_mask].reset_index(drop=True)

X = pd.DataFrame(
    descriptor_list[valid_mask].tolist()
)

y = df["CT_TOX"].reset_index(drop=True)

print(X.shape) # (1480, 6)
print(X.info()) # All the columns are numeric

print(y.value_counts()) # 0: 1368; 1: 112
print(y.value_counts(normalize=True)) # 0: 0.924; 1: 0.0756
majority_baseline = y.value_counts(normalize=True).max()
print("Majority baseline:", majority_baseline) # 0.924


# 4. Baseline models

# Logistic Regression with L2 Regularization (default)
pipeline_l2 = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(penalty="l2", max_iter=1000, random_state=42))
])

# Random Forest
rf_model = RandomForestClassifier(random_state=42)

# Logistic Regression models linear relationships, while Random Forest can capture non-linear patterns.


# 5. Evaluation

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results_lr = cross_validate(
    pipeline_l2,
    X,
    y,
    cv=cv,
    scoring=scoring
)

results_rf = cross_validate(
    rf_model,
    X,
    y,
    cv=cv,
    scoring=scoring
)

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Mean CV Accuracy": [
        results_lr["test_accuracy"].mean(),
        results_rf["test_accuracy"].mean()
    ],
    "Mean CV Precision": [
        results_lr["test_precision"].mean(),
        results_rf["test_precision"].mean()
    ],
    "Mean CV Recall": [
        results_lr["test_recall"].mean(),
        results_rf["test_recall"].mean()
    ],
    "Mean CV F1": [
        results_lr["test_f1"].mean(),
        results_rf["test_f1"].mean()
    ]
})

print(results)


# 6. Class-weighted models

pipeline_l2_balanced = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        penalty="l2",
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

rf_model_balanced = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

results_lr_balanced = cross_validate(
    pipeline_l2_balanced,
    X,
    y,
    cv=cv,
    scoring=scoring
)

results_rf_balanced = cross_validate(
    rf_model_balanced,
    X,
    y,
    cv=cv,
    scoring=scoring
)

results_balanced = pd.DataFrame({
    "Model": [
        "Logistic Regression (Balanced)",
        "Random Forest (Balanced)"
    ],
    "Mean CV Accuracy": [
        results_lr_balanced["test_accuracy"].mean(),
        results_rf_balanced["test_accuracy"].mean()
    ],
    "Mean CV Precision": [
        results_lr_balanced["test_precision"].mean(),
        results_rf_balanced["test_precision"].mean()
    ],
    "Mean CV Recall": [
        results_lr_balanced["test_recall"].mean(),
        results_rf_balanced["test_recall"].mean()
    ],
    "Mean CV F1": [
        results_lr_balanced["test_f1"].mean(),
        results_rf_balanced["test_f1"].mean()
    ]
})

print(results_balanced)

print(
    "Balanced Logistic Regression F1 std:",
    results_lr_balanced["test_f1"].std()
)  # 0.044


# 7. Combining results

all_results = pd.concat(
    [results, results_balanced],
    ignore_index=True
)

all_results = all_results.sort_values(
    "Mean CV F1",
    ascending=False
)

print(all_results)

all_results.plot(
    x="Model",
    y="Mean CV F1",
    kind="bar"
)

plt.show()


# 8. Conclusion

# Logistic Regression with class weighting achieved the highest mean cross-validation F1 score (~0.24) and
# substantially improved recall for the minority class.
# Accuracy proved misleading because models achieved accuracy close to the majority-class baseline (~92) while
# failing to identify toxic compounds.
# Class weighting was effective for Logistic Regression but provided little benefit for Random Forest on this dataset.


# 9. Limitations

# Strong class imbalance (92.4% vs. 7.6%)
# More molecular descriptors can be used
# Only two machine learning models were evaluated
# No independent test set was available