# ClinTox Molecular Toxicity Prediction

## Objective 
- Predict molecular toxicity using chemical descriptors generated from SMILES strings.

## Dataset
- ClinTox dataset
- Target: CT_TOX (molecular toxicity classification)

## Generation of Chemical Descriptors
Chemical descriptors were generated from SMILES strings using RDKit:

- Molecular Weight (MolWt)
- LogP
- Topological Polar Surface Area (TPSA)
- Number of Hydrogen Donors
- Number of Hydrogen Acceptors
- Number of Rotatable Bonds

## Models Used
- Logistic Regression (L2)
- Random Forest

## Evaluation
- 5-fold Stratified Cross-Validation
- Accuracy, Precision, Recall, F1 Score

## Results
| Model | Mean CV Accuracy | Mean CV Precision | Mean CV Recall | Mean CV F1 |
|---------|---------|---------|---------|---------:|
| Logistic Regression (Balanced) | 0.681 | 0.145 | 0.663 | 0.237 |
| Random Forest | 0.917 | 0.217 | 0.035 | 0.059 |
| Random Forest (Balanced) | 0.914 | 0.157 | 0.036 | 0.056 |
| Logistic Regression | 0.924 | 0.000 | 0.000 | 0.000 |

## Best Result
- Logistic Regression with class weighting achieved the highest mean cross-validation F1 score (~0.24) and substantially improved recall for the minority class.

## Interpretation
- Accuracy alone was misleading because the dataset was highly imbalanced and models could achieve high accuracy while failing to identify toxic compounds.
- Standard Logistic Regression failed to identify toxic compounds and achieved zero recall.
- Applying class weighting substantially increased recall and produced the best F1 score.
- Random Forest achieved high accuracy but identified very few toxic compounds.

## Limitations
- Strong class imbalance (92.4% vs. 7.6%)
- More molecular descriptors can be used
- Only two machine learning models were evaluated
- No independent test set was available