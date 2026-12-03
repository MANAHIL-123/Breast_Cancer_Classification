# Breast Cancer Classification

Machine learning project comparing classification models on the
Breast Cancer Wisconsin dataset (scikit-learn).

## What I did
- Loaded the dataset and built a feature/label table with Pandas
- Trained KNN, Decision Tree and Random Forest models
- Compared them using 5-fold cross-validation
- Showed that feature scaling improves KNN accuracy

## Results (5-fold cross-validation)
| Model | Accuracy |
|---|---|
| Decision Tree | 91.4% |
| KNN (no scaling) | 92.8% |
| KNN (scaled) | 96.5% |
| Random Forest | 96.7% |

## Tech
Python, scikit-learn, Pandas

## Run
pip install pandas scikit-learn
python breast_cancer_ML.py
