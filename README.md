# Home Credit Default Risk

A machine learning project that predicts whether a loan applicant will repay their loan, based on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/) Kaggle competition.

I built this with a team of four as a course project at Indiana University.

## What it does

- Explores the Home Credit data: 307,511 past loans in the main training table, each with 121 features, plus six related tables (bureau, bureau balance, previous applications, credit card balance, installments and POS cash).
- Cleans the data: drops columns with too many missing values, fills the rest, and encodes categorical features.
- Trains and compares baseline models on 118 features from the main application table, scored with ROC AUC, the metric the competition uses.

## Results

| Model | Valid AUC | Test AUC | Test accuracy |
|---|---|---|---|
| **Logistic regression** | **0.744** | **0.749** | **0.916** |
| Random forest | 0.713 | 0.711 | 0.916 |
| Gaussian naive Bayes | 0.542 | 0.543 | 0.158 |
| Decision tree | 0.538 | 0.537 | 0.850 |

Logistic regression worked best. The tree models scored perfectly on the training data but much lower on new data, so they were overfitting.

## Project files

- `Group22_Phase1/`: data exploration and the plan for joining the extra tables.
- `Group22_Phase2/`: the baseline models, the Kaggle submission notebook, the report, the slides and a video walkthrough.

## How to run it

1. Get a Kaggle API key and accept the competition rules on Kaggle.
2. Download the data:
   ```bash
   pip install kaggle
   kaggle competitions download home-credit-default-risk
   ```
3. Unzip it, point `DATA_DIR` in the notebook at that folder, and open the Phase 2 notebook in Jupyter.

## Tech used

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter
