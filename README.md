# Disaster Tweet Classification

A supervised machine learning project for identifying disaster-related social media posts using TF-IDF and five classical classifiers.

## Results at a glance

The optimized Logistic Regression model achieved **79.66% accuracy**, **72.03% holdout F1**, and **0.8605 ROC-AUC**. Its cross-validation training–validation F1 gap fell from 27.46 to 7.01 percentage points.

## Dataset and preprocessing

The labeled `train.csv` contains 7,613 tweets with binary labels (1: disaster, 0: non-disaster). Lowercasing, URL and mention removal, hashtag marker removal, and whitespace normalization were applied. Removing 262 conflicting-label records and 517 remaining duplicate records left 6,834 tweets (4,050 non-disaster and 2,784 disaster).

![Class distribution](images/class_distribution.png)

Character and word counts were used for exploratory analysis only. The stratified 80/20 split produced 5,467 training and 1,367 holdout samples.

## Modeling

- TF-IDF inside each scikit-learn pipeline, fitted within training folds.
- Baseline: up to 10,000 unigram and bigram features, minimum document frequency 2.
- Five-fold stratified cross-validation, GridSearchCV and F1 scoring.
- RandomizedSearchCV for feature reduction, regularization and complexity control (8 candidates per model).
- Final model: Logistic Regression, C=1, up to 2,000 unigram features, minimum document frequency 10.

## Model comparison

| Model | Initial holdout F1 | Baseline CV F1 | Optimized CV F1 | Gap before | Gap after |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | .7409 | .7048 | .7116 | .2746 | .0701 |
| Naive Bayes | .7154 | .7066 | .6964 | .1890 | .0774 |
| Linear SVM | .7333 | .7037 | .7085 | .2771 | .2125 |
| Decision Tree | .6333 | .6151 | .5269 | .3810 | .1542 |
| Random Forest | .6959 | .6653 | .6448 | .3308 | .1467 |

![Generalization gap](images/generalization_gap.png)

Logistic Regression was selected by optimized CV F1. Reduced gaps did not always imply improved validation performance.

## Final supplementary holdout evaluation

| Metric | Value |
|---|---:|
| Accuracy | 79.66% |
| Precision | 81.92% |
| Recall | 64.27% |
| F1 | 72.03% |
| ROC-AUC | 0.8605 |

![Confusion matrix](images/confusion_matrix.png)

![ROC curve](images/roc_curve.png)

## Run locally

1. Install Python and run `pip install -r requirements.txt`.
2. Obtain the labeled dataset (see [data instructions](data/README.md)) and place it at `data/train.csv`.
3. Run `jupyter notebook` and open `Disaster_Detection.ipynb`.
4. Run all cells in order. Model tuning and learning curves may take considerable time.

The notebook saves `final_disaster_model.pkl`. Apply the notebook's `clean_text` function to new raw tweets before passing them to the saved pipeline. Only load trusted joblib files.

## Limitations

The holdout was examined before optimization, so these results are supplementary rather than an independent final test. Label-based conflict removal before splitting can introduce selection bias; near-duplicate overlap was not assessed. CV scores used for tuning are not independent estimates. The final model missed 199 disaster tweets, and its holdout F1 and recall decreased relative to baseline Logistic Regression. Future work should prioritize recall and independent evaluation.

## Reproducibility

This repository preserves the original notebook's recorded analytical results. Duplicate cells and presentation-export utilities were removed, the dataset path was made relative, and raw tweet previews were cleared. The edited notebook has not been retrained. Dependency versions are not verified against the original Colab runtime; results may vary.

## References

- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [Natural Language Processing with Disaster Tweets (Kaggle)](https://www.kaggle.com/competitions/nlp-getting-started)
