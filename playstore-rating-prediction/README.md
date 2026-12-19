# Predicting Google Play Store App Ratings

An end-to-end machine learning project that predicts an app's average user rating (1–5 ★) from its Google Play listing: category, installs, price, size, ads, update history and **the words in its name**. It covers the full workflow, from cleaning 2.3 million raw listings to a deployed web app that explains each prediction.

**[📓 View the notebook](google_play_rating_prediction.ipynb)** · **[🚀 Run the web app](#run-the-web-app)**

## Results

Cross-validated RMSE in stars (5 folds, 80,000 training apps). Lower is better.

| Model | CV RMSE |
|---|---|
| Baseline (predict the mean) | 0.655 |
| Ridge regression | 0.621 |
| Random forest | 0.582 |
| scikit-learn gradient boosting, tuned | 0.581 |
| XGBoost / CatBoost | 0.580 |
| LightGBM, tuned with Optuna | 0.577 |
| **LightGBM + app-name text feature (final)** | **0.567** |

**Final model on the held-out test set (20,000 apps):** RMSE **0.568**, MAE **0.42**, R² **0.26**. That's 14% lower error than the baseline.

## Key findings

- **A rating of 0 means "never rated", not "terrible".** About 46% of apps have no ratings. Treating those zeros as real ratings, and using review count as a feature, gives a deceptively low RMSE of 0.45. That's target leakage, and the notebook demonstrates it (section 11).
- **Popularity is the strongest signal.** Installs matter more than twice as much as any other listing feature (permutation importance).
- **App names carry real signal.** Community and faith apps ("church", "Quran", "Bible") rate highest. Apps that promise something they often can't deliver ("remote for TV/AC", "walkthrough", "VR") rate lowest. Adding a TF-IDF name score was the single largest improvement, larger than changing algorithms or tuning.
- **Better features beat better algorithms here:** XGBoost, LightGBM and CatBoost all landed within 0.001 RMSE of each other.
- **Statistical vs. practical significance:** with ~1M apps every test has p ≈ 0, so the notebook reports effect sizes. Editor's Choice has a small-to-medium effect (Cohen's d = 0.38). In-app purchases have none (d ≈ 0).
- **Rated at all?** A separate classifier predicts whether an app will reach 10 ratings with ROC AUC 0.95. Together with the rating model, this gives a **two-stage (hurdle) model** that covers every app.

## What's inside the notebook

| Part | Contents |
|---|---|
| Data cleaning | Parsing `"19M"`, `"4.1 and up"`, `"Feb 26, 2020"` with unit-tested functions |
| Target definition | Why 0-star ratings are missing values, and why to require 10+ ratings |
| Feature engineering | App age, days since update, developer portfolio size, log installs |
| EDA & statistics | Binned trend plots, Spearman correlations, Welch t-tests, ANOVA, Cohen's d, η² |
| Modelling | Leak-free scikit-learn pipelines, 5-fold CV, baseline → Ridge → RF → GBM → MLP |
| Tuning | `RandomizedSearchCV` and Bayesian optimisation with Optuna |
| Evaluation | Held-out test set, residual analysis by rating band |
| Interpretation | Permutation importance, partial dependence, **SHAP** (beeswarm, dependence, waterfall) |
| Data-leakage case study | Reproducing and explaining an over-optimistic result |
| Two-stage model | Classifier + regressor, with ROC, calibration and a confusion matrix |
| NLP | TF-IDF on app names, stacked out-of-fold to avoid leakage |
| Boosting libraries | XGBoost vs LightGBM vs CatBoost |
| Deployment | Streamlit app with an automated `AppTest` check |

## Run the web app

The Streamlit app lets you enter an app's details. It shows the predicted rating, the chance the app gets rated, what the name alone suggests, and a SHAP chart explaining the prediction.

```bash
git clone https://github.com/Arooba93/MyProjects.git
cd MyProjects/playstore-rating-prediction
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included (`playstore_app_bundle.joblib`), so the app runs **without** downloading the dataset.

> **macOS:** LightGBM and XGBoost need OpenMP: `brew install libomp`

## Reproduce the analysis

1. Download `Playstore.csv` from the [Google Play Store Apps dataset on Kaggle](https://www.kaggle.com/datasets/gauthamp10/google-playstore-apps) (≈ 650 MB, too large for GitHub) and put it in this folder.
2. `pip install -r requirements.txt`
3. Open `google_play_rating_prediction.ipynb` and run all cells. It takes about 30 minutes on a laptop, most of it the Optuna search; set `N_TRIALS` lower in section 15.1 to speed this up.

All randomness is seeded (`RANDOM_STATE = 42`). The `.joblib` model files need the exact library versions pinned in `requirements.txt`.

## Repository contents

| File | Description |
|---|---|
| `google_play_rating_prediction.ipynb` | Full analysis, with outputs |
| `app.py` | Streamlit web app |
| `playstore_app_bundle.joblib` | Final regressor, classifier and text model, used by the app |
| `playstore_rating_model.joblib` | Final rating model on its own |
| `requirements.txt` | Pinned dependencies |

## Tech stack

Python · pandas · NumPy · SciPy · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · SHAP · Matplotlib · seaborn · Streamlit

## Limitations

- Observational data: the findings are associations, not causes.
- A single snapshot from June 2021; ratings and the store change over time.
- The model is pulled toward the average: it over-predicts apps that are actually rated 1–2★.

## Data

[Google Play Store Apps](https://www.kaggle.com/datasets/gauthamp10/google-playstore-apps) by Gautham Prakash, on Kaggle: 2.3M apps scraped in June 2021.
