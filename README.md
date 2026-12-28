# Insurance Charge Prediction

Predicts medical insurance charges from personal details, using a tuned Gradient Boosting model and a Gradio web interface.

## Dataset

`insurance.csv` has 1,338 records.

- **Features:** age, sex, BMI, number of children, smoker, region
- **Target:** `charges`

## Method

1. Numeric features: median imputation and standard scaling
2. Categorical features: most-frequent imputation and one-hot encoding
3. 80/20 train-test split with `random_state=42`
4. Grid search over 36 combinations of `n_estimators`, `max_depth`, `learning_rate` and `min_samples_split`, with 5-fold cross-validation on the training set

**Best parameters:** 100 trees, maximum depth 3, learning rate 0.05, `min_samples_split` 5

## Results (test set)

| R² | RMSE | MAE |
| --- | --- | --- |
| 0.88 | about $4,300 | about $2,460 |

## Run it

Requires Python 3.13 or newer.

```bash
git clone https://github.com/sazzathh/insurance_final_exam.git
cd insurance_final_exam
pip install -r requirements.txt
python gb_train.py   # trains, tunes and saves Insurance_gb_model.pkl
python app.py        # starts the Gradio app
```

`app.py` uses `share=True`, so Gradio also creates a temporary public link.

## Files

| File | Purpose |
| --- | --- |
| `gb_train.py` | Training, tuning and evaluation |
| `app.py` | Gradio interface |
| `Insurance_gb_model.pkl` | Saved pipeline |
| `insurance.csv` | Dataset |

## Limitations

This is a learning project. The predictions are not real insurance quotes.
