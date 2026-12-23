# Employee Attrition Prediction

**Can a statistically strong relationship improve predictions?** In this synthetic Kaggle dataset, burnout and engagement showed a strong interaction. Adding their product reduced cross-validated ROC-AUC for all three algorithms.

I compared logistic regression, LightGBM and CatBoost on the same five folds. A blend of **70% tuned CatBoost and 30% baseline LightGBM** achieved **0.835978 ROC-AUC** and **0.350831 log loss** on 139,938 held-out rows. Its advantage over tuned CatBoost was only 0.000103 AUC.

[Read the executed notebook](notebooks/employee_attrition_prediction.ipynb) · [Get the data](data/README.md) · [Inspect the experiment tables](results/README.md)

## Project Summary

This project follows one classification problem from data quality checks through a reproducible competition submission. It separates statistical evidence from model selection and examines how feature engineering changes with the algorithm.

## Business Problem

A retention team may want to rank employees by estimated departure risk, while a planning team may care about how well probabilities match observed rates. ROC-AUC measures ranking and log loss penalizes confident errors. This synthetic competition does not establish a real prediction horizon, an intervention policy or the benefit of any retention action.

## Dataset Source

[Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/data) provides 699,689 labeled rows and 299,867 unlabeled rows. There are 27 predictors after excluding the identifier and target. The positive class is `attrition = Yes`, approximately 17.8% of the development sample. Raw data is excluded from this repository.

## Methodology

1. Reserve a stratified 20% holdout. Use the remaining 559,751 rows for development.
2. Check IDs, missing values, duplicate profiles and timing inconsistencies. Keep uncertain values and evaluate five flags as features.
3. Compare three models on identical shuffled stratified folds. Fit scaling, encoders, category levels and peer statistics within each training fold.
4. Evaluate 11 feature families per model. Inspect out-of-fold (OOF) errors, calibration and Brier scores.
5. Screen 15 configurations per boosting algorithm. Evaluate each algorithm's top two on all five development folds.
6. Score 66 probability mixtures in 10-point weight increments. Evaluate the locked blend on the holdout, then refit on all labeled rows for submission.

## Model Comparison

Mean CV AUC averages fold scores. Pooled OOF AUC uses one probability per development row and also compares rankings across folds. The selected configurations used these same development data.

| Model | Mean CV AUC | Pooled OOF AUC | Pooled log loss |
|---|---:|---:|---:|
| Logistic regression | 0.830940 | 0.830937 | 0.355573 |
| Logistic regression with squares, overtime × balance and flags | 0.831658 | 0.831655 | 0.354375 |
| LightGBM baseline | 0.834710 | 0.834706 | 0.351767 |
| CatBoost baseline | 0.834644 | 0.834638 | 0.351759 |
| Tuned CatBoost | 0.835348 | 0.835344 | 0.351177 |
| Weighted blend | — | **0.835500** | **0.351059** |

![Individual fold AUC and mean scores for the linear models and tree baselines](images/05-models.png)

The two tree baselines differed by about 0.000066 mean AUC, much less than their fold-to-fold variation.

## Key Findings

### An association can be strong and still add little predictive value

![Attrition percentages by burnout and engagement quartiles](images/04-interaction.png)

Among employees in the lowest engagement quartile, the attrition rate rose from 10.4% to 52.3% across burnout extremes. The grouped interaction test was significant after adjustment for the original eight hypotheses. A single continuous product term did not improve AUC. The two analyses use different functional forms and answer different questions.

### Feature engineering depends on the model

![Mean AUC changes for all eleven feature families and three models](images/06-ablation.png)

Five squares, the overtime × work-life balance product and five quality flags together improved logistic regression by 0.000718 mean AUC. The tree models showed no consistent gain from adding those same individual families. The final trees retained the original 27 predictors.

### Probability quality matters

![Reliability curves for three models using development OOF predictions](images/08-calibration.png)

The Brier scores were 0.11084 for the selected linear model, 0.11004 for LightGBM and 0.11001 for baseline CatBoost. Calibration estimates at very high probabilities are based on relatively few rows. No calibration model was fitted.

### Tuning and blending

CatBoost candidate 6 improved mean CV AUC by 0.000704. Both shortlisted LightGBM configurations scored below its baseline. The highest pooled OOF score used 70% tuned CatBoost, 30% LightGBM and no logistic regression. The neighboring 60/40 blend was within 0.000014 AUC.

## Final Results

| Independent holdout | ROC-AUC |
|---|---:|
| LightGBM | 0.835150 |
| Tuned CatBoost | 0.835875 |
| **Weighted blend** | **0.835978** |

The blend's holdout log loss was **0.350831**. The final submission contains 299,867 probabilities matched by ID to the Kaggle template. Generating the CSV does not upload it.

| Competition evaluation | Score |
|---|---:|
| Kaggle leaderboard ROC-AUC | |

## Limitations

- The data is synthetic. Associations cannot establish causes or justify employment decisions.
- Feature screening, tuning and blend selection reused development rows. The selected OOF performance can be optimistic. The holdout is a single internal split.
- Highly correlated model outputs limit the headroom for blending. The small gain over CatBoost may change under resampling.
- Calibration summaries depend on bin boundaries. The project does not define a decision threshold or estimate the cost of errors.

## Installation and Usage

Use Python 3.13 and a fresh virtual environment. The following commands assume a POSIX shell from the repository root. On macOS, install the OpenMP runtime for LightGBM first with `brew install libomp` if needed.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks/employee_attrition_prediction.ipynb
```

Alternatively, open the notebook in VS Code and select the new Python environment. [Place the three CSVs in data/](data/README.md) before running all cells from the top. No credentials or private artifacts are required.

The default run trains the core models, reads two aggregate experiment summaries, recreates the figures in `images/` and writes `outputs/submission_ensemble.csv`. For the longer experiment replays, enable `REPLAY_ABLATION` and `REPLAY_SEARCH` in the first cell. See [experiment details](results/README.md). Training is CPU intensive. Library builds and thread scheduling can affect small score differences.

## Technologies Used

Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, LightGBM, CatBoost, Matplotlib and Jupyter. The reusable functions are in [src/](src/).

## Future Improvements

- Estimate the variability of small AUC differences with repeated splits or nested cross-validation.
- Assess calibration on additional data before considering probability recalibration.
- Evaluate performance over time and across groups if representative longitudinal data becomes available.

## AI assistance

I used AI assistance to implement and debug code, check reproducibility, and edit the notebook and documentation. The reported scores come from executed experiments. Suggestions for future work have not been evaluated.
