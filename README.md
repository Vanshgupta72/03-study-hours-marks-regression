# Study Hours vs Marks — Linear Regression

[![CI](https://github.com/Vanshgupta72/03-study-hours-marks-regression/actions/workflows/ci.yml/badge.svg)](https://github.com/Vanshgupta72/03-study-hours-marks-regression/actions/workflows/ci.yml)

A reproducible machine-learning project that estimates marks from study hours using **Linear Regression**.

> **Dataset notice:** The original upload did not contain `Book1.csv`. This repository includes a small, clearly labelled illustrative sample dataset so the project can be executed immediately. Replace it with your own appropriately licensed data for meaningful analysis.

## Project structure

```text
03_study_hours_marks_regression/
├── data/
│   └── sample_study_hours_marks.csv
├── src/
│   ├── config.py
│   ├── data.py
│   └── modeling.py
├── tests/
├── reports/
├── models/
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Requirements and setup

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For macOS/Linux, activate with `source .venv/bin/activate`.

## Dataset format

CSV must contain these columns:

| Column | Meaning | Validation |
|---|---|---|
| `HOURS` | Study hours | Numeric, finite, non-negative |
| `MARKS` | Marks | Numeric, finite, from 0 to 100 |

Place your actual dataset at `data/Book1.csv`, or pass a custom path using `--data`.

## Train and evaluate

Using the included illustrative sample:

```bash
python train.py
```

Using your own dataset:

```bash
python train.py --data data/Book1.csv
```

The script:
1. Validates the data.
2. Creates a reproducible 80/20 train/holdout split.
3. Evaluates on holdout rows (not the training rows).
4. Reports MAE, MSE, RMSE and R².
5. Refits a final model on all available rows and saves it to `models/`.
6. Saves metrics JSON and a holdout plot under `reports/`.

## Predict

Train the model first, then:

```bash
python predict.py --hours 5
```

The prediction is an estimate, not a guarantee. Predictions are restricted to 0–24 input hours and clipped to the 0–100 marks scale.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Interpretation and limitations

- Linear Regression assumes a linear relationship between study hours and marks.
- A small or biased dataset will not generalize reliably.
- Holdout metrics depend on the particular split; use more data and cross-validation for stronger evaluation.
- Marks are bounded in reality; ordinary Linear Regression does not inherently enforce this, so predictions are bounded to 0–100 for display.
- Correlation between study hours and marks does not prove that study hours alone cause academic performance.
- The bundled sample is illustrative and must not be cited as real student evidence.
