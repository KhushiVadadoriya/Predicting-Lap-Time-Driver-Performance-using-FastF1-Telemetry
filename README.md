# Predicting Lap Time and Driver Performance with FastF1

This project builds a machine learning baseline to predict Formula 1 lap time using telemetry-derived race data from the FastF1 API.

The current pipeline uses the 2023 Bahrain Grand Prix race session and trains a Random Forest regressor on engineered lap-level features such as tire age, lap number, stint progression, and tire compound.

## Project Goals

- Build a reproducible end-to-end pipeline for F1 lap time prediction.
- Engineer interpretable race features from raw FastF1 session data.
- Train and evaluate a baseline model with standard regression metrics.
- Extract feature importance to generate strategy-oriented insights.

## Current Workflow

1. Load race data from FastF1 using `src/data_loader.py`.
2. Engineer model features in `src/features.py`.
3. Train and evaluate a Random Forest model in `src/train.py`.
4. Run the pipeline through `main.py` and print metrics + feature importance.

## Repository Structure

```text
.
|- main.py
|- README.md
|- requirements.txt
|- data/
|  |- 2023/
|     |- 2023-03-05_Bahrain_Grand_Prix/
|- notebooks/
|- src/
	 |- data_loader.py
	 |- features.py
	 |- train.py
```

## Features Used by the Model

- `driver`: Categorical driver identifier (encoded).
- `lap_number`: Lap index in race progression.
- `tire_compound`: Encoded tire compound category.
- `stint_number`: Stint index for strategy context.
- `tire_age`: Laps completed on the current tire set.

Target variable:

- `LapTimeSeconds`: Lap time in seconds.

## Model and Evaluation

- Model: `RandomForestRegressor`
- Train/test split: 80/20 (`random_state=42`)
- Metrics:
	- Mean Absolute Error (MAE)
	- R-squared (R2)

After training, feature importance values are displayed to highlight the strongest predictors of lap time.

## Installation

### 1. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## Usage

Run the full pipeline:

```powershell
python main.py
```

Expected console output includes:

- Model performance summary (MAE, R2)
- Ranked feature importance table
- A short insight statement for the top predictors

## Data Notes

- FastF1 cache is enabled in `src/data_loader.py` and points to `data/`.
- Cached session files are stored locally in this project folder.
- The current pipeline loads:
	- Year: `2023`
	- Grand Prix: `Bahrain`
	- Session type: `R` (Race)

You can adapt these values in `main.py` (or extend it with CLI arguments) to train on other races.

## Assumptions and Limitations

- This is a baseline model focused on a single race session.
- Categorical features are label-encoded, which may not be optimal for all models.
- No hyperparameter tuning or cross-validation is included yet.
- Weather, traffic, safety car phases, and richer telemetry channels are not yet modeled.

## Suggested Next Improvements

- Add command-line arguments for year, GP, and session type.
- Add model persistence (`joblib`) and prediction scripts.
- Add cross-validation and hyperparameter search.
- Incorporate weather and track status features.
- Add unit tests for data loading and feature engineering.

## Requirements

Core packages include:

- `fastf1`
- `pandas`
- `scikit-learn`
- `numpy`
- `matplotlib` / `seaborn`

See `requirements.txt` for the full pinned list.

## License

No license file is currently defined for this repository.

