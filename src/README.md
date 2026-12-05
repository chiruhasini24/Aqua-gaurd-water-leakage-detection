# AquaGuard – ML-Based Water Leakage Detection

A beginner-friendly software-only academic prototype that classifies pipeline readings as
**Normal** or **Potential leakage** using a Random Forest machine-learning model.

## Project contents

```text
AquaGuard_ML_Project/
├── app.py
├── requirements.txt
├── run_windows.bat
├── README.md
├── data/
│   ├── water_leakage_synthetic.csv
│   └── sample_unlabelled_readings.csv
├── src/
│   └── train_model.py
├── models/       # trained model is created here
└── outputs/      # evaluation metrics are created here
```

## Important data note

The included dataset is **synthetic/computer-generated**, not collected from real water pipelines.
It is supplied so you can run and demonstrate the full ML workflow immediately. Do not claim
that its performance proves real-world accuracy. For a deployable system, collect labelled
readings from real pipelines and validate the model under varied conditions.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open the extracted `AquaGuard_ML_Project` folder in VS Code.
4. Open the VS Code terminal in that folder.
5. Run these commands:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py
```

6. Streamlit will print a local address (usually `http://localhost:8501`). Open it in your browser.

You can also double-click `run_windows.bat` on Windows. The first installation may take a few minutes.

## Run on macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py
```

## Dataset columns

| Column | Meaning |
|---|---|
| `flow_rate_lpm` | Current flow rate (litres/minute) |
| `pressure_bar` | Pipeline pressure (bar) |
| `previous_flow_rate_lpm` | Previous flow reading (litres/minute) |
| `usage_duration_min` | Duration of observed usage interval (minutes) |
| `hour` | Hour of day (0–23) |
| `day_of_week` | Day number (0 Monday to 6 Sunday) |
| `leakage` | Target label: 0 = normal, 1 = potential leakage |

`sample_unlabelled_readings.csv` contains the six input features without the target column.
Use it in the app's **Upload CSV** tab to generate predictions.

## Model and evaluation

`src/train_model.py`:
- Loads the labelled dataset.
- Splits it into training and test sets (80/20).
- Trains a Random Forest classifier.
- Reports accuracy, ROC-AUC, confusion matrix and classification report.
- Saves the model to `models/leakage_model.joblib`.
- Saves evaluation results to `outputs/evaluation_metrics.json`.

## Suggested project workflow for your report/viva

1. Define the problem: unnoticed leaks waste water and can damage infrastructure.
2. Explain the data: six input features and one labelled target.
3. Explain preprocessing: validate numeric columns and split data into training/testing sets.
4. Explain the algorithm: Random Forest combines multiple decision trees.
5. Explain evaluation: accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix.
6. Demonstrate: enter a reading or upload a CSV and show predictions.
7. Discuss limitations and future work: real labelled sensor data, leak severity/location estimation,
   time-series monitoring, and field validation.

## Limitations

- Software-only: no physical sensors or live pipeline connection.
- Synthetic data: demonstration only.
- A model score is not proof that a physical leak exists.
- The model does not identify the exact location or severity of a leak.
- Thresholds and performance must be revalidated with representative real-world data.
