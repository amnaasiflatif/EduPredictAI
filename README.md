# EduPredict AI - Student Success & Early Alert Portal

Predicts which university students are at risk of dropping out and recommends
interventions, using Pakistani grading (4.0 GPA, CGPA probation rules, 75 %
attendance rule) and Pakistani university processes.

## Run order (from the project folder)

```
pip install -r requirements.txt
python -m src.inspect_data        # audit both raw datasets
python -m src.preprocessing       # integrate Portuguese + Pakistani data, split
python -m src.train               # tune and train all models (5-10 min)
python -m src.evaluate            # ROC / confusion / calibration figures
python -m src.explainability      # feature importance
streamlit run app/app.py
```

`python -m src.train --fast` runs a quick smoke test.
Delete the old files in `models/` and `data/processed/` (*.joblib) first.

## Data sources
| Source | Role |
|---|---|
| UCI Student Dropout (id 697), Portugal | Rich semester-level records; the learnable signal |
| `data/raw/pakistan_candidate.xlsx` | Pakistani profile data; included with a small weight, used for cohort analytics |
| `data/raw/university_records.csv` (optional) | Your own real records; retrain to learn directly from them |

## Important
The Pakistani file's outcomes are statistically unrelated to its features
(Pakistan-only model ROC-AUC about 0.50, see `reports/data_source_ablation.csv`).
Prediction patterns therefore come mainly from the Portuguese data, expressed in
Pakistani terms. Add real local records for validated Pakistani predictions.
