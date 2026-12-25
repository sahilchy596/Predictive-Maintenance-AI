# Predictive Maintenance AI

![CI](https://github.com/sujal123-web/predictive-maintenance-ai/actions/workflows/ci.yml/badge.svg)

Predicts whether an industrial machine is likely to fail from its sensor readings, so maintenance can be scheduled before a breakdown. Includes a training pipeline, REST API, interactive dashboard, tests, Docker and CI.

## Results
Held-out test set (2,000 rows, 68 failures), random forest:

| Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| 0.96 | 0.81 | 0.88 | 0.90 | 0.98 |

Cross-validated PR-AUC on the training set:

| Logistic regression | Gradient boosting | Random forest |
|---|---|---|
| 0.46 | 0.88 | **0.90** |

![Confusion matrix](reports/confusion_matrix.png)
![Precision-recall curve](reports/precision_recall.png)
![Feature importance](reports/feature_importance.png)

## Design decisions
- **Imbalanced data:** only 3.4% of rows are failures, so models are compared by PR-AUC, not accuracy.
- **No target leakage:** the failure-mode flags (TWF, HDF, PWF, OSF, RNF) are excluded.
- **Physics-based features:** temperature difference, mechanical power and tool strain.
- **Threshold tuning:** chosen to maximise F1 on out-of-fold training predictions.

## Quick start
Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pm.train               # creates models/model.joblib and reports/
streamlit run app/dashboard.py   # dashboard
uvicorn api.main:app --reload    # API docs at http://127.0.0.1:8000/docs
pytest -q                        # run after training
```

Docker (API): `docker build -t pm-ai . && docker run -p 8000:8000 pm-ai`

## API example
`POST /predict`
```json
{"type": "L", "air_temp_k": 300, "process_temp_k": 310,
 "speed_rpm": 1300, "torque_nm": 70, "tool_wear_min": 220}
```

## Structure
```
src/pm/   feature engineering, training, inference
api/      FastAPI service
app/      Streamlit dashboard
tests/    pytest suite
data/     dataset and attribution
reports/  metrics and plots
```

## Limitations
- The dataset is synthetic; real machines would need retraining and validation.
- Each reading is scored independently, with no time-series forecasting.
- The risk score is not a calibrated probability.

## License
Code: MIT. Dataset: AI4I 2020, CC BY 4.0 (see `data/README.md`).
