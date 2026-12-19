# 10-Year CHD Risk Prediction

Classification project (Framingham-style data, `train.csv`) with a full ML notebook and a Streamlit app.

## Run
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py          # opens http://localhost:8501
```
To regenerate everything (about 2 minutes): open `CHD_Risk_Prediction_Project.ipynb` and *Run All*.
It rewrites `models/chd_model.joblib`, which the app loads (the app never trains).

## Files
| File | Purpose |
|---|---|
| `CHD_Risk_Prediction_Project.ipynb` | Whole project, sections 1-8 (problem → cleaning → EDA → preprocessing → training → evaluation → XAI → save) |
| `app.py` | Streamlit app: risk gauge, SHAP explanation, what-if explorer, model-performance dashboard |
| `models/chd_model.joblib` | Calibrated scikit-learn pipeline + metadata |
| `train.csv` | Dataset |

## Final model
Logistic Regression (C = 0.01) in a leak-free pipeline, sigmoid-calibrated, threshold 0.14.
CV ROC-AUC 0.726 | holdout ROC-AUC 0.714 (95% CI 0.66-0.77) | recall 0.67 | precision 0.26 | Brier 0.118 (base rate 0.128).

Educational use only - not a medical diagnosis.
