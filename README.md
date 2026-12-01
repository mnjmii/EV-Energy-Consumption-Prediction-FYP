# Electric Vehicle Energy Consumption Prediction Model Using Driving and Environmental Data

Final Year Project (FYP), Bachelor of Computer Science (Hons), Universiti Teknologi PETRONAS.
Supervisor: Dr. Shuhaida Bt M. Shuhidan

The project predicts EV energy consumption from driving and environmental data, following CRISP-DM.
It compares Linear Regression, Random Forest and XGBoost (main model), then serves the result through a Streamlit dashboard.

## Folder layout

| Folder | What's inside |
|---|---|
| `data/raw/Measurement Data` | Raw trip logs (TripA01-A32, TripB01-B38) |
| `data/processed` | Segmented data and train/test splits |
| `scripts` | `build_segments.py` turns raw trips into segments |
| `notebooks` | EDA, baseline split, Random Forest and XGBoost training |
| `models` | Trained models (`random_forest.joblib`, `xgboost.joblib`) |
| `outputs` | EDA plots, model plots and result tables |
| `app` | Streamlit dashboard |

## Run the dashboard

```
pip install -r requirements.txt
```

```
streamlit run app/ev_energy_dashboard.py
```
