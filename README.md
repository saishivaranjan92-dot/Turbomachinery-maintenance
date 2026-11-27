# Turbomachinery Predictive Maintenance & Operational Decision System

https://turbomachinery-maintenance.streamlit.app/

An end-to-end predictive maintenance and prescriptive dispatch application built on 100,000 industrial turbomachinery telemetry records. Rather than optimizing for misleading lab accuracy, this project focuses on data integrity, asymmetric financial cost minimization, and actionable maintenance work orders deployed via Streamlit.

Problem & Data Integrity Audit
Industrial machinery operates normally roughly 80% of the time, creating an 80/20 class imbalance where naive accuracy hides missed breakdowns. Before modeling, a first-principles audit of all telemetry features uncovered and eliminated three post-event target-leaking columns (`failure_type`, `machine_status`, `anomaly_flag`) along with derived upstream scores. Lag-1 autocorrelation and sensor-to-sensor correlations were verified to be near zero, justifying a leakage-free `scikit-learn` `Pipeline` using stratified 80/20 splitting and train-only Mean/Median imputation across five physical sensors (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`).

 Cost-Sensitive Modeling & Financial Impact
A depth-constrained Random Forest classifier (`max_depth=4`) was trained to prevent overfitting and evaluated using PR-AUC alongside an asymmetric plant cost matrix: **$10,000 per missed breakdown (FN)** versus **$500 per false-alarm inspection (FP)**.

* Do-Nothing Baseline Loss (20K Test Set): $39.85M (3,985 missed failures)
* Deployed Model (`0.50` Threshold): $22.04M total loss, capturing $17.81M in net savings.
* Operational Precision:** **99.9% precision** (1,781 caught failures and only 1 false alarm across 1,782 dispatches), preventing technician alert fatigue

Prescriptive Dispatch & Predictive Ceiling
Alerts are translated into targeted crew work orders based on physical sensor walls (`temperature >= 90` or `vibration >= 80`):
* Heat Exchanger & Lubrication Crew for thermal overheating (~75% of dispatches)
* Bearing & Dynamic Balance Team** for excessive vibration (~23% of dispatches)
* Multi-Discipline Emergency Crew for simultaneous thermal and vibration spikes

Target-split EDA and asset/time checks further proved that failures inside normal sensor bounds represent irreducible noise in the existing five sensors—demonstrating that capturing the remaining risk requires new hardware sensors rather than heavier algorithms.

Tech Stack & Quick Start
Tools:Python, scikit-learn, Pandas, Joblib, Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
