Machine Learning-Based Remaining Useful Life Estimation for Turbofan Engines
An undergraduate Machine Learning course project focused on predictive maintenance and Remaining Useful Life (RUL) estimation for aircraft turbofan engines using the benchmark NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) Dataset (FD001).

📌 Project Overview & Objective
In aviation and industrial maintenance, unexpected mechanical failures pose severe safety risks and lead to substantial operational downtime. Predictive Maintenance (PdM) aims to monitor asset health through continuous sensor telemetry and estimate the Remaining Useful Life (RUL)—the number of operational flight cycles remaining before the equipment degrades to failure.

Key Objectives:
Ingest and rigorously inspect the NASA C-MAPSS FD001 dataset.
Perform an exploratory data analysis (EDA) to discover sensor degradation signatures, variance characteristics, and lifetime statistics.
Build a leak-free preprocessing and feature engineering pipeline (rolling statistics, difference features, piecewise linear RUL targets).
Train, evaluate, and benchmark regression algorithms:
Linear Regression (Baseline model)
Random Forest Regressor (Non-linear ensemble model)
XGBoost Regressor (High-performance gradient boosted decision trees)
Evaluate performance using industry-standard metrics (MAE, RMSE, and R^2), alongside prognostic criteria.
Deploy an interactive Streamlit dashboard for real-time engine health monitoring.

📊 Dataset Description (NASA C-MAPSS FD001)
The FD001 dataset represents turbofan degradation simulated under standard sea-level operating conditions with a single failure mode (High-Pressure Compressor degradation):

100 Training Engines: Recorded from nominal health condition until functional failure ( RUL=0 ).
100 Test Engines: Operational profiles ending at an arbitrary time cycle prior to failure.
26 Telemetry Channels per Record:
unit_number: Engine identifier (integer ID)
time_cycles: Discrete flight/operating cycle index
operational_setting_1, operational_setting_2, operational_setting_3: Ambient flight conditions
sensor_1 through sensor_21: Thermodynamic and physical sensor readings (temperatures, pressures, rotor speeds, fuel ratios, bleed flows)


⚙️ Core Machine Learning Guidelines
Zero Data Leakage: Train/validation splits are strictly partitioned by unit_number, never by random record shuffling.
Causal Time Constraints: Rolling features are strictly backward-looking (min_periods=1, no future lookahead).
Isolated Preprocessing: Scalers and transformations are fitted exclusively on training units, then applied to validation and test units.
Test Set Isolation: Test set data and ground truth RUL are kept strictly unseen until final evaluation.
No Target Contamination: RUL is strictly treated as the target variable and never as an input feature.
Reproducibility: All stochastic procedures use fixed seed random_state=42.
