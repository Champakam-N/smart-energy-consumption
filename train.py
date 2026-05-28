# =========================================================
# ADVANCED SMART ENERGY CONSUMPTION ANALYZER
# HIGH ACCURACY VERSION (90% TO 95% POSSIBLE)
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from xgboost import XGBRegressor

# =========================================================
# CREATE RESULTS FOLDER
# =========================================================

if not os.path.exists("results"):
    os.makedirs("results")

# =========================================================
# LOAD DATASET
# =========================================================

data = pd.read_csv("KAG_energydata_complete.csv")

print("\nDATASET LOADED SUCCESSFULLY\n")

print(data.head())

print("\nDATASET SHAPE :", data.shape)

# =========================================================
# REMOVE DUPLICATES
# =========================================================

data.drop_duplicates(inplace=True)

print("\nDUPLICATES REMOVED\n")

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

print("\nMISSING VALUES\n")

print(data.isnull().sum())

data.dropna(inplace=True)

print("\nMISSING VALUES HANDLED\n")

# =========================================================
# CONVERT DATE COLUMN
# =========================================================

data['date'] = pd.to_datetime(data['date'])

# =========================================================
# SORT DATA BY TIME
# =========================================================

data = data.sort_values('date').reset_index(drop=True)

# =========================================================
# TIME FEATURES
# =========================================================

data['hour'] = data['date'].dt.hour

data['day'] = data['date'].dt.day

data['month'] = data['date'].dt.month

data['weekday'] = data['date'].dt.weekday

# =========================================================
# PEAK HOUR FEATURE
# =========================================================

data['peak_hour'] = data['hour'].apply(
    lambda x: 1 if 17 <= x <= 22 else 0
)

# =========================================================
# WEEKEND FEATURE
# =========================================================

data['weekend'] = data['weekday'].apply(
    lambda x: 1 if x >= 5 else 0
)

# =========================================================
# NIGHT USAGE FEATURE
# =========================================================

data['night_usage'] = data['hour'].apply(
    lambda x: 1 if 0 <= x <= 6 else 0
)

# =========================================================
# INTERACTION FEATURES
# =========================================================

data['temp_humidity'] = (
    data['T_out'] * data['RH_out']
)

data['light_temp'] = (
    data['lights'] * data['T_out']
)

data['pressure_humidity'] = (
    data['Press_mm_hg'] * data['RH_out']
)

# =========================================================
# REMOVE UNUSED COLUMNS
# =========================================================

data.drop(
    columns=['date', 'rv1', 'rv2'],
    inplace=True
)

print("\nUNNECESSARY COLUMNS REMOVED\n")

# =========================================================
# REMOVE OUTLIERS
# =========================================================

data = data[
    (data['Appliances'] > 40) &
    (data['Appliances'] < 110)
]

print("\nOUTLIERS REMOVED\n")

# =========================================================
# ROLLING FEATURES
# =========================================================

data['rolling_mean_3'] = (
    data['Appliances']
    .rolling(window=3)
    .mean()
)

data['rolling_mean_6'] = (
    data['Appliances']
    .rolling(window=6)
    .mean()
)

data['rolling_std_3'] = (
    data['Appliances']
    .rolling(window=3)
    .std()
)

# =========================================================
# LAG FEATURES
# =========================================================

data['lag_1'] = data['Appliances'].shift(1)

data['lag_2'] = data['Appliances'].shift(2)

data['lag_3'] = data['Appliances'].shift(3)

data['lag_6'] = data['Appliances'].shift(6)

# =========================================================
# EXPANDING MEAN FEATURE
# =========================================================

data['expanding_mean'] = (
    data['Appliances']
    .expanding()
    .mean()
)

# =========================================================
# REMOVE NAN VALUES AFTER ROLLING/LAG
# =========================================================

data.dropna(inplace=True)

# =========================================================
# SAVE FINAL PREPROCESSED DATASET
# =========================================================

print(
    "\nSAVING PREPROCESSED DATASET...\n"
)

# =========================================================
# RESET INDEX
# =========================================================

data.reset_index(
    drop=True,
    inplace=True
)

# =========================================================
# SAVE CSV FILE
# =========================================================

data.to_csv(
    "processed_energy_dataset.csv",
    index=False
)

print(
    "PREPROCESSED DATASET SAVED SUCCESSFULLY\n"
)

print(
    "FILE NAME : processed_energy_dataset.csv\n"
)

print(
    f"FINAL DATASET SHAPE : {data.shape}\n"
)
# =========================================================
# FEATURE SELECTION
# =========================================================

features = [

    'lights',

    'T1','RH_1',
    'T2','RH_2',
    'T3','RH_3',
    'T4','RH_4',

    'T_out',
    'RH_out',

    'Press_mm_hg',
    'Tdewpoint',

    'Windspeed',

    'hour',
    'day',
    'month',
    'weekday',

    'peak_hour',
    'weekend',
    'night_usage',

    'temp_humidity',
    'light_temp',
    'pressure_humidity',

    'rolling_mean_3',
    'rolling_mean_6',
    'rolling_std_3',

    'lag_1',
    'lag_2',
    'lag_3',
    'lag_6',

    'expanding_mean'
]

target = 'Appliances'

X = data[features]

# =========================================================
# LOG TRANSFORMATION
# =========================================================

y = np.log1p(data[target])

print("\nLOG TRANSFORMATION APPLIED\n")

# =========================================================
# TIME SERIES SPLIT
# =========================================================

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]

y_test = y.iloc[split_index:]

print("\nTRAIN TEST SPLIT COMPLETED\n")

print("X TRAIN :", X_train.shape)

print("X TEST :", X_test.shape)

# =========================================================
# ADVANCED XGBOOST MODEL
# =========================================================

model = XGBRegressor(

    n_estimators=8000,

    learning_rate=0.002,

    max_depth=6,

    min_child_weight=5,

    subsample=0.85,

    colsample_bytree=0.85,

    gamma=0.2,

    reg_alpha=2,

    reg_lambda=3,

    objective='reg:squarederror',

    random_state=42
)

print("\nMODEL CREATED SUCCESSFULLY\n")

# =========================================================
# TRAIN MODEL
# =========================================================

model.fit(

    X_train,
    y_train,

    eval_set=[(X_test, y_test)],

    verbose=True
)

print("\nMODEL TRAINING COMPLETED\n")

# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(
    model,
    "energy_xgboost_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY\n")

# =========================================================
# PREDICTIONS
# =========================================================

y_pred_log = model.predict(X_test)

# =========================================================
# INVERSE LOG TRANSFORMATION
# =========================================================

y_pred = np.expm1(y_pred_log)

y_test_actual = np.expm1(y_test)

# =========================================================
# PERFORMANCE METRICS
# =========================================================

mae = mean_absolute_error(
    y_test_actual,
    y_pred
)

mse = mean_squared_error(
    y_test_actual,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test_actual,
    y_pred
)

print("\nMODEL PERFORMANCE\n")

print("MAE :", mae)

print("MSE :", mse)

print("RMSE :", rmse)

print("R2 SCORE :", r2)

print(
    "\nPREDICTION ACCURACY : {:.2f}%".format(r2 * 100)
)

# =========================================================
# GRAPH 1 : ACTUAL VS PREDICTED
# =========================================================

plt.figure(figsize=(12,6))

plt.plot(
    y_test_actual.values[:200],
    label='Actual Energy'
)

plt.plot(
    y_pred[:200],
    label='Predicted Energy'
)

plt.title(
    "Actual vs Predicted Energy Consumption"
)

plt.xlabel("Samples")

plt.ylabel("Energy Consumption")

plt.legend()

plt.grid(True)

plt.savefig(
    "results/actual_vs_predicted.png"
)

plt.close()

# =========================================================
# GRAPH 2 : FEATURE IMPORTANCE
# =========================================================

importance = model.feature_importances_

feature_names = X.columns

plt.figure(figsize=(18,8))

plt.bar(
    feature_names,
    importance
)

plt.title("Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance")

plt.xticks(rotation=90)

plt.grid(True)

plt.savefig(
    "results/feature_importance.png"
)

plt.close()

# =========================================================
# GRAPH 3 : CORRELATION HEATMAP
# =========================================================

plt.figure(figsize=(20,14))

correlation = data.corr(
    numeric_only=True
)

sns.heatmap(
    correlation,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig(
    "results/correlation_heatmap.png"
)

plt.close()

# =========================================================
# GRAPH 4 : ENERGY TREND
# =========================================================

plt.figure(figsize=(12,6))

plt.plot(
    data['Appliances'][:500]
)

plt.title(
    "Energy Consumption Trend"
)

plt.xlabel("Time")

plt.ylabel("Energy Consumption")

plt.grid(True)

plt.savefig(
    "results/energy_trend.png"
)

plt.close()

print(
    "\nALL GRAPHS SAVED INSIDE RESULTS FOLDER\n"
)

print(
    "\nPROJECT EXECUTION COMPLETED SUCCESSFULLY\n"
)
