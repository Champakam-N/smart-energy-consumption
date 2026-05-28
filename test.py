# =========================================================
# SMART ENERGY CONSUMPTION ANALYZER
# FINAL UPDATED TESTING CODE
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

# =========================================================
# LOAD TRAINED MODEL
# =========================================================

print("\nLOADING TRAINED MODEL...\n")

model = joblib.load(
    "energy_xgboost_model.pkl"
)

print("MODEL LOADED SUCCESSFULLY\n")

# =========================================================
# LOAD PREPROCESSED DATASET
# =========================================================

print("LOADING PREPROCESSED DATASET...\n")

data = pd.read_csv(
    "processed_energy_dataset.csv"
)

print("DATASET LOADED SUCCESSFULLY\n")

print("DATASET SHAPE :", data.shape)

# =========================================================
# FEATURES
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

# =========================================================
# CREATE RESULTS FOLDER
# =========================================================

if not os.path.exists("results"):

    os.makedirs("results")

# =========================================================
# DISPLAY RESULTS
# =========================================================

def display_results(
    predicted_energy,
    input_data,
    actual_energy=None,
    row_number=None
):

    bill = predicted_energy * 8

    # =====================================================
    # USAGE LEVEL
    # =====================================================

    if predicted_energy > 75:

        usage = "VERY HIGH"

        wastage = (
            "High Energy Wastage Detected"
        )

    elif predicted_energy > 55:

        usage = "MODERATE"

        wastage = (
            "Moderate Energy Usage"
        )

    else:

        usage = "LOW"

        wastage = (
            "Energy Usage is Efficient"
        )

    # =====================================================
    # OPTIMIZATION
    # =====================================================

    suggestions = ""

    if input_data['lights'].values[0] > 50:

        suggestions += (
            "- Reduce unnecessary lighting usage\n"
        )

    if input_data['peak_hour'].values[0] == 1:

        suggestions += (
            "- Reduce appliance usage during peak hours\n"
        )

    if input_data['T_out'].values[0] > 28:

        suggestions += (
            "- Optimize cooling appliance usage\n"
        )

    if input_data['RH_out'].values[0] > 60:

        suggestions += (
            "- Reduce humidity-based cooling load\n"
        )

    if input_data['Windspeed'].values[0] < 3:

        suggestions += (
            "- Improve room ventilation\n"
        )

    if predicted_energy > 75:

        suggestions += (
            "- Turn OFF unused electrical devices\n"
        )

    if suggestions == "":

        suggestions = (
            "Energy usage is already optimized"
        )

    # =====================================================
    # DISPLAY OUTPUT
    # =====================================================

    print("\n========================================")

    print("SMART ENERGY ANALYSIS")

    print("========================================")

    print(
        f"\nPredicted Energy : "
        f"{round(predicted_energy,2)}"
    )

    print(
        f"\nElectricity Usage Level : "
        f"{usage}"
    )

    print("\n========================================")

    print("PREDICTED ELECTRICITY BILL")

    print("========================================")

    print(
        f"\nEstimated Bill : ₹ "
        f"{round(bill,2)}"
    )

    print("\n========================================")

    print("ENERGY WASTAGE ANALYSIS")

    print("========================================")

    print(f"\n{wastage}")

    print("\n========================================")

    print("OPTIMIZATION SUGGESTIONS")

    print("========================================")

    print(f"\n{suggestions}")

    # =====================================================
    # ACTUAL VS PREDICTED
    # =====================================================

    if actual_energy is not None:

        print("\n========================================")

        print("ACTUAL VS PREDICTED")

        print("========================================")

        print(
            f"\nProcessed Dataset Row : "
            f"{row_number}"
        )

        print(
            f"\nActual Energy : "
            f"{round(actual_energy,2)}"
        )

        print(
            f"\nPredicted Energy : "
            f"{round(predicted_energy,2)}"
        )

# =========================================================
# SHOW GRAPHS
# =========================================================

def show_graphs(
    actual=None,
    predicted=None
):

    # =====================================================
    # ENERGY TREND
    # =====================================================

    plt.figure(figsize=(10,5))

    plt.plot(
        data['Appliances'][:300]
    )

    plt.title(
        "Energy Consumption Trend"
    )

    plt.xlabel("Samples")

    plt.ylabel("Energy")

    plt.grid(True)

    plt.savefig(
        "results/energy_trend.png"
    )

    plt.show()

    # =====================================================
    # ACTUAL VS PREDICTED
    # =====================================================

    if actual is not None and predicted is not None:

        plt.figure(figsize=(10,5))

        plt.plot(
            actual[:100],
            label="Actual"
        )

        plt.plot(
            predicted[:100],
            label="Predicted"
        )

        plt.title(
            "Actual vs Predicted Energy"
        )

        plt.xlabel("Samples")

        plt.ylabel("Energy")

        plt.legend()

        plt.grid(True)

        plt.savefig(
            "results/actual_vs_predicted.png"
        )

        plt.show()

# =========================================================
# DATASET TESTING
# =========================================================

def dataset_testing():

    print("\nDATASET TESTING SELECTED\n")

    row_number = int(
        input(
            "Enter Processed Dataset Row Number : "
        )
    )

    # =====================================================
    # CHECK VALID RANGE
    # =====================================================

    if row_number < 0 or row_number >= len(data):

        print(
            "\nINVALID ROW NUMBER"
        )

        return

    # =====================================================
    # SELECT TEST ROW
    # =====================================================

    test_row = data.iloc[[row_number]]

    # =====================================================
    # SHOW DATASET VALUES
    # =====================================================

    print("\n========================================")

    print("DATASET COLUMN CHECK")

    print("========================================")

    print(
        f"\nAppliances Value : "
        f"{test_row['Appliances'].values[0]}"
    )

    print(
        f"\nLights Value : "
        f"{test_row['lights'].values[0]}"
    )

    print(
        f"\nTemperature Value : "
        f"{test_row['T_out'].values[0]}"
    )

    print(
        f"\nHumidity Value : "
        f"{test_row['RH_out'].values[0]}"
    )

    print(
        f"\nWindspeed Value : "
        f"{test_row['Windspeed'].values[0]}"
    )

    # =====================================================
    # MODEL INPUT
    # =====================================================

    test_input = test_row[features]

    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    prediction_log = model.predict(
        test_input
    )

    prediction = np.expm1(
        prediction_log
    )

    predicted_energy = prediction[0]

    actual_energy = (
        test_row['Appliances']
        .values[0]
    )

    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    display_results(
        predicted_energy,
        test_input,
        actual_energy,
        row_number
    )

    # =====================================================
    # CREATE GRAPH VALUES
    # =====================================================

    actual_values = (
        data['Appliances']
        .values[:100]
    )

    predicted_values = []

    for i in range(100):

        row = data.iloc[[i]]

        row_input = row[features]

        pred_log = model.predict(
            row_input
        )

        pred = np.expm1(
            pred_log
        )

        predicted_values.append(
            pred[0]
        )

    # =====================================================
    # SHOW GRAPHS
    # =====================================================

    show_graphs(
        actual_values,
        predicted_values
    )

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    print("\n========================================")

    print("SMART ENERGY CONSUMPTION ANALYZER")

    print("========================================")

    print("\n1. DATASET TESTING")

    print("2. EXIT")

    try:

        choice = int(
            input(
                "\nEnter Your Choice : "
            )
        )

    except:

        print("\nINVALID INPUT")

        continue

    # =====================================================
    # DATASET TESTING
    # =====================================================

    if choice == 1:

        dataset_testing()

    # =====================================================
    # EXIT
    # =====================================================

    elif choice == 2:

        print(
            "\nSYSTEM EXITED SUCCESSFULLY"
        )

        break

    else:

        print(
            "\nINVALID CHOICE"
        )

    again = input(

        "\nDo You Want To Test Again? (yes/no) : "

    ).lower()

    if again != "yes":

        print(
            "\nTHANK YOU FOR USING THE SYSTEM"
        )

        break
