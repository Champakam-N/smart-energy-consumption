from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import pandas as pd
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO
from groq import Groq
from dotenv import load_dotenv
load_dotenv()
# ==========================================================
# APP CONFIG
# ==========================================================
app = Flask(__name__)
app.secret_key = "1234edvbnyg56y"
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
# ==========================================================
# LOAD MODEL & DATASET
# ==========================================================

model = joblib.load("energy_xgboost_model.pkl")

data = pd.read_csv("processed_energy_dataset.csv")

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

# ==========================================================
# DATABASE CONNECTION
# ==========================================================

def get_db_connection():

    conn = sqlite3.connect("database.db")

    conn.row_factory = sqlite3.Row

    return conn

# ==========================================================
# CREATE USERS TABLE
# ==========================================================

def create_table():

    conn = sqlite3.connect("database.db")

    conn.execute("""

        CREATE TABLE IF NOT EXISTS users(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            phone TEXT NOT NULL,

            password TEXT NOT NULL

        )

    """)

    conn.commit()

    conn.close()


create_table()
# ==========================================================
# ROUTES
# ==========================================================
@app.route("/")
def index():
    return render_template("index.html")

# ==========================================================
# LOGIN
# ==========================================================
@app.route("/login", methods=["GET", "POST"])
def login():
    # If a user is already authenticated, pass them directly to predictions
    if "user_id" in session:
        return redirect(url_for("prediction"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            flash("Login Successful!", "success")
            return redirect(url_for("prediction"))
        else:
            flash("Invalid Email or Password", "danger")

    return render_template("login.html")

# ==========================================================
# REGISTER
# ==========================================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]
        password = generate_password_hash(request.form["password"])

        conn = get_db_connection()
        try:
            conn.execute(
                "INSERT INTO users(name,email,phone,password) VALUES (?,?,?,?)",
                (name, email, phone, password)
            )
            conn.commit()
            flash("Registration Successful! Please Login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email Already Exists!", "danger")
        finally:
            conn.close()

    return render_template("register.html")
# ==========================================================
# PREDICTION
# ==========================================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    if "user_id" not in session:

        return redirect(url_for("login"))

    result = None

    graph = None
    graph1 = None
    graph2 = None
    graph3 = None
    graph4 = None

    if request.method == "POST":
        print("BUTTON CLICKED")

        try:
            row_number = int(request.form["row_number"])
        except:
            flash("Enter valid row number", "danger")
            return redirect(url_for("prediction"))

        if row_number < 0 or row_number >= len(data):

            flash("Invalid Row Number", "danger")

            return redirect(url_for("prediction"))

        # ==========================================
        # SELECT ROW
        # ==========================================

        test_row = data.iloc[[row_number]]

        test_input = test_row[features]

        # ==========================================
        # PREDICTION
        # ==========================================

        prediction_log = model.predict(test_input)

        prediction = np.expm1(prediction_log)

        predicted_energy = round(prediction[0], 2)

        actual_energy = round(
            test_row['Appliances'].values[0],
            2
        )

        bill = round(predicted_energy * 8, 2)
        # ==========================================
# AI ENERGY OPTIMIZER
# ==========================================
        prompt = f"""
        You are an AI Smart Energy Optimization Assistant.

        Analyze the following smart home energy data and generate:

        1. Energy Usage Status
        2. Wastage Analysis
        3. Optimization Recommendations
        4. Estimated Energy Savings

        Make the response:
        - professional
        - modern
        - user friendly
        - attractive
        - concise

        Use emojis and headings.

        Energy Details:
        Predicted Energy: {predicted_energy}
        Actual Energy: {actual_energy}
        Lights: {test_input['lights'].values[0]}
        Outdoor Temperature: {test_input['T_out'].values[0]}
        Humidity: {test_input['RH_out'].values[0]}
        Wind Speed: {test_input['Windspeed'].values[0]}
        Peak Hour: {test_input['peak_hour'].values[0]}
        """

        response = client.chat.completions.create(

            model="llama-3.3-70b-versatile",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.7,

            max_tokens=300
        )

        ai_result = response.choices[0].message.content

        # ==========================================
        # USAGE LEVEL
        # ==========================================

        if predicted_energy > 75:

            usage = "VERY HIGH"

            wastage = "High Energy Wastage Detected"

        elif predicted_energy > 55:

            usage = "MODERATE"

            wastage = "Moderate Energy Usage"

        else:

            usage = "LOW"

            wastage = "Energy Usage is Efficient"

      
        # ==========================================
        # GRAPH 1
        # ENERGY TREND
        # ==========================================

        plt.figure(figsize=(8,4))

        plt.plot(data['Appliances'][:100])

        plt.title("Energy Consumption Trend")

        plt.xlabel("Samples")

        plt.ylabel("Energy")

        img1 = BytesIO()

        plt.savefig(img1, format='png')

        img1.seek(0)

        graph1 = base64.b64encode(
            img1.getvalue()
        ).decode()

        plt.close()

        # ==========================================
        # GRAPH 2
        # ACTUAL VS PREDICTED
        # ==========================================

        actual_values = data['Appliances'].values[:100]

        predicted_values = []

        for i in range(100):

            row = data.iloc[[i]]

            row_input = row[features]

            pred_log = model.predict(row_input)

            pred = np.expm1(pred_log)

            predicted_values.append(pred[0])

        plt.figure(figsize=(8,4))

        plt.plot(
            actual_values,
            label="Actual"
        )

        plt.plot(
            predicted_values,
            label="Predicted"
        )

        plt.title("Actual vs Predicted Energy")

        plt.xlabel("Samples")

        plt.ylabel("Energy")

        plt.legend()

        img2 = BytesIO()

        plt.savefig(img2, format='png')

        img2.seek(0)

        graph2 = base64.b64encode(
            img2.getvalue()
        ).decode()

        plt.close()

        # ==========================================
        # GRAPH 3
        # ENERGY DISTRIBUTION
        # ==========================================

        plt.figure(figsize=(8,4))

        plt.hist(
            data['Appliances'],
            bins=30
        )

        plt.title("Energy Usage Distribution")

        plt.xlabel("Energy")

        plt.ylabel("Frequency")

        img3 = BytesIO()

        plt.savefig(img3, format='png')

        img3.seek(0)

        graph3 = base64.b64encode(
            img3.getvalue()
        ).decode()

        plt.close()

        # ==========================================
        # GRAPH 4
        # CORRELATION HEATMAP
        # ==========================================

        plt.figure(figsize=(10,6))

        corr = data[
            [
                'Appliances',
                'lights',
                'T_out',
                'RH_out',
                'Windspeed'
            ]
        ].corr()

        sns.heatmap(
            corr,
            annot=True
        )

        plt.title("Feature Correlation Heatmap")

        img4 = BytesIO()

        plt.savefig(img4, format='png')

        img4.seek(0)

        graph4 = base64.b64encode(
            img4.getvalue()
        ).decode()

        plt.close()

        # ==========================================
        # FINAL RESULT
        # ==========================================

        result = {

            "predicted_energy": predicted_energy,

            "actual_energy": actual_energy,

            "bill": bill,

            "usage": usage,

            "ai_result": ai_result

            
        }
    
    return render_template(

        "prediction.html",

        result=result,

        graph1=graph1,

        graph2=graph2,

        graph3=graph3,

        graph4=graph4
    )
# ==========================================================
# LOGOUT & ABOUT
# ==========================================================
@app.route("/logout")
def logout():
    session.clear()
    flash("Logged Out Successfully!", "info")
    return redirect(url_for("index"))

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":

    create_table()

    app.run(debug=True)