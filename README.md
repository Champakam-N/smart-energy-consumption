# AI-Based Smart Energy Consumption Analyzer and Optimization System

## Project Overview

The AI-Based Smart Energy Consumption Analyzer and Optimization System is a machine learning-based web application developed using Flask and XGBoost. The system predicts household energy consumption using smart home sensor data and provides intelligent energy optimization suggestions using Generative AI.

The project helps users analyze electricity usage, detect energy wastage, and improve energy efficiency through AI-generated recommendations.

---

## Features

- User Registration and Login Authentication
- Smart Energy Consumption Prediction
- AI-Based Energy Optimization Suggestions
- Electricity Bill Estimation
- Energy Usage Analysis
- Graphical Visualization of Energy Data
- Correlation Heatmap Generation
- Secure Flask Web Application

---

## Technologies Used

- Python
- Flask
- XGBoost
- Machine Learning
- Groq API
- SQLite Database
- HTML
- CSS
- Bootstrap
- Matplotlib
- Seaborn
- Pandas
- NumPy

---

## Dataset

The system uses a processed smart home energy consumption dataset containing:

- Temperature Data
- Humidity Data
- Lighting Information
- Weather Parameters
- Time-based Features
- Appliance Energy Consumption

---

## Machine Learning Model

The project uses:

- XGBoost Regressor

The trained model predicts appliance energy consumption based on environmental and sensor data.

---

## AI Optimization Module

The system integrates Generative AI using the Groq API to provide:

- Energy Usage Status
- Wastage Detection
- Optimization Recommendations
- Estimated Energy Savings

---

## Graphs Generated

The system generates:

1. Energy Consumption Trend
2. Actual vs Predicted Energy Graph
3. Energy Distribution Histogram
4. Correlation Heatmap

---

## Installation Steps

### Step 1: Clone Repository

git clone https://github.com/yourusername/projectname.git

### Step 2: Move into Project Folder

cd projectname

### Step 3: Install Required Packages

pip install -r requirements.txt

### Step 4: Add Groq API Key

Create a `.env` file and add:

GROQ_API_KEY=your_api_key_here

### Step 5: Run the Application

python app.py

---

## Project Structure

project/
│
├── static/
├── templates/
├── database.db
├── processed_energy_dataset.csv
├── energy_xgboost_model.pkl
├── app.py
├── requirements.txt
├── README.md
└── .env

---

## Output

The system predicts:

- Energy Consumption
- Electricity Bill
- Usage Level
- AI Optimization Suggestions

---

## Conclusion

This project provides an intelligent and efficient solution for monitoring and optimizing household energy consumption using Machine Learning and Generative AI technologies.

---

## Author

Champakam N