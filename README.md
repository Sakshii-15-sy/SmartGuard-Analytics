# 🏭 SmartGuard Analytics
### Real-Time Industrial Predictive Maintenance Dashboard

> Manufacturing plants lose lakhs per hour when machines fail without warning. 
> SmartGuard Analytics solves this by continuously scoring machine health (0-100%) 
> using live sensor data and machine learning — with real-time alerts and actionable maintenance recommendations.

---

## 🎯 Problem
Most manufacturing plants still rely on:
- **Reactive maintenance** — fix it after it breaks
- **Schedule-based maintenance** — service every 30 days regardless of condition

Both approaches waste resources and leave room for dangerous, costly surprises.

---

## 💡 Solution
SmartGuard Analytics is an end-to-end predictive maintenance pipeline that:
- Continuously monitors 5 industrial sensors in real time
- Scores machine health from 0–100% using a trained XGBoost model
- Alerts engineers with 4 status levels before failure occurs
- Provides specific, actionable maintenance recommendations

---

## 🚀 Live Dashboard
![Status](https://img.shields.io/badge/Status-Live-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-red)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Overall Accuracy | 97% |
| Failure Recall | 81% |
| Failure Precision | 53% |
| Model | XGBoost (threshold tuned to 0.3) |
| Dataset Size | 10,000 readings |

> **Why Recall over Accuracy?** In predictive maintenance, missing a real failure (false negative) 
> costs 18+ hours of downtime. A false alarm costs one inspection visit. 
> The business cost is asymmetric — so we optimize for Recall.

---

## 🔧 Features

- ✅ Real-time machine health score (0–100%) with speedometer gauge
- ✅ 4-level status system — Good / Watch / Maintenance Required / Critical
- ✅ Live sensor readings updating every few seconds
- ✅ Trend charts for last 30 sensor readings
- ✅ Actionable recommendations per status level
- ✅ Simulate different machine conditions (Healthy → Critical)

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data Processing | Python, Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, Imbalanced-learn |
| Visualization | Plotly, Seaborn, Matplotlib |
| Dashboard | Streamlit |
| Dataset | UCI AI4I 2020 Predictive Maintenance |

---

## 📁 Project Structure
```
smartguard-analytics/
│
├── app.py              # Streamlit real-time dashboard
├── eda.ipynb           # Exploratory Data Analysis notebook
├── ai4i2020.csv        # UCI AI4I 2020 dataset
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## ⚙️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Sakshii-15-sy/smartguard-analytics.git
cd smartguard-analytics
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the dashboard**
```bash
python -m streamlit run app.py
```


## 📈 EDA Highlights

- Dataset has **96% normal / 4% failure** — severe class imbalance handled with SMOTE
- **Tool Wear** and **Torque** are the strongest predictors of failure
- **Heat Dissipation Failure (HDF)** and **Power Failure (PWF)** are the most common failure modes
- 3 custom features engineered: `Temp_diff`, `Torque_speed_ratio`, `Wear_torque`

---

## 👩‍💻 Author

**Sakshi** — ECE Student  
[GitHub](https://github.com/Sakshii-15-sy) • [LinkedIn](#) 

---

## 📄 License
This project is open source and available under the [MIT License](LICENSE).
