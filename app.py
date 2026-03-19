import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import time
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="SmartGuard Analytics",
    page_icon="🏭",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .status-good { background-color: #1a472a; padding: 20px; border-radius: 10px; text-align: center; }
    .status-watch { background-color: #7d6608; padding: 20px; border-radius: 10px; text-align: center; }
    .status-maintenance { background-color: #784212; padding: 20px; border-radius: 10px; text-align: center; }
    .status-critical { background-color: #641e16; padding: 20px; border-radius: 10px; text-align: center; }
    .metric-box { background-color: #1c1c2e; padding: 15px; border-radius: 10px; text-align: center; margin: 5px; }
    </style>
""", unsafe_allow_html=True)

# ── Load & Train Model ────────────────────────────────────
@st.cache_resource
def load_and_train():
    df = pd.read_csv("ai4i2020.csv")
    df_model = df.drop(columns=["UDI", "Product ID"])

    le = LabelEncoder()
    df_model["Type"] = le.fit_transform(df_model["Type"])

    df_model["Temp_diff"] = df_model["Process temperature [K]"] - df_model["Air temperature [K]"]
    df_model["Torque_speed_ratio"] = df_model["Torque [Nm]"] / df_model["Rotational speed [rpm]"]
    df_model["Wear_torque"] = df_model["Tool wear [min]"] * df_model["Torque [Nm]"]

    X = df_model.drop(columns=["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"])
    y = df_model["Machine failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    scaler.transform(X_test)

    model = XGBClassifier(random_state=42, eval_metric="logloss")
    model.fit(X_train_scaled, y_train_bal)

    return model, scaler

model, scaler = load_and_train()

# ── Simulate Sensor Readings ──────────────────────────────
def simulate_sensors(stress_level=0.5):
    """Generate realistic sensor readings based on stress level (0=healthy, 1=critical)"""
    np.random.seed(int(time.time()) % 1000)
    
    air_temp = np.random.normal(298 + stress_level * 5, 0.5)
    process_temp = np.random.normal(308 + stress_level * 8, 0.5)
    rot_speed = np.random.normal(1800 - stress_level * 400, 30)
    torque = np.random.normal(35 + stress_level * 30, 2)
    tool_wear = np.random.normal(80 + stress_level * 150, 5)

    air_temp = np.clip(air_temp, 295, 305)
    process_temp = np.clip(process_temp, 305, 315)
    rot_speed = np.clip(rot_speed, 1168, 2886)
    torque = np.clip(torque, 3.8, 76.6)
    tool_wear = np.clip(tool_wear, 0, 253)

    return air_temp, process_temp, rot_speed, torque, tool_wear

# ── Predict Health Score ──────────────────────────────────
def get_health_score(air_temp, process_temp, rot_speed, torque, tool_wear):
    temp_diff = process_temp - air_temp
    torque_speed_ratio = torque / rot_speed
    wear_torque = tool_wear * torque

    input_data = np.array([[1, air_temp, process_temp,
                             rot_speed, torque, tool_wear,
                             temp_diff, torque_speed_ratio, wear_torque]])
    input_scaled = scaler.transform(input_data)
    failure_prob = model.predict_proba(input_scaled)[0][1]
    health_score = round((1 - failure_prob) * 100, 1)
    return health_score, failure_prob

# ── Status Logic ──────────────────────────────────────────
def get_status(health_score):
    if health_score >= 80:
        return "✅ GOOD", "green", "status-good", [
            "All sensors within normal range.",
            "No maintenance required at this time.",
            "Continue standard monitoring schedule."
        ]
    elif health_score >= 60:
        return "👁️ WATCH", "gold", "status-watch", [
            "Minor anomalies detected in sensor readings.",
            "Schedule an inspection within the next 48 hours.",
            "Monitor torque and tool wear closely."
        ]
    elif health_score >= 35:
        return "🔧 MAINTENANCE REQUIRED", "orange", "status-maintenance", [
            "Significant stress detected across multiple sensors.",
            "Schedule maintenance within 24 hours.",
            "Check tool wear and rotational speed immediately.",
            "Reduce machine load if possible."
        ]
    else:
        return "🚨 CRITICAL", "red", "status-critical", [
            "IMMEDIATE ACTION REQUIRED.",
            "High failure probability detected.",
            "Stop machine operation if safe to do so.",
            "Alert maintenance team immediately.",
            "Do not resume until full inspection is complete."
        ]

# ── Speedometer Gauge ─────────────────────────────────────
def make_gauge(health_score, status_color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=health_score,
        number={"suffix": "%", "font": {"size": 48, "color": "white"}},
        delta={"reference": 80, "increasing": {"color": "green"}, 
               "decreasing": {"color": "red"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 2, "tickcolor": "white",
                     "tickfont": {"color": "white"}},
            "bar": {"color": status_color, "thickness": 0.3},
            "bgcolor": "#1c1c2e",
            "borderwidth": 2,
            "bordercolor": "#444",
            "steps": [
                {"range": [0, 35], "color": "#3d0000"},
                {"range": [35, 60], "color": "#3d1f00"},
                {"range": [60, 80], "color": "#3d3d00"},
                {"range": [80, 100], "color": "#003d00"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 4},
                "thickness": 0.75,
                "value": health_score
            }
        },
        title={"text": "Machine Health Score", 
               "font": {"size": 20, "color": "white"}}
    ))

    fig.update_layout(
        paper_bgcolor="#0e1117",
        font={"color": "white"},
        height=350,
        margin=dict(l=30, r=30, t=60, b=10)
    )
    return fig

# ── Sensor History Chart ──────────────────────────────────
def make_trend_chart(history, sensor_name, color):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=history,
        mode="lines+markers",
        line=dict(color=color, width=2),
        marker=dict(size=4)
    ))
    fig.update_layout(
        title=sensor_name,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#1c1c2e",
        font={"color": "white"},
        height=180,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=True, gridcolor="#333")
    )
    return fig

# ── Session State for History ─────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = {
        "health": [], "air_temp": [], "process_temp": [],
        "rot_speed": [], "torque": [], "tool_wear": []
    }
if "running" not in st.session_state:
    st.session_state.running = False

# ── Header ────────────────────────────────────────────────
st.markdown("## 🏭 SmartGuard Analytics")
st.markdown("##### Real-Time Industrial Machine Health Monitoring")
st.markdown("---")

# ── Controls ──────────────────────────────────────────────
col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1, 1, 2, 2])

with col_ctrl1:
    start = st.button("▶️ Start Monitor", use_container_width=True)
with col_ctrl2:
    stop = st.button("⏹️ Stop", use_container_width=True)
with col_ctrl3:
    stress_level = st.select_slider(
        "Simulate Machine Condition",
        options=[0.0, 0.25, 0.5, 0.75, 1.0],
        value=0.25,
        format_func=lambda x: {
            0.0: "🟢 Healthy", 0.25: "🟡 Light Stress",
            0.5: "🟠 Moderate Stress", 0.75: "🔴 High Stress",
            1.0: "💀 Critical"
        }[x]
    )
with col_ctrl4:
    refresh_rate = st.slider("Refresh Rate (seconds)", 1, 5, 2)

if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

st.markdown("---")

# ── Main Dashboard ────────────────────────────────────────
gauge_col, status_col = st.columns([1, 1])
sensor_row = st.columns(5)
trend_row1 = st.columns(3)
trend_row2 = st.columns(2)

# ── Live Loop ─────────────────────────────────────────────
placeholder = st.empty()

if st.session_state.running:
    for _ in range(200):  # runs for ~200 refresh cycles
        if not st.session_state.running:
            break

        # Simulate sensor readings
        air_temp, process_temp, rot_speed, torque, tool_wear = simulate_sensors(stress_level)
        health_score, failure_prob = get_health_score(
            air_temp, process_temp, rot_speed, torque, tool_wear
        )
        status_label, status_color, status_class, suggestions = get_status(health_score)

        # Update history
        max_points = 30
        for key, val in zip(
            ["health", "air_temp", "process_temp", "rot_speed", "torque", "tool_wear"],
            [health_score, air_temp, process_temp, rot_speed, torque, tool_wear]
        ):
            st.session_state.history[key].append(val)
            if len(st.session_state.history[key]) > max_points:
                st.session_state.history[key].pop(0)

        with placeholder.container():
            # ── Gauge + Status ────────────────────────────
            g_col, s_col = st.columns([1, 1])

            with g_col:
                st.plotly_chart(make_gauge(health_score, status_color),
                               use_container_width=True)

            with s_col:
                st.markdown(f"### Machine Status")
                st.markdown(f"<div class='{status_class}'>"
                           f"<h2 style='color:white'>{status_label}</h2>"
                           f"<p style='color:white; font-size:18px'>Health Score: {health_score}%</p>"
                           f"<p style='color:white'>Failure Probability: {failure_prob:.1%}</p>"
                           f"</div>", unsafe_allow_html=True)

                st.markdown("#### 💡 Recommendations")
                for suggestion in suggestions:
                    st.markdown(f"- {suggestion}")

            st.markdown("---")

            # ── Live Sensor Readings ───────────────────────
            st.markdown("#### 📡 Live Sensor Readings")
            s1, s2, s3, s4, s5 = st.columns(5)

            for col, label, value, unit in zip(
                [s1, s2, s3, s4, s5],
                ["🌡️ Air Temp", "🔥 Process Temp", "⚙️ Rot. Speed", "🔩 Torque", "🔧 Tool Wear"],
                [air_temp, process_temp, rot_speed, torque, tool_wear],
                ["K", "K", "rpm", "Nm", "min"]
            ):
                col.metric(label, f"{value:.1f} {unit}")

            st.markdown("---")

            # ── Trend Charts ───────────────────────────────
            st.markdown("#### 📈 Sensor Trends (Last 30 Readings)")
            t1, t2, t3 = st.columns(3)
            t4, t5, _ = st.columns(3)

            with t1:
                st.plotly_chart(make_trend_chart(
                    st.session_state.history["health"], "Health Score %", "#00ff88"),
                    use_container_width=True)
            with t2:
                st.plotly_chart(make_trend_chart(
                    st.session_state.history["torque"], "Torque (Nm)", "#ff6b6b"),
                    use_container_width=True)
            with t3:
                st.plotly_chart(make_trend_chart(
                    st.session_state.history["tool_wear"], "Tool Wear (min)", "#ffa500"),
                    use_container_width=True)
            with t4:
                st.plotly_chart(make_trend_chart(
                    st.session_state.history["rot_speed"], "Rotational Speed (rpm)", "#4ecdc4"),
                    use_container_width=True)
            with t5:
                st.plotly_chart(make_trend_chart(
                    st.session_state.history["process_temp"], "Process Temp (K)", "#a29bfe"),
                    use_container_width=True)

        time.sleep(refresh_rate)

else:
    st.info("👆 Press **▶️ Start Monitor** to begin real-time monitoring. Use the condition slider to simulate different machine states.")

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.caption("SmartGuard Analytics | XGBoost Model | UCI AI4I Dataset | Real-Time Simulation")