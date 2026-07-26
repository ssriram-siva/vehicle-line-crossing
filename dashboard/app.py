"""
Streamlit Dashboard — main page.

Launch with:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import config
from database_manager.db_manager import get_db_manager

# --- Page Config ---
st.set_page_config(
    page_title=config.DASHBOARD.page_title,
    page_icon=config.DASHBOARD.page_icon,
    layout=config.DASHBOARD.layout,
)

# --- Dark Theme CSS ---
st.markdown("""
<style>
    /* Dark background */
    .stApp {
        background-color: #0f1923;
        color: #e0e0e0;
    }

    /* Header */
    h1 {
        color: #ffffff !important;
        border-bottom: 2px solid #00e676;
        padding-bottom: 10px;
    }

    /* Stats cards */
    div[data-testid="stMetric"] {
        background: #1a2733;
        border: 1px solid #263544;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }

    div[data-testid="stMetric"] label {
        color: #888 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-size: 13px !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: 700 !important;
    }

    /* Section headers */
    h2, h3 {
        color: #ffffff !important;
    }

    /* Table styling */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a2733;
    }

    section[data-testid="stSidebar"] .stMetric label {
        color: #aaa !important;
    }

    /* Divider */
    hr {
        border-color: #263544 !important;
    }

    /* Info boxes */
    .stAlert {
        background-color: #1a2733 !important;
        border: 1px solid #263544 !important;
    }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
    }
    .badge-car   { background: #1e88e5; color: #fff; }
    .badge-bus   { background: #8e24aa; color: #fff; }
    .badge-truck { background: #f4511e; color: #fff; }
    .badge-bike  { background: #00897b; color: #fff; }
    .badge-IN    { background: #00e676; color: #0f1923; }
    .badge-OUT   { background: #ff9100; color: #0f1923; }

    /* Card grid */
    .card-grid {
        display: flex;
        gap: 16px;
        margin-bottom: 20px;
    }
    .card-box {
        flex: 1;
        background: #1a2733;
        border: 1px solid #263544;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .card-box .number {
        font-size: 36px;
        font-weight: 700;
        margin: 8px 0;
    }
    .card-box .label {
        font-size: 13px;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .card-box .icon {
        font-size: 28px;
    }
    .color-blue   { color: #42a5f5; }
    .color-green  { color: #00e676; }
    .color-orange { color: #ff9100; }
    .color-purple { color: #ce93d8; }
    .color-red    { color: #ff5252; }
    .color-teal   { color: #26a69a; }

    /* Start/Stop buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 24px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialize DB ---
db = get_db_manager()

# ===========================
# Sidebar
# ===========================
with st.sidebar:
    st.markdown("## Control Panel")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start", use_container_width=True):
            st.session_state["running"] = True
            st.rerun()
    with col2:
        if st.button("Stop", use_container_width=True):
            st.session_state["running"] = False
            st.rerun()

    running = st.session_state.get("running", False)
    if running:
        st.success("Status: RUNNING")
    else:
        st.error("Status: STOPPED")

    st.markdown("---")

    # Sidebar stats
    total = db.get_total_count()
    type_counts = db.get_vehicle_type_counts()
    dir_counts = db.get_direction_counts()

    st.metric("Total Events", total)
    st.metric("IN Count", dir_counts.get("IN", 0))
    st.metric("OUT Count", dir_counts.get("OUT", 0))

    st.markdown("---")
    st.markdown("#### By Vehicle Type")
    for vtype, icon in [("car", "🚗"), ("bus", "🚌"), ("truck", "🚛"), ("bike", "🏍️")]:
        st.metric(f"{icon} {vtype.capitalize()}", type_counts.get(vtype, 0))

# ===========================
# Main Area
# ===========================

# --- Header ---
st.markdown("# Vehicle Line Crossing Dashboard")
st.markdown("")

# --- Stats Cards Row ---
total = db.get_total_count()
type_counts = db.get_vehicle_type_counts()
dir_counts = db.get_direction_counts()

col_in, col_out, col_total = st.columns(3)
with col_in:
    st.markdown("""
    <div class="card-box">
        <div class="icon">&#128663;</div>
        <div class="number color-green">{}</div>
        <div class="label">IN</div>
    </div>
    """.format(dir_counts.get("IN", 0)), unsafe_allow_html=True)

with col_out:
    st.markdown("""
    <div class="card-box">
        <div class="icon">&#128663;</div>
        <div class="number color-orange">{}</div>
        <div class="label">OUT</div>
    </div>
    """.format(dir_counts.get("OUT", 0)), unsafe_allow_html=True)

with col_total:
    st.markdown("""
    <div class="card-box">
        <div class="icon">&#128200;</div>
        <div class="number color-blue">{}</div>
        <div class="label">TOTAL</div>
    </div>
    """.format(total), unsafe_allow_html=True)

st.markdown("")

# --- Vehicle Type Cards ---
col_car, col_bus, col_truck, col_bike = st.columns(4)
vehicle_icons = {"car": "&#128664;", "bus": "&#128666;", "truck": "&#128667;", "bike": "&#128665;"}
vehicle_colors = {"car": "color-blue", "bus": "color-purple", "truck": "color-red", "bike": "color-teal"}

for col, (vtype, icon) in zip(
    [col_car, col_bus, col_truck, col_bike],
    vehicle_icons.items(),
):
    with col:
        st.markdown("""
        <div class="card-box">
            <div class="icon">{}</div>
            <div class="number {}">{}</div>
            <div class="label">{}</div>
        </div>
        """.format(icon, vehicle_colors[vtype], type_counts.get(vtype, 0), vtype.capitalize()),
        unsafe_allow_html=True)

st.markdown("")
st.markdown("---")

# --- Two Column Layout ---
left, right = st.columns(2)

# --- Left: Recent Events ---
with left:
    st.markdown("### Recent Events")
    events = db.get_all_events(limit=20)
    if events:
        df = pd.DataFrame(events)

        # Styled table with badges
        styled_rows = []
        for _, row in df.iterrows():
            vtype = row.get("vehicle_type", "unknown")
            direction = row.get("direction", "")
            conf = row.get("confidence", 0)

            styled_rows.append({
                "ID": row.get("event_id", ""),
                "Vehicle": row.get("vehicle_id", ""),
                "Type": f"**{vtype.upper()}**",
                "Confidence": f"{conf * 100:.1f}%",
                "Direction": f"**{direction}**",
                "Time": row.get("timestamp", ""),
            })

        st.dataframe(
            pd.DataFrame(styled_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No events recorded yet. Start the detection pipeline to see events here.")

# --- Right: Charts ---
with right:
    st.markdown("### Daily Summary (7 days)")
    summary = db.get_daily_summary(days=7)
    if summary:
        df_summary = pd.DataFrame(summary)

        # Bar chart with Plotly
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=df_summary["date"],
            y=df_summary["IN"],
            name="IN",
            marker_color="#00e676",
        ))
        fig_bar.add_trace(go.Bar(
            x=df_summary["date"],
            y=df_summary["OUT"],
            name="OUT",
            marker_color="#ff9100",
        ))
        fig_bar.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#1a2733",
            plot_bgcolor="#1a2733",
            font_color="#e0e0e0",
            margin=dict(l=0, r=0, t=30, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No data available yet.")

    # Donut chart for vehicle types
    st.markdown("### Vehicle Distribution")
    if type_counts:
        labels = list(type_counts.keys())
        values = list(type_counts.values())
        colors = {"car": "#1e88e5", "bus": "#8e24aa", "truck": "#f4511e", "bike": "#00897b"}
        marker_colors = [colors.get(l, "#666") for l in labels]

        fig_donut = go.Figure(data=[go.Pie(
            labels=[l.upper() for l in labels],
            values=values,
            hole=0.5,
            marker_colors=marker_colors,
            textinfo="label+percent",
            textfont_size=14,
        )])
        fig_donut.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a2733",
            font_color="#e0e0e0",
            showlegend=False,
            margin=dict(l=0, r=0, t=0, b=0),
            height=280,
        )
        st.plotly_chart(fig_donut, use_container_width=True)
    else:
        st.info("No data available yet.")

# --- Footer ---
st.markdown("---")
st.caption("Smart Vehicle Line Crossing Detection System v1.0.0")
