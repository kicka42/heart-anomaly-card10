"""
Heart Anomaly Detection Dashboard
=================================
Streamlit-based real-time dashboard for ECG monitoring and anomaly detection.

Run with: streamlit run main.py
"""
import streamlit as st
import asyncio
import threading
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import deque
from datetime import datetime

from ble_client import ECGBLEClient
from signal_processor import (
    bandpass_filter,
    detect_r_peaks,
    calculate_rr_intervals,
    calculate_hrv_metrics,
    process_ecg_window,
)
from anomaly_detector import HeartAnomalyDetector, Anomaly

# Page config
st.set_page_config(
    page_title="Heart Anomaly Detection",
    page_icon=":heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e1e1e;
        border-radius: 10px;
        padding: 15px;
        margin: 5px;
    }
    .alert-high { color: #ff6b6b; }
    .alert-low { color: #4ecdc4; }
    .status-streaming { color: #00ff00; }
    .status-disconnected { color: #ff0000; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize Streamlit session state."""
    if "initialized" not in st.session_state:
        st.session_state.initialized = True
        st.session_state.ble_client = ECGBLEClient(sample_rate=128)
        st.session_state.detector = HeartAnomalyDetector(sample_rate=128)
        st.session_state.connected = False
        st.session_state.streaming = False
        st.session_state.device_info = None

        # Data buffers
        st.session_state.ecg_history = deque(maxlen=1280)  # 10s at 128Hz
        st.session_state.time_history = deque(maxlen=1280)
        st.session_state.anomaly_log = deque(maxlen=100)
        st.session_state.bpm_history = deque(maxlen=600)  # 10 min of BPM

        # BLE thread
        st.session_state.ble_thread = None
        st.session_state.stop_event = threading.Event()


def run_ble_async(device_address: str, stop_event: threading.Event):
    """Run BLE connection in background thread."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def connect_and_stream():
        client = st.session_state.ble_client

        try:
            if await client.connect(device_address):
                st.session_state.connected = True
                st.session_state.streaming = True

                while not stop_event.is_set() and client.connected:
                    await asyncio.sleep(0.1)

                await client.disconnect()
        except Exception as e:
            print(f"BLE error: {e}")
        finally:
            st.session_state.connected = False
            st.session_state.streaming = False

    loop.run_until_complete(connect_and_stream())
    loop.close()


def scan_for_device():
    """Scan for card10 device."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def scan():
        return await st.session_state.ble_client.scan_for_device(timeout=10)

    device = loop.run_until_complete(scan())
    loop.close()
    return device


def start_connection(device_address: str):
    """Start BLE connection in background thread."""
    st.session_state.stop_event.clear()
    st.session_state.ble_thread = threading.Thread(
        target=run_ble_async,
        args=(device_address, st.session_state.stop_event),
        daemon=True,
    )
    st.session_state.ble_thread.start()


def stop_connection():
    """Stop BLE connection."""
    st.session_state.stop_event.set()
    st.session_state.connected = False
    st.session_state.streaming = False


def process_data():
    """Process received ECG data and detect anomalies."""
    client = st.session_state.ble_client
    detector = st.session_state.detector

    # Get new samples
    timestamps, samples = client.get_samples()

    if len(samples) < 128:
        return None

    # Update local history
    st.session_state.ecg_history = deque(samples, maxlen=1280)
    st.session_state.time_history = deque(timestamps, maxlen=1280)

    # Process ECG
    ecg_array = np.array(samples)
    result = process_ecg_window(ecg_array, fs=128)

    # Get BPM from badge or calculate locally
    ts, badge_bpm, flags = client.get_latest_bpm()
    bpm = badge_bpm if badge_bpm and badge_bpm > 0 else result["bpm"]

    if bpm and bpm > 0:
        st.session_state.bpm_history.append({
            "time": time.time(),
            "bpm": bpm,
        })

    # Detect anomalies
    rr_intervals = result["rr_intervals"]
    hrv = result["hrv"]

    anomalies = detector.analyze(bpm, rr_intervals, hrv)

    # Log new anomalies
    for anomaly in anomalies:
        anomaly.timestamp = datetime.now().strftime("%H:%M:%S")
        st.session_state.anomaly_log.appendleft(anomaly)

    return {
        "ecg": result["filtered"],
        "r_peaks": result["r_peaks"],
        "rr_intervals": rr_intervals,
        "hrv": hrv,
        "bpm": bpm,
        "anomalies": anomalies,
    }


def render_sidebar():
    """Render sidebar with connection and settings."""
    with st.sidebar:
        st.header("Connection")

        if not st.session_state.connected:
            if st.button("Scan for card10", type="primary", use_container_width=True):
                with st.spinner("Scanning..."):
                    device = scan_for_device()

                if device:
                    st.session_state.device_info = device
                    st.success(f"Found: {device['name']}")
                else:
                    st.error("No card10 found")

            if st.session_state.device_info:
                device = st.session_state.device_info
                st.info(f"Device: {device['name']}\nAddress: {device['address']}")

                if st.button("Connect", type="primary", use_container_width=True):
                    start_connection(device["address"])
                    st.rerun()
        else:
            st.success("Connected")
            stats = st.session_state.ble_client.get_stats()
            st.text(f"Samples: {stats['total_samples']}")
            st.text(f"Dropped: {stats['dropped_packets']}")

            if st.button("Disconnect", type="secondary", use_container_width=True):
                stop_connection()
                st.rerun()

        st.divider()
        st.header("Thresholds")

        hr_high = st.slider("High HR Alert (BPM)", 80, 180, 100)
        hr_low = st.slider("Low HR Alert (BPM)", 30, 70, 60)

        st.session_state.detector.set_thresholds(hr_high=hr_high, hr_low=hr_low)

        st.divider()
        st.header("ML Model Status")
        status = st.session_state.detector.get_status()

        if status["model_trained"]:
            st.success("Model trained")
        else:
            progress = status["training_samples"] / status["min_required"]
            st.progress(min(progress, 1.0))
            st.text(f"Training: {status['training_samples']}/{status['min_required']}")


def render_metrics(data):
    """Render key metrics row."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        bpm = data["bpm"] if data else 0
        bpm_str = f"{bpm:.0f}" if bpm and bpm > 0 else "---"
        delta = None
        if bpm and bpm > 0:
            if bpm > st.session_state.detector.hr_high_threshold:
                delta = "HIGH"
            elif bpm < st.session_state.detector.hr_low_threshold:
                delta = "LOW"
        st.metric("Heart Rate", f"{bpm_str} BPM", delta=delta)

    with col2:
        hrv = data["hrv"] if data else None
        if hrv:
            st.metric("HRV (RMSSD)", f"{hrv['rmssd']:.1f} ms")
        else:
            st.metric("HRV (RMSSD)", "---")

    with col3:
        if st.session_state.streaming:
            st.metric("Status", "Streaming", delta="Live")
        elif st.session_state.connected:
            st.metric("Status", "Connected")
        else:
            st.metric("Status", "Disconnected")

    with col4:
        # Count recent high-severity anomalies
        recent = list(st.session_state.anomaly_log)[:20]
        high_severity = len([a for a in recent if a.severity > 0.5])
        st.metric("Active Alerts", high_severity)


def render_ecg_chart(data):
    """Render ECG waveform chart."""
    st.subheader("ECG Waveform")

    if not data or len(data["ecg"]) < 10:
        st.info("Waiting for ECG data...")
        return

    ecg = data["ecg"]
    r_peaks = data["r_peaks"]

    # Create time axis (relative to now)
    x = np.arange(len(ecg)) / 128  # Convert to seconds
    x = x - x[-1]  # Make relative to current time

    fig = go.Figure()

    # ECG trace
    fig.add_trace(go.Scatter(
        x=x,
        y=ecg,
        mode="lines",
        name="ECG",
        line=dict(color="#00ff00", width=1),
    ))

    # R-peaks
    if len(r_peaks) > 0:
        peak_x = [x[p] for p in r_peaks if p < len(x)]
        peak_y = [ecg[p] for p in r_peaks if p < len(ecg)]
        fig.add_trace(go.Scatter(
            x=peak_x,
            y=peak_y,
            mode="markers",
            name="R-peaks",
            marker=dict(color="red", size=8, symbol="circle"),
        ))

    fig.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        showlegend=False,
        xaxis=dict(range=[x[0], 0]),
    )

    st.plotly_chart(fig, use_container_width=True)


def render_hrv_chart():
    """Render BPM history chart."""
    st.subheader("Heart Rate History")

    bpm_data = list(st.session_state.bpm_history)

    if len(bpm_data) < 2:
        st.info("Collecting heart rate data...")
        return

    times = [b["time"] for b in bpm_data]
    bpms = [b["bpm"] for b in bpm_data]

    # Convert to relative minutes
    now = times[-1]
    relative_times = [(t - now) / 60 for t in times]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=relative_times,
        y=bpms,
        mode="lines+markers",
        name="BPM",
        line=dict(color="#ff6b6b", width=2),
        marker=dict(size=4),
    ))

    # Add threshold lines
    hr_high = st.session_state.detector.hr_high_threshold
    hr_low = st.session_state.detector.hr_low_threshold

    fig.add_hline(y=hr_high, line_dash="dash", line_color="orange",
                  annotation_text=f"High ({hr_high})")
    fig.add_hline(y=hr_low, line_dash="dash", line_color="cyan",
                  annotation_text=f"Low ({hr_low})")

    fig.update_layout(
        height=200,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Time (minutes ago)",
        yaxis_title="BPM",
        template="plotly_dark",
        showlegend=False,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_anomaly_log():
    """Render anomaly log table."""
    st.subheader("Anomaly Log")

    anomalies = list(st.session_state.anomaly_log)[:20]

    if not anomalies:
        st.info("No anomalies detected yet")
        return

    # Convert to dataframe
    rows = []
    for a in anomalies:
        rows.append({
            "Time": a.timestamp or "",
            "Type": a.type.value,
            "Message": a.message,
            "Severity": f"{a.severity:.0%}",
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True)


def render_hrv_metrics(data):
    """Render HRV metrics panel."""
    st.subheader("HRV Metrics")

    hrv = data["hrv"] if data else None

    if not hrv:
        st.info("Collecting HRV data...")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.metric("SDNN", f"{hrv['sdnn']:.1f} ms")
        st.metric("Mean HR", f"{hrv['mean_hr']:.0f} BPM")

    with col2:
        st.metric("RMSSD", f"{hrv['rmssd']:.1f} ms")
        st.metric("pNN50", f"{hrv['pnn50']:.1f}%")


def main():
    """Main app function."""
    init_session_state()

    st.title(":heart: Heart Anomaly Detection")

    # Sidebar
    render_sidebar()

    # Process data if connected
    data = None
    if st.session_state.connected:
        data = process_data()

    # Main content
    render_metrics(data)

    st.divider()

    # ECG Chart
    render_ecg_chart(data)

    # Bottom row
    col_left, col_right = st.columns([2, 1])

    with col_left:
        render_hrv_chart()

    with col_right:
        render_hrv_metrics(data)

    st.divider()

    # Anomaly log
    render_anomaly_log()

    # Auto-refresh when streaming
    if st.session_state.streaming:
        time.sleep(0.5)
        st.rerun()


if __name__ == "__main__":
    main()
