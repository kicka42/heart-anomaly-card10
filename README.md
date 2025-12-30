# Heart Rate Anomaly Detection

ECG monitoring and anomaly detection system for the **card10 badge**.

## About card10

The [card10](https://card10.badge.events.ccc.de/) is a wearable smart badge from the Chaos Communication Camp 2019.

**Hardware features:**
- ECG sensor (MAX30001) and optical pulse sensor
- 160x80 pixel display
- 11 RGB LEDs + 4 rocket LEDs
- Bluetooth Low Energy
- Inertial measurement unit (IMU)
- Environmental sensor
- USB-C for charging and file transfer

**Resources:**
- [Getting Started Guide](https://card10.badge.events.ccc.de/tutorials/gettingstarted/)
- [ECG Usage Guide](https://card10.badge.events.ccc.de/tutorials/ecg/)

## What This App Does

Streams ECG data via Bluetooth to a Streamlit dashboard that detects:
- High/low heart rate (threshold alerts)
- Stress and fatigue (HRV analysis)
- Irregular heartbeat patterns (ML-based)

## Structure

```
heart_anomaly/
├── __init__.py        # Badge app (MicroPython)
├── ble_service.py     # BLE streaming
├── pulse_detector.py  # QRS detection
└── dashboard/         # Computer app (Python)
    ├── main.py        # Streamlit dashboard
    ├── ble_client.py
    ├── signal_processor.py
    └── anomaly_detector.py
```

## Setup

### Badge
1. Connect card10 via USB-C
2. Enter USB storage mode (select "USB Storage" in menu)
3. Copy this `heart_anomaly/` folder to the `/apps/` directory
4. Eject and press POWER to exit storage mode

### Dashboard
```bash
cd dashboard
pip install -r requirements.txt
streamlit run main.py
```

## Usage

1. Open "Heart Anomaly" on your card10
2. Place fingers on ECG contacts
3. Click "Scan for card10" in the dashboard
4. Click "Connect" to start streaming

### Badge Controls
| Button | Action |
|--------|--------|
| TOP_RIGHT | Pause/Resume |
| BOTTOM_LEFT | Toggle Finger/USB mode |
| BOTTOM_RIGHT | Toggle bias circuit |

## Disclaimer

For educational purposes only. Not a medical device.
