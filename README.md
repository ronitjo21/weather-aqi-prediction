# Weather and AQI Detection & Prediction System

An IoT-based environmental monitoring system that collects real-time sensor data and predicts Air Quality Index using machine learning.

## Problem
Air quality monitoring in real-time requires both accurate sensor data collection and predictive modeling to anticipate AQI degradation before it becomes hazardous.

## Tech Stack
Python | Raspberry Pi | Flask | XGBoost | Random Forest | Linear Regression | IoT

## Key Features
- Multi-sensor data collection using DHT11, MQ135, and BMP280 sensors
- Benchmarked multiple regression models (Linear Regression, Random Forest, XGBoost) using RMSE and MAE metrics
- XGBoost selected as best performing model due to handling of non-linear feature interactions
- Feature importance analysis to identify key environmental contributors to AQI degradation
- Flask-based live dashboard for continuous monitoring and visualization

## Results
XGBoost achieved best predictive performance on sensor time-series data across all evaluated metrics.

## Status
Fully implemented. Code available on request.

## Run the website locally

The website includes a landing page at `/` and an interactive dashboard at `/dashboard`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask
python flask_dashboard.py
```

Open **http://127.0.0.1:5000**. Set `PORT=5001` if port 5000 is in use.

The dashboard refreshes every five seconds and includes 1/6/24-hour history,
pause/resume controls, and CSV export. All data is explicitly labeled as a demo.
The demo runs without ML dependencies or Raspberry Pi hardware. Google Fonts are
optional; the page falls back to local sans-serif fonts when offline.

### Data and hardware integration

`GET /current` returns the latest simulated reading. `GET /history?hours=24`
returns simulated history (supported ranges: 1, 6, 24). Replace `demo_reading()`
with calibrated hardware acquisition and a validated prediction pipeline to
connect the physical station. Historical demo readings are generated on demand,
not persisted measurements. No trained model is loaded by the demo server.

`aqi_prediction.py` is the separate synthetic-data model training experiment;
install all dependencies in `requirements.txt` to run it. Training does not
overwrite the dashboard application. MQ135 gas readings do not directly measure
PM2.5, and this project's illustrative AQI proxy is not an official AQI reading.
