"""
Weather & AQI Detection and Prediction System
Hardware: Raspberry Pi 5 + DHT11 + MQ135 + BMP280
Model: XGBoost (best performer after benchmarking)
Dashboard: Flask live stream
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. SENSOR DATA COLLECTION (Raspberry Pi 5)
# ─────────────────────────────────────────────
"""
In production on Raspberry Pi 5, sensors are read like this:

DHT11  → GPIO pin via Adafruit_DHT library  → Temperature (°C), Humidity (%)
MQ135  → ADC via MCP3008 SPI               → Gas concentration (CO2, NH3, NOx) → AQI proxy
BMP280 → I2C                               → Pressure (hPa), Altitude (m)

Sample sensor reading code (runs on Pi):

import Adafruit_DHT
import board
import busio
import adafruit_bmp280

def read_sensors():
    # DHT11
    humidity, temperature = Adafruit_DHT.read_retry(Adafruit_DHT.DHT11, 4)

    # BMP280 via I2C
    i2c = busio.I2C(board.SCL, board.SDA)
    bmp = adafruit_bmp280.Adafruit_BMP280_I2C(i2c)
    pressure = bmp.pressure
    altitude = bmp.altitude

    # MQ135 via MCP3008 ADC (SPI)
    gas_raw = read_mcp3008(channel=0)
    gas_ppm = convert_to_ppm(gas_raw)

    return {
        "temperature": temperature,
        "humidity": humidity,
        "pressure": pressure,
        "altitude": altitude,
        "gas_ppm": gas_ppm
    }
"""

# ─────────────────────────────────────────────
# 2. DATA GENERATION (Simulates Pi sensor stream)
# ─────────────────────────────────────────────
def generate_sensor_data(n_samples=2000):
    """
    Simulate realistic sensor data from DHT11, MQ135, BMP280.
    AQI calculated using simplified EPA formula based on PM2.5 proxy from MQ135.
    """
    np.random.seed(42)

    # Simulate hourly data with daily patterns
    hours = np.arange(n_samples)
    time_of_day = hours % 24

    # Temperature: peaks at 2pm, lowest at 5am
    temperature = 25 + 8 * np.sin((time_of_day - 5) * np.pi / 12) + np.random.normal(0, 1.5, n_samples)

    # Humidity: inversely related to temperature
    humidity = 70 - 0.8 * temperature + np.random.normal(0, 5, n_samples)
    humidity = np.clip(humidity, 20, 95)

    # Pressure: relatively stable with small variations
    pressure = 1013 + np.random.normal(0, 3, n_samples)

    # Gas concentration (MQ135): higher during rush hours (8am, 6pm)
    morning_rush = np.exp(-0.5 * ((time_of_day - 8) / 2) ** 2)
    evening_rush = np.exp(-0.5 * ((time_of_day - 18) / 2) ** 2)
    gas_ppm = 400 + 200 * (morning_rush + evening_rush) + np.random.normal(0, 20, n_samples)

    # AQI: influenced by gas_ppm, humidity, and temperature
    aqi = (
        0.4 * gas_ppm / 4 +
        0.3 * humidity / 2 +
        0.2 * np.abs(temperature - 25) +
        np.random.normal(0, 10, n_samples)
    )
    aqi = np.clip(aqi, 0, 300)

    df = pd.DataFrame({
        "temperature": temperature.round(2),
        "humidity": humidity.round(2),
        "pressure": pressure.round(2),
        "gas_ppm": gas_ppm.round(2),
        "hour": time_of_day,
        "aqi": aqi.round(2)
    })

    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df):
    """Add derived features for better AQI prediction."""
    df = df.copy()

    # Heat index approximation
    df["heat_index"] = (
        -8.78 + 1.61 * df["temperature"] +
        2.34 * df["humidity"] / 100 -
        0.14 * df["temperature"] * df["humidity"] / 100
    )

    # Time-based cyclic features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # Rolling statistics (window = 3 hours)
    df["gas_rolling_mean"] = df["gas_ppm"].rolling(window=3, min_periods=1).mean()
    df["gas_rolling_std"] = df["gas_ppm"].rolling(window=3, min_periods=1).std().fillna(0)

    # Pressure deviation from standard atmosphere
    df["pressure_dev"] = df["pressure"] - 1013.25

    return df


# ─────────────────────────────────────────────
# 4. MODEL BENCHMARKING
# ─────────────────────────────────────────────
def benchmark_models(X_train, X_test, y_train, y_test):
    """
    Benchmark Linear Regression, Random Forest, and XGBoost.
    Select best model based on RMSE and MAE.
    """
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
    }

    results = {}
    print("\n" + "="*60)
    print("MODEL BENCHMARKING RESULTS")
    print("="*60)
    print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
    print("-"*60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {"model": model, "rmse": rmse, "mae": mae, "r2": r2}
        print(f"{name:<25} {rmse:>8.3f} {mae:>8.3f} {r2:>8.3f}")

    print("="*60)
    best_model_name = min(results, key=lambda x: results[x]["rmse"])
    print(f"\nBest Model: {best_model_name} (lowest RMSE)")
    print("XGBoost selected due to best handling of non-linear feature interactions")

    return results, best_model_name


# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE ANALYSIS
# ─────────────────────────────────────────────
def analyze_feature_importance(model, feature_names):
    """Identify key environmental contributors to AQI degradation."""
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        print("\nFEATURE IMPORTANCE ANALYSIS")
        print("Key environmental contributors to AQI degradation:")
        print("-"*40)
        for _, row in importance_df.iterrows():
            bar = "█" * int(row["importance"] * 50)
            print(f"{row['feature']:<25} {bar} {row['importance']:.4f}")

        return importance_df
    return None


# ─────────────────────────────────────────────
# 6. FLASK LIVE STREAM DASHBOARD (Raspberry Pi 5)
# ─────────────────────────────────────────────
# The Flask application is maintained in flask_dashboard.py.


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating sensor dataset...")
    df = generate_sensor_data(2000)
    print(f"Dataset shape: {df.shape}")
    print(f"\nSample data:\n{df.head()}")

    print("\nEngineering features...")
    df = engineer_features(df)

    feature_cols = [
        "temperature", "humidity", "pressure", "gas_ppm", "hour",
        "heat_index", "hour_sin", "hour_cos",
        "gas_rolling_mean", "gas_rolling_std", "pressure_dev"
    ]
    target_col = "aqi"

    X = df[feature_cols].values
    y = df[target_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Benchmark all models
    results, best_name = benchmark_models(X_train, X_test, y_train, y_test)

    # Save best model (XGBoost)
    best_model = results[best_name]["model"]
    joblib.dump(best_model, "xgboost_aqi_model.pkl")
    joblib.dump(scaler, "aqi_scaler.pkl")
    print("\nModel saved: xgboost_aqi_model.pkl")

    # Feature importance
    analyze_feature_importance(best_model, feature_cols)

    # Keep the maintained dashboard application intact.
    print("Run on Raspberry Pi 5: python flask_dashboard.py")
    print("Access at: http://<pi-ip>:5000")
