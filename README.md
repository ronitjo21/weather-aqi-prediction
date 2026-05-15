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
