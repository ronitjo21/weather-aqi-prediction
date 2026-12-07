"""Local environmental dashboard. Run: python flask_dashboard.py."""
import math
import time
from datetime import datetime, timezone
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


def demo_reading(timestamp):
    """Deterministic illustrative readings, never represented as real measurements."""
    phase = timestamp / 3600
    gas = 430 + 65 * math.sin(phase * 1.4) + 18 * math.sin(phase * 5)
    temperature = 26 + 3 * math.sin(phase / 4)
    humidity = 58 - 8 * math.sin(phase / 4) + 3 * math.cos(phase)
    # Same illustrative target relationship used by the training dataset.
    aqi = round(0.1 * gas + 0.15 * humidity + 0.2 * abs(temperature - 25), 1)
    return dict(timestamp=datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                temperature=round(temperature, 1), humidity=round(humidity, 1),
                pressure=round(1013 + 2 * math.sin(phase / 3), 1),
                gas_ppm=round(gas, 1), aqi=aqi, category='Good' if aqi <= 50 else 'Moderate',
                mode='demo', source='Simulated sensors · illustrative AQI estimate')


@app.get('/')
def home():
    return render_template('index.html')


@app.get('/dashboard')
def dashboard():
    return render_template('dashboard.html')


@app.get('/current')
def current():
    return jsonify(demo_reading(time.time()))


@app.get('/history')
def history():
    try:
        hours = int(request.args.get('hours', 24))
    except ValueError:
        return jsonify(error='hours must be 1, 6 or 24'), 400
    if hours not in (1, 6, 24):
        return jsonify(error='hours must be 1, 6 or 24'), 400
    now = time.time()
    return jsonify([demo_reading(now - hours * 3600 * (120 - i) / 120) for i in range(121)])


if __name__ == '__main__':
    import os
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
