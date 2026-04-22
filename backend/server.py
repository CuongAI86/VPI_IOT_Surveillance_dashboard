#!/usr/bin/python

from flask import Flask, jsonify, request, abort
from data_loader import DataLoader
from analytics import AnalyticsManager
import json
import os

app = Flask(__name__)

# Use relative path for data
data_file = os.path.join(os.path.dirname(__file__), 'dataset/data-large.csv')
loader = DataLoader(data_file)
analytics = AnalyticsManager(loader)

@app.route('/timeseries')
def series():
    device_id = request.args.get('deviceid')
    sensor = request.args.get('sensor')
    if not device_id or not sensor:
        abort(400, description="Missing deviceid or sensor parameter")
    
    ts_data = loader.get_timeseries(device_id, sensor)
    if ts_data:
        return jsonify(ts_data)
    abort(404)

@app.route('/sensors')
def sensors():
    device_id = request.args.get('deviceid')
    if not device_id:
        abort(400, description="Missing deviceid parameter")
    
    sensors_list = loader.get_sensors(device_id)
    if sensors_list:
        return jsonify(sensors_list)
    abort(404)

@app.route('/devices')
def devices():
    return jsonify(loader.get_devices())

# --- New Analytics Endpoints ---

@app.route('/analytics/anomalies')
def get_anomalies():
    device_id = request.args.get('deviceid')
    sensor = request.args.get('sensor')
    threshold = request.args.get('threshold', default=3, type=float)
    
    if not device_id or not sensor:
        abort(400, description="Missing deviceid or sensor parameter")
    
    anomalies = analytics.detect_anomalies(device_id, sensor, threshold)
    return jsonify({
        "equipment": device_id,
        "sensor": sensor,
        "threshold": threshold,
        "count": len(anomalies),
        "anomalies": anomalies
    })

@app.route('/analytics/correlations')
def get_correlations():
    device_id = request.args.get('deviceid')
    if not device_id:
        abort(400, description="Missing deviceid parameter")
    
    correlations = analytics.calculate_correlations(device_id)
    return jsonify({
        "equipment": device_id,
        "correlations": correlations
    })

@app.route('/analytics/summary')
def get_summary():
    device_id = request.args.get('deviceid')
    sensor = request.args.get('sensor')
    
    if not device_id or not sensor:
        abort(400, description="Missing deviceid or sensor parameter")
    
    summary = analytics.get_summary_stats(device_id, sensor)
    return jsonify({
        "equipment": device_id,
        "sensor": sensor,
        "summary": summary
    })

@app.route('/analytics/forecast')
def get_forecast():
    device_id = request.args.get('deviceid')
    sensor = request.args.get('sensor')
    n_points = request.args.get('n', default=10, type=int)
    
    if not device_id or not sensor:
        abort(400, description="Missing deviceid or sensor parameter")
    
    forecast = analytics.predict_next(device_id, sensor, n_points)
    return jsonify({
        "equipment": device_id,
        "sensor": sensor,
        "forecast": forecast
    })

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE')
    return response

if __name__ == "__main__":
    # Ensure we run on a port that works in this environment
    app.run(host='127.0.0.1', port=5000, debug=True)
