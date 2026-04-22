import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import lightgbm as lgb
import os

SENSOR_MAP = {
    "DISCHARGE_PRESSURE": "Discharge Pressure",
    "INTAKE_PRESSURE": "Intake Pressure",
    "INTAKE_TEMPERATURE": "Intake Temperature",
    "MOTOR_TEMP": "Motor Temperature",
    "VIBRATION_X": "Vibration (X)",
    "VIBRATION_Y": "Vibration (Y)",
    "CURRENT": "Current",
    "FREQUENCY": "Frequency",
    "VOLTAGE": "Voltage",
    "CHOKE_POSITION": "Choke Position",
    "OIL_RATE": "Oil Rate",
    "WATER_RATE": "Water Rate",
    "LIQUID_RATE": "Liquid Rate",
    "WATER_CUT": "Water Cut",
    "PRESSURE1": "Pressure 1",
    "PRESSURE2": "Pressure 2",
    "TEMPERATURE1": "Temperature 1",
    "TEMPERATURE2": "Temperature 2"
}

def get_display_name(sensor):
    return SENSOR_MAP.get(sensor, sensor)

class AdvancedAnalytics:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.equipments = []
        self.sensors_per_equipment = {}
        self.units = {}
        self.load_data()

    def load_data(self):
        try:
            self.df = pd.read_csv(self.file_path, header=[0, 1, 2])
            # Ensure the first column (time) is numeric and sorted
            self.df.iloc[:, 0] = pd.to_numeric(self.df.iloc[:, 0], errors='coerce')
            self.df = self.df.sort_values(by=self.df.columns[0]).reset_index(drop=True)
            
            cols = self.df.columns
            self.equipments = sorted(list(set([c[0] for c in cols if not c[0].startswith('Unnamed')])))
            for eq in self.equipments:
                eq_cols = [c for c in cols if c[0] == eq]
                self.sensors_per_equipment[eq] = [c[1] for c in eq_cols]
                for c in eq_cols:
                    self.units[f"{eq}_{c[1]}"] = c[2]
        except Exception as e:
            print(f"ERROR loading data: {e}")

    def get_devices(self):
        return self.equipments

    def get_sensors(self, device_id):
        return self.sensors_per_equipment.get(device_id, [])

    def get_timeseries_data(self, device_id, sensor_name, start_time=None, end_time=None):
        if self.df is None: return None, None
        
        target_col = None
        for col in self.df.columns:
            if col[0] == device_id and col[1] == sensor_name:
                target_col = col
                break
        if target_col is None: return None, None
        
        timestamps = self.df.iloc[:, 0]
        values = pd.to_numeric(self.df[target_col], errors='coerce')
        
        # Base mask for non-null values
        mask = (~np.isnan(values))
        
        # Apply time filters if present and valid
        if start_time is not None:
            mask &= (timestamps >= float(start_time))
        if end_time is not None:
            mask &= (timestamps <= float(end_time))
            
        return timestamps[mask], values[mask]

    def detect_anomalies_zscore(self, device_id, sensor_name, threshold=3, start_time=None, end_time=None):
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 2: return pd.DataFrame()
        z_scores = (values - values.mean()).abs() / (values.std() if values.std() != 0 else 1)
        anomalies_mask = z_scores > threshold
        return pd.DataFrame({'timestamp': ts[anomalies_mask], 'value': values[anomalies_mask]})

    def detect_system_anomalies(self, device_id, contamination=0.05, start_time=None, end_time=None):
        device_cols = [col for col in self.df.columns if col[0] == device_id]
        if not device_cols: return pd.DataFrame()
        
        data = self.df[device_cols].copy()
        data.index = self.df.iloc[:, 0]
        
        if start_time: data = data[data.index >= float(start_time)]
        if end_time: data = data[data.index <= float(end_time)]
        
        data = data.dropna()
        if data.empty: return pd.DataFrame()
        
        model = IsolationForest(contamination=contamination, random_state=42)
        preds = model.fit_predict(data)
        return data[preds == -1].reset_index()

    def _resample_data(self, ts, values, resample_rule):
        """Resample time series data to a coarser frequency. Returns (ts_seconds, values) as aligned arrays."""
        try:
            ts_arr = ts.values if hasattr(ts, 'values') else np.array(ts)
            dt_index = pd.to_datetime(ts_arr, unit='s')
            temp_df = pd.DataFrame({'y': values.values}, index=dt_index)
            resampled = temp_df.resample(resample_rule).mean().dropna()
            if len(resampled) > 5:
                new_ts_seconds = [t.timestamp() for t in resampled.index]
                return pd.Series(new_ts_seconds), resampled['y'].reset_index(drop=True)
        except Exception as e:
            print(f"Resampling error: {e}")
        return ts, values

    def forecast_lightgbm(self, device_id, sensor_name, n_periods=24, start_time=None, end_time=None, resample_rule=None):
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 20: return pd.DataFrame()

        # Dynamic Resampling for long forecasts
        if resample_rule:
            ts, values = self._resample_data(ts, values, resample_rule)

        if len(values) < 50:
            return self.forecast_holt_winters(device_id, sensor_name, n_periods, start_time, end_time, resample_rule)

        data = pd.DataFrame({'y': values.values})
        for i in range(1, 6): data[f'lag_{i}'] = data['y'].shift(i)
        data['rolling_mean'] = data['y'].shift(1).rolling(5).mean()
        data = data.dropna()
        
        X = data.drop('y', axis=1)
        y = data['y']
        
        model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, verbose=-1)
        model.fit(X, y)
        
        # Historical bounds for stabilization
        h_mean = float(values.mean())
        h_std = float(values.std()) if values.std() != 0 else 1.0
        val_min = float(values.min()) - 2 * h_std
        val_max = float(values.max()) + 2 * h_std
        
        curr_features = list(y.tail(5).values[::-1]) + [y.tail(5).mean()]
        predictions = []
        for step in range(n_periods):
            pred = model.predict(np.array(curr_features).reshape(1, -1))[0]
            
            # Mean-reversion dampening: gradually pull toward historical mean
            # Dampening increases with forecast horizon to prevent runaway divergence
            dampen = min(step / max(n_periods, 1), 0.8)  # max 80% pull toward mean
            pred = pred * (1 - dampen) + h_mean * dampen
            
            # Clip to historical bounds to prevent extreme values
            pred = np.clip(pred, val_min, val_max)
            
            predictions.append(pred)
            curr_features = [pred] + curr_features[:4]
            curr_features.append(np.mean(curr_features[:5]))
            
        last_ts = float(ts.iloc[-1])
        avg_interval = float(np.mean(np.diff(ts.tail(10)))) if len(ts) > 1 else 86400.0
        forecast_ts = [last_ts + (i * avg_interval) for i in range(1, n_periods + 1)]
        resid_std = np.std(y - model.predict(X))
        
        # Identify potential future anomalies using historical stats
        future_z = (np.array(predictions) - h_mean) / h_std
        
        return pd.DataFrame({
            'timestamp': forecast_ts, 
            'value': predictions, 
            'upper': np.array(predictions) + (1.96 * resid_std), 
            'lower': np.array(predictions) - (1.96 * resid_std),
            'z_score': future_z
        })

    def forecast_holt_winters(self, device_id, sensor_name, n_periods=24, start_time=None, end_time=None, resample_rule=None):
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 10: return pd.DataFrame()

        if resample_rule:
            ts, values = self._resample_data(ts, values, resample_rule)

        if len(values) < 5: return pd.DataFrame()
        
        model = ExponentialSmoothing(values.values, trend='add')
        fit = model.fit()
        forecast_values = fit.forecast(n_periods)
        resid_std = np.std(fit.resid)
        
        last_ts = float(ts.iloc[-1])
        avg_interval = float(np.mean(np.diff(ts.tail(10)))) if len(ts) > 1 else 86400.0
        forecast_ts = [last_ts + (i * avg_interval) for i in range(1, n_periods + 1)]
        
        # Identify potential future anomalies using historical stats
        h_mean = float(values.mean())
        h_std = float(values.std()) if values.std() != 0 else 1.0
        future_z = (np.array(forecast_values) - h_mean) / h_std

        return pd.DataFrame({
            'timestamp': forecast_ts, 
            'value': forecast_values, 
            'upper': forecast_values + 1.96*resid_std, 
            'lower': forecast_values - 1.96*resid_std,
            'z_score': future_z
        })

    def get_correlations(self, device_id):
        device_cols = [col for col in self.df.columns if col[0] == device_id]
        if not device_cols: return pd.DataFrame()
        df = self.df[device_cols].copy()
        df.columns = [col[1] for col in df.columns]
        return df.corr()

    def get_top_correlations(self, device_id, threshold=0.7):
        corr = self.get_correlations(device_id)
        if corr.empty: return []
        
        # Get upper triangle
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        top = upper.unstack().dropna()
        top = top[top.abs() > threshold].sort_values(ascending=False)
        
        results = []
        for (c1, c2), val in top.items():
            rel = "Positive correlation" if val > 0 else "Negative correlation"
            results.append(f"🔗 **{get_display_name(c1)}** & **{get_display_name(c2)}**: {val:.2f} ({rel})")
        return results

    def get_summary(self, device_id, sensor_name, start_time=None, end_time=None):
        _, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None: return {}
        return values.describe().to_dict()

    def get_decision_recommendation(self, device_id, sensor_name, anomaly_count, forecast_trend):
        unit = self.units.get(f"{device_id}_{sensor_name}", "")
        
        if anomaly_count > 10:
            return {
                "status": "🚨 CRITICAL",
                "reason": f"Detected {anomaly_count} anomaly points exceeding the allowable threshold in the selected time range.",
                "objective": "Prevent equipment failure and ensure operational safety.",
                "action": f"Immediately dispatch the technical team to inspect cluster {device_id} and sensor {sensor_name}."
            }
        
        if abs(forecast_trend) > 0.1:
            trend_str = "upward" if forecast_trend > 0 else "downward"
            return {
                "status": "📈 NOTICE",
                "reason": f"AI forecast indicates a strong {trend_str} trend ({forecast_trend*100:.2f}%) in the near future.",
                "objective": "Proactively adjust operating parameters to optimize performance.",
                "action": f"Closely monitor fluctuations of {sensor_name}. Prepare contingency plans to adjust load if the metric exceeds the {unit} threshold."
            }

        return {
            "status": "✅ STABLE",
            "reason": "Operating data is within the safe range. No statistically significant anomalies detected.",
            "objective": "Maintain the current operating state.",
            "action": "Continue routine automated surveillance monitoring."
        }
