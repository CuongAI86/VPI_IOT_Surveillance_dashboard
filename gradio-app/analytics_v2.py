import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import os

class AdvancedAnalytics:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.equipments = []
        self.sensors_per_equipment = {}
        self.units = {}
        self.load_data()

    def load_data(self):
        # Read the 3-row header CSV
        self.df = pd.read_csv(self.file_path, header=[0, 1, 2])
        
        # Column 0 is usually the timestamp
        # Fix column names to be a bit cleaner
        cols = self.df.columns
        self.equipments = sorted(list(set([c[0] for c in cols if not c[0].startswith('Unnamed')])))
        
        for eq in self.equipments:
            eq_cols = [c for c in cols if c[0] == eq]
            self.sensors_per_equipment[eq] = [c[1] for c in eq_cols]
            for c in eq_cols:
                self.units[f"{eq}_{c[1]}"] = c[2]

    def get_devices(self):
        return self.equipments

    def get_sensors(self, device_id):
        return self.sensors_per_equipment.get(device_id, [])

    def get_timeseries_data(self, device_id, sensor_name, start_time=None, end_time=None):
        target_col = (device_id, sensor_name, self.units.get(f"{device_id}_{sensor_name}", ""))
        if target_col not in self.df.columns:
            # Try to find it if unit is different
            for col in self.df.columns:
                if col[0] == device_id and col[1] == sensor_name:
                    target_col = col
                    break
            else:
                return None, None

        # Get timestamps (first column) and values
        timestamps = self.df.iloc[:, 0]
        values = self.df[target_col]
        
        # Filter by time range if provided
        mask = (~np.isnan(values))
        if start_time is not None:
            mask = mask & (timestamps >= start_time)
        if end_time is not None:
            mask = mask & (timestamps <= end_time)
            
        return timestamps[mask], values[mask]

    def detect_anomalies_zscore(self, device_id, sensor_name, threshold=3, start_time=None, end_time=None):
        """Detect anomalies using Z-score method."""
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 2:
            return pd.DataFrame()

        mean = values.mean()
        std = values.std()
        
        if std == 0:
            return pd.DataFrame()

        z_scores = (values - mean).abs() / std
        anomalies_mask = z_scores > threshold
        
        result = pd.DataFrame({
            'timestamp': ts[anomalies_mask],
            'value': values[anomalies_mask]
        })
        return result

    def get_decision_recommendation(self, device_id, sensor_name, anomaly_count, forecast_trend):
        """Generate a decision recommendation based on current state."""
        unit = self.units.get(f"{device_id}_{sensor_name}", "")
        
        if anomaly_count > 10:
            return f"🚨 CRITICAL: High frequency of anomalies detected for {sensor_name}. Immediate inspection required. Possible sensor failure or operational instability."
        elif anomaly_count > 0:
            return f"⚠️ WARNING: {anomaly_count} anomalies detected. Monitor {sensor_name} closely. Check correlation with other sensors of {device_id}."
        
        if forecast_trend > 0.05:
            return f"📈 NOTICE: Upward trend predicted for {sensor_name}. Ensure operational limits ({unit}) are not exceeded in the next cycle."
        elif forecast_trend < -0.05:
            return f"📉 NOTICE: Downward trend predicted. Verify if this matches planned operational changes for {device_id}."
            
        return f"✅ STABLE: {sensor_name} is operating within normal parameters. No immediate action required."

    def detect_anomalies_iforest(self, device_id, sensor_name, contamination=0.05, start_time=None, end_time=None):
        """Detect anomalies using Isolation Forest."""
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 10:
            return pd.DataFrame()

        # Prepare data for IForest
        X = values.values.reshape(-1, 1)
        
        model = IsolationForest(contamination=contamination, random_state=42)
        preds = model.fit_predict(X)
        
        # -1 indicates anomaly
        anomalies_mask = preds == -1
        
        result = pd.DataFrame({
            'timestamp': ts[anomalies_mask],
            'value': values[anomalies_mask]
        })
        return result

    def forecast_holt_winters(self, device_id, sensor_name, n_periods=24, start_time=None, end_time=None):
        """Forecast using Holt-Winters with Seasonality and Confidence Intervals."""
        ts, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None or len(values) < 30:
            return pd.DataFrame()

        # Try to detect seasonality (simplified for demo: use 12 or 24 if enough data)
        seasonal_p = 12 if len(values) > 24 else None
        
        try:
            model = ExponentialSmoothing(
                values.values, 
                trend='add', 
                seasonal='add' if seasonal_p else None, 
                seasonal_periods=seasonal_p
            )
            fit = model.fit()
            forecast_values = fit.forecast(n_periods)
            
            # Calculate simple confidence intervals based on residual standard deviation
            resid_std = np.std(fit.resid)
            upper_bound = forecast_values + (1.96 * resid_std)
            lower_bound = forecast_values - (1.96 * resid_std)
            
        except:
            # Fallback to simple if seasonal fails
            model = ExponentialSmoothing(values.values, trend='add')
            fit = model.fit()
            forecast_values = fit.forecast(n_periods)
            resid_std = np.std(fit.resid)
            upper_bound = forecast_values + (1.96 * resid_std)
            lower_bound = forecast_values - (1.96 * resid_std)

        # Project timestamps
        last_ts = ts.iloc[-1]
        avg_interval = np.mean(np.diff(ts.tail(10))) if len(ts) > 1 else 1
        forecast_ts = [last_ts + (i * avg_interval) for i in range(1, n_periods + 1)]
        
        return pd.DataFrame({
            'timestamp': forecast_ts,
            'value': forecast_values,
            'upper': upper_bound,
            'lower': lower_bound
        })

    def get_correlations(self, device_id):
        """Calculate correlations for all sensors in a device."""
        device_cols = [col for col in self.df.columns if col[0] == device_id]
        if not device_cols:
            return pd.DataFrame()

        device_df = self.df[device_cols]
        device_df.columns = [col[1] for col in device_df.columns]
        
        return device_df.corr()

    def get_summary(self, device_id, sensor_name, start_time=None, end_time=None):
        _, values = self.get_timeseries_data(device_id, sensor_name, start_time, end_time)
        if values is None:
            return {}
        return values.describe().to_dict()
