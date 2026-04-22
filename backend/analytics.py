import pandas as pd
import numpy as np

class AnalyticsManager:
    def __init__(self, data_loader):
        self.loader = data_loader

    def detect_anomalies(self, device_id, sensor_name, threshold=3):
        """Detect anomalies using Z-score method."""
        df = self.loader.get_df()
        
        # Find the specific column
        target_col = None
        for col in df.columns:
            if col[0] == device_id and col[1] == sensor_name:
                target_col = col
                break
        
        if target_col is None:
            return []

        series = df[target_col].dropna()
        if len(series) < 2:
            return []

        mean = series.mean()
        std = series.std()
        
        if std == 0:
            return []

        z_scores = (series - mean).abs() / std
        anomalies_mask = z_scores > threshold
        
        anomaly_indices = series.index[anomalies_mask]
        timestamps = df.iloc[anomaly_indices, 0].values
        values = df.loc[anomaly_indices, target_col].values
        
        return [{"timestamp": int(t), "value": float(v), "z_score": float(z)} 
                for t, v, z in zip(timestamps, values, z_scores[anomalies_mask])]

    def calculate_correlations(self, device_id):
        """Calculate correlation matrix for all sensors of a device."""
        df = self.loader.get_df()
        
        # Get all columns for this device
        device_cols = [col for col in df.columns if col[0] == device_id]
        if not device_cols:
            return {}

        device_df = df[device_cols]
        # Rename columns to just sensor names for the matrix
        device_df.columns = [col[1] for col in device_df.columns]
        
        corr_matrix = device_df.corr().fillna(0)
        
        return corr_matrix.to_dict()

    def get_summary_stats(self, device_id, sensor_name):
        """Get summary statistics for a specific sensor."""
        df = self.loader.get_df()
        
        target_col = None
        for col in df.columns:
            if col[0] == device_id and col[1] == sensor_name:
                target_col = col
                break
        
        if target_col is None:
            return {}

        series = df[target_col].dropna()
        if len(series) == 0:
            return {}

        return {
            "count": int(series.count()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "q1": float(series.quantile(0.25)),
            "q2": float(series.quantile(0.50)),
            "q3": float(series.quantile(0.75))
        }

    def predict_next(self, device_id, sensor_name, n_points=10):
        """Predict the next n points using simple linear regression on the last window."""
        df = self.loader.get_df()
        
        target_col = None
        for col in df.columns:
            if col[0] == device_id and col[1] == sensor_name:
                target_col = col
                break
        
        if target_col is None:
            return []

        series = df[target_col].dropna().tail(50) # Use last 50 points for trend
        if len(series) < 5:
            return []

        # Simple linear regression: y = mx + c
        y = series.values
        x = np.arange(len(y))
        
        m, c = np.polyfit(x, y, 1)
        
        # Predict next n points
        last_timestamp = df.iloc[series.index[-1], 0]
        # Assume average interval from last 10 points
        intervals = np.diff(df.iloc[series.index[-10:], 0])
        avg_interval = np.mean(intervals) if len(intervals) > 0 else 1
        
        predictions = []
        for i in range(1, n_points + 1):
            pred_val = m * (len(y) + i - 1) + c
            pred_time = last_timestamp + (i * avg_interval)
            predictions.append({
                "timestamp": int(pred_time),
                "value": float(pred_val)
            })
            
        return predictions
