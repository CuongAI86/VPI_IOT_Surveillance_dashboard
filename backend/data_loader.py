import pandas as pd
import numpy as np
import json

class DataLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.equipments = []
        self.sensors_per_equipment = {}
        self.load_data()

    def load_data(self):
        # Read the 3-row header CSV
        self.df = pd.read_csv(self.file_path, header=[0, 1, 2])
        
        # Original columns are (Equipment, Sensor, Unit)
        # Column 0 is the timestamp column (Unnamed: 0_level_0, Unnamed: 0_level_1, Unnamed: 0_level_2)
        
        # Store metadata
        cols = self.df.columns
        self.equipments = list(set([c[0] for c in cols if not c[0].startswith('Unnamed')]))
        
        for eq in self.equipments:
            self.sensors_per_equipment[eq] = [c[1] for c in cols if c[0] == eq]

    def get_devices(self):
        return self.equipments

    def get_sensors(self, device_id):
        return self.sensors_per_equipment.get(device_id, [])

    def get_timeseries(self, device_id, sensor_name):
        # Find the specific column
        target_col = None
        unit = ""
        for col in self.df.columns:
            if col[0] == device_id and col[1] == sensor_name:
                target_col = col
                unit = col[2]
                break
        
        if target_col is None:
            return None

        # Get timestamps (first column) and values
        timestamps = self.df.iloc[:, 0].values
        values = self.df[target_col].values
        
        # Combine into list of dicts
        datapoints = []
        # Optimization: Use numpy for faster iteration if needed, but for now:
        # Handle NaNs: skip them or replace with None
        mask = ~np.isnan(values)
        valid_timestamps = timestamps[mask]
        valid_values = values[mask]
        
        datapoints = [{"timestamp": int(t), "value": float(v)} for t, v in zip(valid_timestamps, valid_values)]
        
        return {
            "equipment": device_id,
            "sensor": sensor_name,
            "unit": unit,
            "datapoints": datapoints
        }

    def get_df(self):
        return self.df
