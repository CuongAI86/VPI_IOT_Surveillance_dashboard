import React, { useState, useEffect, useMemo } from 'react';
import axios from 'axios';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Scatter, ComposedChart, Cell
} from 'recharts';
import { 
  Activity, AlertTriangle, BarChart3, Database, HardDrive, RefreshCw, ChevronRight, Gauge
} from 'lucide-react';

const API_BASE = 'http://localhost:5000';

interface DataPoint {
  timestamp: number;
  value: number;
}

interface Anomaly {
  timestamp: number;
  value: number;
  z_score: number;
}

function App() {
  const [devices, setDevices] = useState<string[]>([]);
  const [selectedDevice, setSelectedDevice] = useState<string>('');
  const [sensors, setSensors] = useState<string[]>([]);
  const [selectedSensor, setSelectedSensor] = useState<string>('');
  
  const [data, setData] = useState<DataPoint[]>([]);
  const [anomalies, setAnomalies] = useState<Anomaly[]>([]);
  const [forecast, setForecast] = useState<DataPoint[]>([]);
  const [correlations, setCorrelations] = useState<any>({});
  const [summary, setSummary] = useState<any>({});
  const [loading, setLoading] = useState(false);
  const [unit, setUnit] = useState('');

  // Initialization
  useEffect(() => {
    axios.get(`${API_BASE}/devices`).then(res => {
      setDevices(res.data);
      if (res.data.length > 0) setSelectedDevice(res.data[0]);
    });
  }, []);

  // Fetch sensors when device changes
  useEffect(() => {
    if (selectedDevice) {
      axios.get(`${API_BASE}/sensors?deviceid=${selectedDevice}`).then(res => {
        setSensors(res.data);
        if (res.data.length > 0) setSelectedSensor(res.data[0]);
      });
    }
  }, [selectedDevice]);

  // Fetch data when device/sensor changes
  useEffect(() => {
    if (selectedDevice && selectedSensor) {
      setLoading(true);
      
      const fetchData = async () => {
        try {
          const [tsRes, anomalyRes, corrRes, summaryRes, forecastRes] = await Promise.all([
            axios.get(`${API_BASE}/timeseries?deviceid=${selectedDevice}&sensor=${selectedSensor}`),
            axios.get(`${API_BASE}/analytics/anomalies?deviceid=${selectedDevice}&sensor=${selectedSensor}`),
            axios.get(`${API_BASE}/analytics/correlations?deviceid=${selectedDevice}`),
            axios.get(`${API_BASE}/analytics/summary?deviceid=${selectedDevice}&sensor=${selectedSensor}`),
            axios.get(`${API_BASE}/analytics/forecast?deviceid=${selectedDevice}&sensor=${selectedSensor}`)
          ]);

          setData(tsRes.data.datapoints);
          setUnit(tsRes.data.unit);
          setAnomalies(anomalyRes.data.anomalies);
          setCorrelations(corrRes.data.correlations);
          setSummary(summaryRes.data.summary);
          setForecast(forecastRes.data.forecast);
        } catch (error) {
          console.error("Error fetching data:", error);
        } finally {
          setLoading(false);
        }
      };

      fetchData();
    }
  }, [selectedDevice, selectedSensor]);

  const chartData = useMemo(() => {
    const historical = data.map(p => {
      const isAnomaly = anomalies.some(a => a.timestamp === p.timestamp);
      return {
        ...p,
        timeLabel: new Date(p.timestamp * 1000).toLocaleTimeString(),
        anomalyValue: isAnomaly ? p.value : null,
        type: 'historical'
      };
    });

    const predictions = forecast.map(p => ({
      ...p,
      timeLabel: new Date(p.timestamp * 1000).toLocaleTimeString(),
      forecastValue: p.value,
      type: 'forecast'
    }));

    // Add a bridge point to connect historical and forecast
    if (historical.length > 0 && predictions.length > 0) {
      const lastPoint = historical[historical.length - 1];
      predictions.unshift({
        ...lastPoint,
        forecastValue: lastPoint.value,
        type: 'forecast'
      });
    }

    return [...historical, ...predictions];
  }, [data, anomalies, forecast]);

  const correlationList = useMemo(() => {
    if (!correlations[selectedSensor]) return [];
    return Object.entries(correlations[selectedSensor])
      .filter(([name]) => name !== selectedSensor)
      .map(([name, score]) => ({
        sensor: name,
        score: score as number,
        absScore: Math.abs(score as number)
      }))
      .sort((a, b) => b.absScore - a.absScore);
  }, [correlations, selectedSensor]);

  return (
    <div className="min-h-screen bg-background p-6">
      {/* Header */}
      <header className="glass rounded-2xl p-6 mb-8 flex flex-col md:flex-row justify-between items-center gap-4">
        <div className="flex items-center gap-4">
          <div className="bg-primary/20 p-3 rounded-xl">
            <Activity className="text-primary w-8 h-8" />
          </div>
          <div>
            <h1 className="text-2xl font-bold bg-gradient-to-r from-white to-secondary bg-clip-text text-transparent">
              SLB IIoT Intelligent Surveillance
            </h1>
            <p className="text-secondary text-sm">Real-time Anomaly Detection & Insights</p>
          </div>
        </div>

        <div className="flex gap-4">
          <div className="flex flex-col gap-1">
            <label className="text-xs text-secondary uppercase tracking-wider">Device</label>
            <select 
              value={selectedDevice} 
              onChange={(e) => setSelectedDevice(e.target.value)}
              className="bg-surface border border-secondary/20 rounded-lg px-4 py-2 text-sm focus:ring-2 focus:ring-primary outline-none"
            >
              {devices.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label className="text-xs text-secondary uppercase tracking-wider">Sensor</label>
            <select 
              value={selectedSensor} 
              onChange={(e) => setSelectedSensor(e.target.value)}
              className="bg-surface border border-secondary/20 rounded-lg px-4 py-2 text-sm focus:ring-2 focus:ring-primary outline-none"
            >
              {sensors.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
        </div>
      </header>

      {/* Grid Layout */}
      <main className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        
        {/* Left Stats */}
        <div className="lg:col-span-1 flex flex-col gap-6">
          <div className="glass rounded-2xl p-6">
            <div className="flex items-center gap-3 mb-4">
              <Database className="text-primary w-5 h-5" />
              <h2 className="font-semibold">Summary Stats</h2>
            </div>
            <div className="space-y-4">
              <div className="flex justify-between items-center">
                <span className="text-secondary text-sm">Mean</span>
                <span className="font-mono text-white">{summary?.mean?.toFixed(2)} {unit}</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-secondary text-sm">Standard Dev</span>
                <span className="font-mono text-white">{summary?.std?.toFixed(2)}</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-secondary text-sm">Min / Max</span>
                <span className="font-mono text-white">{summary?.min?.toFixed(1)} / {summary?.max?.toFixed(1)}</span>
              </div>
            </div>
          </div>

          <div className={`glass rounded-2xl p-6 transition-all duration-500 ${anomalies.length > 0 ? 'border-danger/50 bg-danger/5' : ''}`}>
            <div className="flex items-center gap-3 mb-4">
              <AlertTriangle className={`${anomalies.length > 0 ? 'text-danger animate-pulse' : 'text-success'} w-5 h-5`} />
              <h2 className="font-semibold">Health Status</h2>
            </div>
            <div className="text-center py-4">
              <div className={`text-4xl font-bold mb-1 ${anomalies.length > 0 ? 'text-danger' : 'text-success'}`}>
                {anomalies.length}
              </div>
              <div className="text-secondary text-sm">Anomalies Detected</div>
            </div>
            {anomalies.length > 0 && (
              <div className="mt-4 p-3 bg-danger/10 rounded-lg text-xs text-danger border border-danger/20">
                Critical threshold exceeded. Check sensors ESP02 and ESP03.
              </div>
            )}
          </div>

          <div className="glass rounded-2xl p-6 flex-1 overflow-hidden flex flex-col">
            <div className="flex items-center gap-3 mb-4">
              <BarChart3 className="text-primary w-5 h-5" />
              <h2 className="font-semibold">Correlations</h2>
            </div>
            <div className="flex-1 overflow-y-auto pr-2 space-y-4">
              {correlationList.map(corr => (
                <div key={corr.sensor} className="space-y-1">
                  <div className="flex justify-between text-xs mb-1">
                    <span className="truncate max-w-[120px] text-secondary">{corr.sensor}</span>
                    <span className="font-mono">{corr.score.toFixed(2)}</span>
                  </div>
                  <div className="h-1.5 bg-secondary/10 rounded-full overflow-hidden">
                    <div 
                      className={`h-full rounded-full ${corr.score > 0 ? 'bg-primary' : 'bg-orange-500'}`}
                      style={{ width: `${corr.absScore * 100}%` }}
                    ></div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Center/Right Chart & Analysis */}
        <div className="lg:col-span-3 flex flex-col gap-6">
          <div className="glass rounded-2xl p-6 min-h-[450px] flex flex-col">
            <div className="flex justify-between items-center mb-6">
              <div className="flex items-center gap-3">
                <Gauge className="text-primary w-5 h-5" />
                <h2 className="font-semibold">Real-time Visualization</h2>
              </div>
              <div className="flex items-center gap-4 text-xs">
                <div className="flex items-center gap-1.5">
                  <div className="w-3 h-3 rounded-full bg-primary"></div>
                  <span className="text-secondary">Normal</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <div className="w-3 h-3 rounded-full bg-danger"></div>
                  <span className="text-secondary">Anomaly</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <div className="w-3 h-1 border-t-2 border-dashed border-primary"></div>
                  <span className="text-secondary">Forecast</span>
                </div>
              </div>
            </div>

            <div className="flex-1 w-full">
              {loading ? (
                <div className="h-full flex items-center justify-center">
                  <RefreshCw className="animate-spin text-primary w-10 h-10" />
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
                    <XAxis 
                      dataKey="timestamp" 
                      hide
                    />
                    <YAxis 
                      domain={['auto', 'auto']}
                      stroke="#64748b"
                      fontSize={12}
                      tickFormatter={(val) => val.toFixed(1)}
                    />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: '8px' }}
                      itemStyle={{ color: '#fff' }}
                    />
                    <Line 
                      type="monotone" 
                      dataKey="value" 
                      stroke="#3b82f6" 
                      strokeWidth={2} 
                      dot={false}
                      activeDot={{ r: 6, fill: '#3b82f6' }}
                    />
                    <Line 
                      type="monotone" 
                      dataKey="forecastValue" 
                      stroke="#3b82f6" 
                      strokeWidth={2} 
                      strokeDasharray="5 5"
                      dot={false}
                    />
                    <Scatter dataKey="anomalyValue" fill="#ef4444" />
                  </ComposedChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="glass rounded-2xl p-6">
              <h3 className="text-sm font-semibold text-secondary uppercase tracking-wider mb-4">Latest Anomalies</h3>
              <div className="space-y-3">
                {anomalies.slice(-3).reverse().map((a, i) => (
                  <div key={i} className="flex items-center justify-between p-3 bg-white/5 rounded-xl border border-white/5">
                    <div className="flex items-center gap-3">
                      <div className="w-2 h-2 rounded-full bg-danger"></div>
                      <span className="text-sm">{new Date(a.timestamp * 1000).toLocaleTimeString()}</span>
                    </div>
                    <span className="text-danger font-mono text-sm">{a.value.toFixed(2)}</span>
                  </div>
                ))}
                {anomalies.length === 0 && <p className="text-secondary text-sm italic">No anomalies detected in the current window.</p>}
              </div>
            </div>
            
            <div className="glass rounded-2xl p-6 flex flex-col justify-between">
              <div>
                <h3 className="text-sm font-semibold text-secondary uppercase tracking-wider mb-2">Surveillance Note</h3>
                <p className="text-sm text-secondary leading-relaxed">
                  Based on statistical analysis, the sensor <strong>{selectedSensor}</strong> is currently 
                  {anomalies.length > 5 ? ' showing signs of critical instability.' : ' operating within normal parameters.'}
                  Correlations suggest monitoring of <strong>{correlationList[0]?.sensor}</strong> as a secondary indicator.
                </p>
              </div>
              <button className="mt-4 w-full py-2 bg-primary/10 hover:bg-primary/20 text-primary rounded-xl text-sm font-medium transition-colors flex items-center justify-center gap-2">
                Generate Report <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
