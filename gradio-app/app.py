import gradio as gr
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from analytics_v3 import AdvancedAnalytics, get_display_name
import os

# Initialize Analytics
data_path = os.path.join(os.path.dirname(__file__), 'dataset/data-large.csv')
analytics = AdvancedAnalytics(data_path)

def parse_date_to_ts(date_input):
    if date_input is None: return None
    try:
        if isinstance(date_input, (int, float)): return float(date_input)
        if isinstance(date_input, str) and date_input.replace('.','',1).isdigit(): return float(date_input)
        return pd.to_datetime(date_input).timestamp()
    except: return None

def create_stats_html(summary, unit=""):
    if not summary: return "<p>No data</p>"
    return f"""
    <div style='display: flex; flex-direction: column; gap: 10px; font-family: "Times New Roman", Times, serif;'>
        <div style='background: #ffffff; padding: 12px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0,0,0,0.05); text-align: center;'>
            <p style='margin:0; color: #64748b; font-size: 0.75rem; font-weight: bold;'>AVERAGE</p>
            <h2 style='margin:5px 0; color: #1e40af;'>{summary.get('mean', 0):.2f} <span style='font-size: 0.8rem; color: #64748b;'>{unit}</span></h2>
        </div>
        <div style='background: #ffffff; padding: 12px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0,0,0,0.05); text-align: center;'>
            <p style='margin:0; color: #64748b; font-size: 0.75rem; font-weight: bold;'>MAXIMUM</p>
            <h2 style='margin:5px 0; color: #b91c1c;'>{summary.get('max', 0):.2f} <span style='font-size: 0.8rem; color: #64748b;'>{unit}</span></h2>
        </div>
        <div style='background: #ffffff; padding: 12px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0,0,0,0.05); text-align: center;'>
            <p style='margin:0; color: #64748b; font-size: 0.75rem; font-weight: bold;'>STANDARD DEVIATION</p>
            <h2 style='margin:5px 0; color: #15803d;'>{summary.get('std', 0):.2f} <span style='font-size: 0.8rem; color: #64748b;'>{unit}</span></h2>
        </div>
    </div>
    """

def update_dashboard(device, sensor, threshold, sys_threshold, f_val, f_unit, show_anomalies, start_date, end_date):
    start_ts = parse_date_to_ts(start_date)
    end_ts = parse_date_to_ts(end_date)
    unit = analytics.units.get(f"{device}_{sensor}", "")
    display_sensor = get_display_name(sensor)
    
    # 1. Main Plot
    ts, values = analytics.get_timeseries_data(device, sensor, start_ts, end_ts)
    if values is None or len(values) == 0:
        return go.Figure().update_layout(title="No data found"), "", "", go.Figure(), "", go.Figure()

    avg_interval = np.mean(np.diff(ts.tail(10))) if len(ts) > 1 else 3600
    seconds_map = {"Hours": 3600, "Days": 86400, "Months": 2592000, "Years": 31536000}
    
    # Smart Resampling Logic
    resample_rule = None
    if f_unit == "Years":
        resample_rule = "1d"
        actual_n_periods = int(f_val * 365)
    elif f_unit == "Months":
        resample_rule = "6h"
        actual_n_periods = int(f_val * 30 * 4) 
    elif f_unit == "Days":
        resample_rule = "1h"
        actual_n_periods = int(f_val * 24)
    else:
        actual_n_periods = int(f_val * seconds_map.get(f_unit, 3600) / avg_interval)

    n_periods = int(min(max(actual_n_periods, 5), 5000))
    
    anomalies = analytics.detect_anomalies_zscore(device, sensor, threshold, start_ts, end_ts)
    forecast = analytics.forecast_lightgbm(device, sensor, n_periods, start_ts, end_ts, resample_rule=resample_rule)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pd.to_datetime(ts, unit='s'), y=values, name='Historical', line=dict(color='#1e40af', width=2)))
    if show_anomalies and not anomalies.empty:
        fig.add_trace(go.Scatter(x=pd.to_datetime(anomalies['timestamp'], unit='s'), y=anomalies['value'], name='Anomaly', mode='markers', marker=dict(color='#ef4444', size=8, line=dict(color='white', width=1))))
    if not forecast.empty:
        f_ts = pd.to_datetime(forecast['timestamp'], unit='s')
        fig.add_trace(go.Scatter(x=list(f_ts) + list(f_ts)[::-1], y=list(forecast['upper']) + list(forecast['lower'])[::-1], fill='toself', fillcolor='rgba(245, 158, 11, 0.1)', line=dict(color='rgba(0,0,0,0)'), name='Confidence Band'))
        fig.add_trace(go.Scatter(x=f_ts, y=forecast['value'], name='AI Forecast', line=dict(color='#f59e0b', width=3)))
        
        # Highlight Future Anomalies
        future_anomalies = forecast[forecast['z_score'].abs() > threshold]
        if not future_anomalies.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(future_anomalies['timestamp'], unit='s'), 
                y=future_anomalies['value'], 
                name='Future Risk', 
                mode='markers', 
                marker=dict(color='#dc2626', size=10, symbol='x-thin', line=dict(width=2))
            ))
            
        fig.add_vline(x=pd.to_datetime(ts.iloc[-1], unit='s'), line_dash="dot", line_color="#94a3b8")

    # Dynamic X-axis range calculation
    min_x = pd.to_datetime(ts.iloc[0], unit='s') if not ts.empty else None
    # Calculate max_x based on the intended forecast end time to ensure full visibility
    if not forecast.empty:
        max_x = pd.to_datetime(forecast['timestamp'].iloc[-1], unit='s')
    elif not ts.empty:
        max_x = pd.to_datetime(ts.iloc[-1], unit='s')
    else:
        max_x = None

    fig.update_layout(
        template='plotly_white', 
        title=dict(text=f"📊 ANALYSIS: {device} - {display_sensor}", font=dict(size=18, family="Times New Roman")), 
        margin=dict(t=50, b=30, l=40, r=40), 
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(family="Times New Roman")),
        font=dict(family="Times New Roman"),
        xaxis=dict(
            type='date',
            range=[min_x, max_x] if min_x and max_x else None,
            autorange=False # Force use the calculated range
        )
    )

    # 2. Decision Support
    trend = (forecast['value'].iloc[-1] - values.iloc[-1]) / (values.iloc[-1] if values.iloc[-1] != 0 else 1) if not forecast.empty else 0
    
    # Calculate future risk
    future_anomalies_df = forecast[forecast['z_score'].abs() > threshold] if not forecast.empty else pd.DataFrame()
    risk_count = len(future_anomalies_df)
    rec = analytics.get_decision_recommendation(device, sensor, len(anomalies), trend)
    
    risk_md = ""
    if risk_count > 0:
        first_risk_ts = future_anomalies_df['timestamp'].iloc[0]
        first_risk_time = pd.to_datetime(first_risk_ts, unit='s').strftime('%Y-%m-%d %H:%M')
        risk_md = f"\n\n🚨 **FUTURE RISK WARNING:** The forecast predicts that the metric will exceed the safe threshold starting from **{first_risk_time}**.\n👉 *Please schedule personnel for inspection and maintenance before this time to prevent system disruption.*"

    decision_md = f"""
    ### {rec['status']}
    **Reason:** {rec['reason']}
    
    **Objective:** {rec['objective']}
    
    **Recommended Action:** 
    - {rec['action']} {risk_md}
    """

    # 3. Stats & Correlations
    stats_html = create_stats_html(values.describe().to_dict(), unit)
    top_corrs = analytics.get_top_correlations(device)
    corr_md = "#### 🔍 Key Correlations:\n" + ("\n".join(top_corrs) if top_corrs else "No significant correlations found.")
    
    corrs = analytics.get_correlations(device)
    display_cols = [get_display_name(c) for c in corrs.columns]
    corr_fig = go.Figure(data=go.Heatmap(z=corrs.values, x=display_cols, y=display_cols, colorscale='RdBu_r', zmid=0))
    corr_fig.update_layout(template='plotly_white', height=400, margin=dict(t=30, b=30, l=30, r=30), font=dict(family="Times New Roman"))

    system_anomalies = analytics.detect_system_anomalies(device, contamination=sys_threshold/100, start_time=start_ts, end_time=end_ts)
    sys_fig = go.Figure()
    if not system_anomalies.empty:
        sys_fig.add_trace(go.Scatter(x=pd.to_datetime(system_anomalies.iloc[:,0], unit='s'), y=[1]*len(system_anomalies), mode='markers', name='System Events', marker=dict(color='#7c3aed', symbol='diamond', size=10, opacity=0.6)))
    sys_fig.update_layout(template='plotly_white', title=dict(text="Multivariate System Health (Outlier Detection)", font=dict(family="Times New Roman")), yaxis=dict(visible=False), height=150, margin=dict(t=30, b=10), font=dict(family="Times New Roman"))

    return fig, stats_html, decision_md, corr_fig, corr_md, sys_fig

custom_css = """
    body, .gradio-container, .markdown-text, button, input, select, textarea {
        font-family: "Times New Roman", Times, serif !important;
    }
    .highlight-module {
        border: 2px solid #1e40af !important;
        border-radius: 15px !important;
        padding: 15px !important;
        background-color: #f8fafc !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06) !important;
    }
    .plot-container {
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
"""

with gr.Blocks() as demo:
    gr.Markdown("# 🏢 IOT Surveillance Dashboard")
    
    with gr.Row():
        with gr.Column(scale=1, elem_classes=["highlight-module"]):
            with gr.Group():
                gr.Markdown("### 📡 Equipment & Sensors")
                device_input = gr.Dropdown(choices=analytics.get_devices(), value=analytics.get_devices()[0], label="Equipment")
                sensor_input = gr.Dropdown(choices=[(get_display_name(s), s) for s in analytics.get_sensors(analytics.get_devices()[0])], label="Sensor")
            with gr.Group():
                gr.Markdown("### 📅 Analysis Time Range")
                start_date = gr.DateTime(label="From Date", value="2013-06-01 00:00:00")
                end_date = gr.DateTime(label="To Date", value="2014-06-12 23:59:59")
            with gr.Group():
                gr.Markdown("### 🤖 AI Forecast Configuration")
                with gr.Row():
                    f_val_input = gr.Number(value=1, label="Forecast Horizon", precision=0)
                    f_unit_input = gr.Dropdown(choices=["Months", "Years", "Days", "Hours"], value="Months", label="Unit")
                threshold_input = gr.Slider(minimum=1, maximum=5, value=3, step=0.5, label="Anomaly Sensitivity")
                sys_threshold_input = gr.Slider(minimum=0.1, maximum=10, value=1, step=0.1, label="System Sensitivity (%)")
                show_anomalies_toggle = gr.Checkbox(value=True, label="Show Anomaly Points")

        with gr.Column(scale=3):
            with gr.Group(elem_classes=["highlight-module"]):
                main_plot = gr.Plot(elem_classes=["plot-container"])
                sys_health_plot = gr.Plot(elem_classes=["plot-container"])
            with gr.Row():
                with gr.Column(scale=2, elem_classes=["highlight-module"]):
                    decision_box = gr.Markdown(label="Recommendation")
                with gr.Column(scale=1, elem_classes=["highlight-module"]):
                    summary_html = gr.HTML(label="Statistics")

    with gr.Row():
        with gr.Column(scale=2, elem_classes=["highlight-module"]):
            corr_plot = gr.Plot(label="Correlation Matrix", elem_classes=["plot-container"])
        with gr.Column(scale=1, elem_classes=["highlight-module"]):
            corr_info = gr.Markdown(label="Correlation Explanation")

    # Dynamic Sensor Update
    device_input.change(lambda d: gr.update(choices=[(get_display_name(s), s) for s in analytics.get_sensors(d)], value=analytics.get_sensors(d)[0]), inputs=device_input, outputs=sensor_input)
    
    # Dashboard Updates
    inputs = [device_input, sensor_input, threshold_input, sys_threshold_input, f_val_input, f_unit_input, show_anomalies_toggle, start_date, end_date]
    outputs = [main_plot, summary_html, decision_box, corr_plot, corr_info, sys_health_plot]
    
    # Use both change and input events for the dates to ensure sync
    for inp in inputs:
        inp.change(update_dashboard, inputs=inputs, outputs=outputs)
    
    demo.load(update_dashboard, inputs=inputs, outputs=outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7862, theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="blue"), css=custom_css)
