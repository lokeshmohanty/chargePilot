"""Streamlit App: EV Charging Optimizer + Dashboard.

Combined user-facing app and infrastructure planning dashboard.
"""

import streamlit as st
import requests
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="⚡ EV Charging Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 1rem; max-width: 1400px; }
    .stMetric { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                padding: 1rem; border-radius: 12px; border: 1px solid #0f3460; }
    .stMetric label { color: #e0e0e0 !important; }
    .stMetric [data-testid="stMetricValue"] { color: #00d4ff !important; font-size: 1.4rem !important; }
    h1 { color: #00d4ff; }
    h2, h3 { color: #7b68ee; }
    .station-card { background: linear-gradient(135deg, #0f3460, #16213e);
                    border: 1px solid #533483; border-radius: 12px;
                    padding: 1.2rem; margin: 0.5rem 0; }
    div[data-testid="stSidebar"] { background: linear-gradient(180deg, #0a0a23 0%, #1a1a2e 100%); }
</style>
""", unsafe_allow_html=True)


def api_get(endpoint: str):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error ({endpoint}): {e}")
        return None


def api_post(endpoint: str, data: dict = None):
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=data or {}, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error ({endpoint}): {e}")
        return None


# ── Sidebar Navigation ───────────────────────────────────────────────────────
st.sidebar.title("⚡ EV Charge Optimizer")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🔌 Find Charger", "📊 Dashboard", "🏗️ Infrastructure", "🔬 Simulation"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
health = api_get("/health")
if health and health.get("initialized"):
    st.sidebar.success("✅ Backend Online")
else:
    st.sidebar.error("❌ Backend Offline")
    st.sidebar.info("Start: `uvicorn backend.main:app`")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: Find Charger (User App)
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔌 Find Charger":
    st.title("⚡ Find Your Optimal Charger")
    st.markdown("Get personalized charging station recommendations based on your location, battery level, and destination.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 📍 Your Details")
        loc_x = st.slider("Location X (km)", 0.0, 50.0, 25.0, 0.5)
        loc_y = st.slider("Location Y (km)", 0.0, 50.0, 25.0, 0.5)
        battery = st.slider("Battery Level", 5, 95, 30, 5, format="%d%%")
        capacity = st.selectbox("Battery Capacity", [40, 60, 75, 82, 100], index=1)

        has_dest = st.checkbox("I have a destination")
        dest_x, dest_y = None, None
        if has_dest:
            dest_x = st.slider("Destination X (km)", 0.0, 50.0, 40.0, 0.5)
            dest_y = st.slider("Destination Y (km)", 0.0, 50.0, 40.0, 0.5)

        search = st.button("🔍 Find Stations", type="primary", use_container_width=True)

    with col2:
        if search:
            payload = {
                "location": {"x": loc_x, "y": loc_y},
                "battery_level": battery / 100.0,
                "battery_capacity_kwh": capacity,
            }
            if has_dest and dest_x is not None:
                payload["destination"] = {"x": dest_x, "y": dest_y}

            with st.spinner("Finding optimal stations..."):
                result = api_post("/recommend", payload)

            if result:
                st.markdown(f"### 🔋 Battery: {battery}% | Energy needed: **{result['energy_needed_kwh']} kWh**")
                st.info(result["explanation"])

                for i, station in enumerate(result["top_stations"]):
                    rank = ["🥇", "🥈", "🥉"][i]
                    with st.container():
                        st.markdown(f"""
                        <div class="station-card">
                            <h3>{rank} {station['name']}</h3>
                            <p>📍 Distance: <b>{station['distance_km']} km</b> | 
                            ⏱️ Wait: <b>{station['estimated_wait_min']} min</b> |
                            💰 Price: <b>${station['price_per_kwh']}/kWh</b></p>
                            <p>🔌 Type: {station['station_type']} | 
                            Available: {station['available_chargers']}/{station['total_chargers']} chargers</p>
                            <p>💡 {station['explanation']}</p>
                        </div>
                        """, unsafe_allow_html=True)

                # Map
                st.markdown("### 🗺️ Station Map")
                stations_data = api_get("/stations")
                if stations_data:
                    df = pd.DataFrame([{
                        "x": s["location"]["x"],
                        "y": s["location"]["y"],
                        "name": s["name"],
                        "type": s["station_type"],
                        "available": s["available_chargers"],
                        "size": 15,
                        "color": "Station",
                    } for s in stations_data])
                    user_row = pd.DataFrame([{
                        "x": loc_x, "y": loc_y, "name": "📍 You",
                        "type": "User", "available": 0, "size": 25, "color": "You",
                    }])
                    df = pd.concat([df, user_row], ignore_index=True)
                    for i, s in enumerate(result["top_stations"]):
                        rec_row = pd.DataFrame([{
                            "x": s["location"]["x"], "y": s["location"]["y"],
                            "name": f"⭐ #{i+1} {s['name']}",
                            "type": s["station_type"], "available": s["available_chargers"],
                            "size": 22, "color": "Recommended",
                        }])
                        df = pd.concat([df, rec_row], ignore_index=True)
                    fig = px.scatter(
                        df, x="x", y="y", color="color", size="size",
                        hover_name="name", hover_data=["type", "available"],
                        color_discrete_map={"Station": "#4a6fa5", "You": "#ff4444", "Recommended": "#00ff88"},
                        title="Charging Station Map",
                    )
                    fig.update_layout(plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                                      font_color="#e0e0e0", xaxis_title="X (km)",
                                      yaxis_title="Y (km)", height=500)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("### 👈 Enter your details and click **Find Stations**")
            stations_data = api_get("/stations")
            if stations_data:
                st.markdown(f"**{len(stations_data)} stations available in the network**")
                df = pd.DataFrame([{
                    "Name": s["name"],
                    "Type": s["station_type"],
                    "Available": f"{s['available_chargers']}/{s['total_chargers']}",
                    "Price": f"${s['price_per_kwh']}/kWh",
                    "Zone": s["zone"],
                } for s in stations_data])
                st.dataframe(df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: Dashboard  — fetch /compare ONCE via session_state
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.title("📊 Charging Network Dashboard")

    tab1, tab2, tab3 = st.tabs(["📈 Demand Analysis", "🏆 Policy Comparison", "🔮 Predictions"])

    # Single fetch, cached in session state
    if "dashboard_comparison" not in st.session_state:
        with st.spinner("Running policy comparison simulation…"):
            _comp = api_post("/compare")
        if _comp:
            st.session_state["dashboard_comparison"] = _comp

    comparison = st.session_state.get("dashboard_comparison")

    # ── Tab 1: Demand Analysis ────────────────────────────────────────────────
    with tab1:
        st.markdown("### Hourly Demand Pattern")

        if st.button("🔄 Refresh Data", key="refresh_demand"):
            with st.spinner("Refreshing…"):
                _comp = api_post("/compare")
            if _comp:
                st.session_state["dashboard_comparison"] = _comp
                comparison = _comp
                st.rerun()

        if comparison:
            opt  = comparison["optimized"]
            impr = comparison.get("improvements", {})
            wt_red = impr.get("avg_wait_time_reduction_%")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total EVs Served",       opt["total_evs"])
            col2.metric("Avg Wait (Optimized)",   f"{opt['avg_wait_time_min']:.1f} min")
            col3.metric("Avg Travel Distance",    f"{opt['avg_travel_distance_km']:.1f} km")
            if wt_red is not None:
                col4.metric("Wait Time Reduction", f"{wt_red}%", delta=f"↓{wt_red}%")
            else:
                col4.metric("Wait Time Reduction", "No congestion ✅")

            # Hourly demand bar chart
            hourly = comparison.get("optimized_hourly_demand") or {}
            if hourly:
                hours_sorted = sorted(hourly.keys(), key=lambda h: int(h))
                demands = [hourly[h] for h in hours_sorted]
                colors = [
                    "#ff6b6b" if int(h) in (8, 9, 17, 18, 19)
                    else "#ffd93d" if int(h) in (12, 13)
                    else "#45b7d1"
                    for h in hours_sorted
                ]
                fig = go.Figure(go.Bar(
                    x=[f"{int(h):02d}:00" for h in hours_sorted],
                    y=demands,
                    marker_color=colors,
                    hovertemplate="Hour: %{x}<br>Arrivals: %{y}<extra></extra>",
                ))
                fig.update_layout(
                    title="24-Hour EV Arrival Pattern (🔴=Peak, 🟡=Lunch, 🔵=Off-Peak)",
                    plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                    font_color="#e0e0e0",
                    xaxis_title="Hour of Day", yaxis_title="EV Arrivals",
                    height=380, showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Zone demand
            zone_demand = comparison.get("optimized_zone_demand") or {}
            if zone_demand:
                fig_z = px.pie(
                    names=list(zone_demand.keys()),
                    values=list(zone_demand.values()),
                    title="Demand Distribution by Zone",
                    color_discrete_sequence=px.colors.sequential.Turbo,
                    hole=0.4,
                )
                fig_z.update_layout(paper_bgcolor="#0a0a23", font_color="#e0e0e0", height=350)
                st.plotly_chart(fig_z, use_container_width=True)

    # ── Tab 2: Policy Comparison ──────────────────────────────────────────────
    with tab2:
        st.markdown("### Baseline vs Optimized Policy")
        if comparison:
            comp_df = pd.DataFrame([
                {**comparison["baseline"], "Policy": "🔴 Nearest (Baseline)"},
                {**comparison["optimized"], "Policy": "🟢 Multi-Factor (Optimized)"},
            ]).set_index("Policy")
            display_cols = ["total_evs", "avg_wait_time_min", "max_wait_time_min",
                            "avg_travel_distance_km", "load_imbalance"]
            st.dataframe(comp_df[display_cols].rename(columns={
                "total_evs": "Total EVs",
                "avg_wait_time_min": "Avg Wait (min)",
                "max_wait_time_min": "Max Wait (min)",
                "avg_travel_distance_km": "Avg Travel (km)",
                "load_imbalance": "Load Imbalance σ",
            }), use_container_width=True)

            metrics  = ["avg_wait_time_min", "max_wait_time_min", "avg_travel_distance_km", "load_imbalance"]
            m_labels = ["Avg Wait (min)", "Max Wait (min)", "Avg Travel (km)", "Load Imbalance σ"]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Baseline (Nearest)", x=m_labels,
                y=[comparison["baseline"][m] for m in metrics],
                marker_color="#e05a5a", opacity=0.85,
            ))
            fig.add_trace(go.Bar(
                name="Optimized (Multi-Factor)", x=m_labels,
                y=[comparison["optimized"][m] for m in metrics],
                marker_color="#5ae0a0", opacity=0.85,
            ))
            fig.update_layout(
                barmode="group", title="Policy Performance Comparison",
                plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                font_color="#e0e0e0", height=420,
                legend=dict(bgcolor="#161b22", bordercolor="#30363d"),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 📈 Key Improvements")
            imp = comparison.get("improvements", {})
            if imp:
                cols = st.columns(max(1, len(imp)))
                for col, (key, val) in zip(cols, imp.items()):
                    label = key.replace("_reduction_%", "").replace("_", " ").title()
                    col.metric(f"{label} Reduction", f"{val}%", delta=f"{val}% better")
            else:
                st.success("✅ No congestion under current load — both policies perform identically (zero wait time).")
        else:
            st.warning("No comparison data. Click Refresh Data in the Demand Analysis tab.")

    # ── Tab 3: Predictions ────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 🔮 Demand Prediction Heatmap")
        heatmap = api_get("/predict/heatmap")
        if heatmap:
            zones  = heatmap["zones"]
            hours  = heatmap["hours"]
            matrix = [heatmap["demand_matrix"][z] for z in zones]
            fig = px.imshow(
                matrix,
                x=[f"{h}:00" for h in hours],
                y=zones,
                color_continuous_scale="Turbo",
                labels={"x": "Hour", "y": "Zone", "color": "Predicted Demand"},
                title="Predicted Demand by Hour and Zone",
                text_auto=".1f",
            )
            fig.update_layout(plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                              font_color="#e0e0e0", height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Predictions not available yet — run /compare first.")

        st.markdown("### 🧠 Model Explainability")
        explanation = api_get("/predict/explain")
        if explanation and "top_features" in explanation:
            st.info(explanation.get("interpretation", ""))
            feat_df = pd.DataFrame(explanation["top_features"])
            fig = px.bar(
                feat_df, x="importance", y="feature", orientation="h",
                color="importance", color_continuous_scale="Viridis",
                title="Feature Importance", text_auto=".3f",
            )
            fig.update_layout(
                plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                font_color="#e0e0e0", height=350,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: Infrastructure Planning
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏗️ Infrastructure":
    st.title("🏗️ Infrastructure Planning")

    report = api_get("/plan/report")
    if report:
        summary = report.get("summary", {})
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Existing Stations",  summary.get("total_existing_stations", 0))
        col2.metric("Existing Chargers",  summary.get("total_existing_chargers", 0))
        col3.metric("Recommended New",    summary.get("recommended_new_stations", 0))
        col4.metric("Coverage Gaps",      summary.get("coverage_gap_areas", 0))

        # Coverage heatmap
        st.markdown("### 🗺️ Coverage Analysis")
        coverage = report.get("coverage_analysis", {})
        if coverage.get("coverage_grid"):
            grid = np.array(coverage["coverage_grid"])
            fig = px.imshow(
                grid, color_continuous_scale="RdYlGn_r",
                labels={"color": "Distance to Nearest Station (km)"},
                title="Geographic Coverage — Distance to Nearest Charging Station",
            )
            fig.update_layout(plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                              font_color="#e0e0e0", height=450)
            st.plotly_chart(fig, use_container_width=True)

        # Zone analysis table
        st.markdown("### 📊 Zone Analysis")
        zone_data = report.get("zone_analysis", {})
        if zone_data:
            zone_df = pd.DataFrame([{"Zone": z, **v} for z, v in zone_data.items()])
            st.dataframe(zone_df, use_container_width=True, hide_index=True)

        # Demand cluster map
        st.markdown("### 🎯 Demand Hotspots")
        clusters = report.get("demand_clusters", {})
        if clusters.get("clusters"):
            cl_df = pd.DataFrame(clusters["clusters"])
            fig = px.scatter(
                cl_df, x="center_x", y="center_y",
                size="ev_count", color="demand_intensity",
                color_continuous_scale="Hot",
                hover_data=["cluster_id", "ev_count"],
                title="Demand Cluster Centers (size ∝ EV count)",
            )
            stations = api_get("/stations")
            if stations:
                for s in stations:
                    fig.add_trace(go.Scatter(
                        x=[s["location"]["x"]], y=[s["location"]["y"]],
                        mode="markers",
                        marker=dict(size=8, color="#4a6fa5", symbol="square"),
                        name=s["name"], showlegend=False, hovertext=s["name"],
                    ))
            fig.update_layout(
                plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                font_color="#e0e0e0", height=500,
                xaxis_title="X (km)", yaxis_title="Y (km)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Recommendations
        st.markdown("### 🆕 New Station Recommendations")
        recs = report.get("recommendations", [])
        if recs:
            for i, rec in enumerate(recs):
                prio_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(rec.get("priority", ""), "⚪")
                st.markdown(f"""
**{prio_emoji} Station #{i+1}** — {rec['station_type']} ({rec['recommended_chargers']} chargers)  
📍 Location: ({rec['location']['x']:.1f}, {rec['location']['y']:.1f}) | Zone: {rec['zone']}  
📊 Est. Daily Demand: {rec['estimated_daily_demand']:.0f} EVs  
💡 {rec['reason']}
""")
                st.markdown("---")
        else:
            st.success("✅ No new stations needed — current coverage is adequate.")

        # Peak demand
        st.markdown("### ⏰ Peak Demand Analysis")
        peak = report.get("peak_demand_analysis", {})
        if peak.get("peak_hours"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🔥 Busiest Hours**")
                for h in peak["peak_hours"]:
                    st.markdown(f"- `{h['hour']:02d}:00` — **{h['demand']} EVs**")
            with c2:
                st.markdown("**😴 Quietest Hours**")
                for h in peak.get("off_peak_hours", []):
                    st.markdown(f"- `{h['hour']:02d}:00` — {h['demand']} EVs")
    else:
        st.warning("Infrastructure data not available. The backend may still be initializing.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: Simulation Lab
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Simulation":
    st.title("🔬 Simulation Lab")
    st.markdown("Run custom simulations with different parameters to explore scenarios.")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### Parameters")
        duration     = st.slider("Duration (hours)", 1, 72, 24)
        num_stations = st.slider("Number of Stations", 5, 50, 15)
        arrival_rate = st.slider("Base Arrival Rate (EVs/hr)", 0.5, 20.0, 10.0, 0.5)
        peak_mult    = st.slider("Peak Multiplier", 1.0, 10.0, 4.0, 0.5)
        seed         = st.number_input("Random Seed", 1, 9999, 42)
        run_sim      = st.button("🚀 Run Simulation", type="primary", use_container_width=True)

    with col2:
        if run_sim:
            with st.spinner("Running simulation…"):
                result = api_post("/simulate", {
                    "duration_hours":   duration,
                    "num_stations":     num_stations,
                    "base_arrival_rate": arrival_rate,
                    "peak_multiplier":  peak_mult,
                    "seed":             seed,
                })
            if result:
                st.success("✅ Simulation complete!")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total EVs",      result["total_evs"])
                m2.metric("Avg Wait",       f"{result['avg_wait_time_min']} min")
                m3.metric("Max Wait",       f"{result['max_wait_time_min']} min")
                m4.metric("Load Imbalance", f"{result['load_imbalance']:.4f}")

                # Hourly demand chart
                if result.get("hourly_demand"):
                    hours   = sorted(result["hourly_demand"].keys(), key=int)
                    demands = [result["hourly_demand"][h] for h in hours]
                    colors  = [
                        "#ff6b6b" if int(h) in (8, 9, 17, 18, 19)
                        else "#ffd93d" if int(h) in (12, 13)
                        else "#45b7d1"
                        for h in hours
                    ]
                    fig = go.Figure(go.Bar(
                        x=[f"{int(h):02d}:00" for h in hours],
                        y=demands, marker_color=colors,
                        hovertemplate="Hour: %{x}<br>Arrivals: %{y}<extra></extra>",
                    ))
                    fig.update_layout(
                        title="Hourly Demand Distribution (🔴=Peak, 🟡=Lunch, 🔵=Off-Peak)",
                        plot_bgcolor="#0a0a23", paper_bgcolor="#0a0a23",
                        font_color="#e0e0e0", xaxis_title="Hour",
                        yaxis_title="EV Arrivals", height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Zone demand donut
                if result.get("zone_demand"):
                    fig_z = px.pie(
                        names=list(result["zone_demand"].keys()),
                        values=list(result["zone_demand"].values()),
                        title="Demand Distribution by Zone",
                        color_discrete_sequence=px.colors.sequential.Turbo,
                        hole=0.4,
                    )
                    fig_z.update_layout(paper_bgcolor="#0a0a23", font_color="#e0e0e0", height=400)
                    st.plotly_chart(fig_z, use_container_width=True)
        else:
            st.markdown("### 👈 Configure parameters and click **Run Simulation**")
            st.markdown("""
| Scenario | Arrival Rate | Peak Mult | Description |
|----------|-------------|-----------|-------------|
| Low Demand | 2 | 2× | Quiet off-peak day |
| Normal | 5–10 | 3× | Typical weekday |
| Peak Demand | 15 | 5× | Rush-hour stress test |
| Uneven | 10 | 4× | Fewer stations → congestion |
""")
