# ⚡ Grid-Aware EV Charging Optimization

A full-stack AI-powered system for EV charging recommendations, demand prediction, and infrastructure planning.

## Architecture

```
Streamlit App (port 8501)           FastAPI Backend (port 8000)
┌────────────────────────┐          ┌────────────────────────┐
│  Find Charger          │───────▶│  /recommend            │
│  Dashboard             │───────▶│  /compare, /simulate   │
│  Infrastructure Plan   │───────▶│  /plan/report          │
│  Simulation Lab        │───────▶│  /predict/heatmap      │
└────────────────────────┘          └────────────────────────┘
                                              │
                              ┌───────────────┼───────────────┐
                              ▼               ▼               ▼
                        Simulation      Optimization    ML Prediction
                         Engine           Engine          Model
```

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run tests
python -m pytest tests/ -v

# 3. Start the backend (Terminal 1)
uvicorn backend.main:app --port 8000

# 4. Start the frontend (Terminal 2)
streamlit run app/streamlit_app.py --server.port 8501

# 5. Generate sample outputs (standalone)
python generate_outputs.py
```

> **NixOS users**: Use `./run.sh <command>` instead to set up library paths.

## Project Structure

```
chargeEV/
├── simulation/          # Discrete-event simulation engine
│   ├── models.py        # Data models: Station, EV, Config, Metrics
│   └── engine.py        # SimulationEngine with Poisson arrivals + queuing
├── optimization/        # Routing policies
│   └── policies.py      # Nearest-station baseline + multi-factor optimized
├── models/              # ML demand prediction
│   └── predictor.py     # GradientBoosting with explainable features
├── dashboard/           # Infrastructure planning
│   └── planner.py       # Coverage analysis, clustering, recommendations
├── backend/             # FastAPI REST API
│   ├── main.py          # All endpoints + global state
│   └── schemas.py       # Pydantic request/response models
├── app/                 # Streamlit frontend
│   └── streamlit_app.py # 4-page app (Find Charger, Dashboard, Infra, Sim)
├── tests/               # Pytest test suite (28 tests)
│   └── test_system.py
├── generate_outputs.py  # Standalone validation script
├── requirements.txt     # Python dependencies
└── run.sh               # NixOS helper script
```

## Key Features

### 1. User App — Find Charger
- Input location, battery level, destination
- Get top 3 recommended stations with explanations
- Interactive scatter map of all stations

### 2. Simulation Engine
- Poisson process EV arrivals with time-of-day patterns
- Discrete-time stepping with configurable parameters
- Realistic station types: Level2, DC Fast, Supercharger
- Queue management and charging time simulation

### 3. Optimization
- **Baseline**: Nearest station (greedy by distance)
- **Optimized**: Multi-factor scoring (distance 30%, wait 35%, congestion 20%, price 10%, destination 5%)
- Peak-hour adaptive weighting

### 4. Demand Prediction
- GradientBoostingRegressor with cyclical time features
- Explainable: feature importance + human-readable interpretation
- 24h × N-zone heatmap generation

### 5. Infrastructure Planning
- Geographic coverage gap analysis
- KMeans demand hotspot clustering
- Automated new station recommendations with priority
- Zone-level capacity analysis

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health check |
| `/stations` | GET | List all stations |
| `/recommend` | POST | Get top 3 station recommendations |
| `/simulate` | POST | Run custom simulation |
| `/compare` | POST | Compare baseline vs optimized |
| `/predict` | POST | Predict demand for hours/zones |
| `/predict/heatmap` | GET | 24h demand heatmap |
| `/predict/explain` | GET | Model explanation |
| `/plan/report` | GET | Full infrastructure report |
| `/plan/recommendations` | GET | New station recommendations |

## Sample Results (24h, 12 EVs/hr base, 4x peak)

| Metric | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| Avg Wait Time | 6.51 min | 0.00 min | **100% ↓** |
| Max Wait Time | 145 min | 0 min | **100% ↓** |
| Load Imbalance | 0.345 | 0.150 | **56.6% ↓** |
| Avg Travel Distance | 7.44 km | 9.45 km | +27% (tradeoff) |

## Tech Stack

- **Backend**: FastAPI 0.136+, Pydantic v2
- **Frontend**: Streamlit 1.57+, Plotly 6.7+
- **ML**: scikit-learn 1.8+
- **Simulation**: Custom Python engine with NumPy
