# Supply Chain Disruption Prediction System

A hybrid **Graph Neural Network (GNN) + Temporal Fusion Transformer (TFT)** system for predicting supply chain disruptions with India-specific features.

## 🚀 Features

- **Hybrid Architecture**: Combines spatial (GNN) and temporal (TFT) modeling.
- **India-Specific**: Specialized features for festivals (Diwali, Pongal), monsoons, and trade routes.
- **Probabilistic**: Quantile regression for delay estimation with uncertainty.
- **Interactive**: Streamlit dashboard and FastAPI deployment.

## 📁 Project Structure

```
e:\Github\Routy\
├── DataCoSupplyChainDataset.csv     # Source Data
├── config/                          # Configuration
├── src/
│   ├── data/                        # Data Pipeline (Graphs + Time Series)
│   ├── models/                      # PyTorch Models (GNN, TFT, Fusion)
│   ├── training/                    # Training Loop & Metrics
│   └── utils/                       # Helpers & Visualization
├── api/                             # FastAPI Application
├── dashboard/                       # Streamlit Dashboard
└── mlruns/                          # MLflow Experiments
```

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

## 🏃‍♂️ Usage

### 1. Training

```bash
# Full training
python train.py

# Quick test run
python train.py --quick
```

### 2. API Deployment

```bash
uvicorn api.main:app --reload
```

### 3. Dashboard

```bash
streamlit run dashboard/app.py
```

## 📊 Monitoring

View training progress and metrics with MLflow:

```bash
mlflow ui
```