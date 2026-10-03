# Supply Chain Disruption Prediction System

A hybrid **Graph Neural Network (GNN) + Temporal Fusion Transformer (TFT)** system for predicting supply chain disruptions with India-specific features.

## 🚀 Features

- **Hybrid Architecture**: Combines spatial (GNN) and temporal (TFT) modeling.
- **India-Specific**: Specialized features for festivals (Diwali, Pongal), monsoons, and trade routes.
- **Probabilistic**: Quantile regression for delay estimation with uncertainty.
- **Interactive**: Streamlit dashboard and FastAPI deployment.

## 🏗️ Architecture

```mermaid
flowchart TD
    CSV[(DataCo supply-chain orders<br/>+ generate_diverse_dataset.py)] --> PRE[src/data/preprocessing.py<br/>cleaning · encoding ·<br/>India features: festivals, monsoon, route risk]
    PRE --> GB[src/data/graph_builder.py<br/>heterogeneous graph]
    PRE --> TS[src/data/dataset.py<br/>per-order temporal sequences]

    GB --> GNN[gnn_module.py<br/>HeteroGraphSAGE / HeteroGAT<br/>sender · receiver · region ·<br/>category · customer · product]
    TS --> TFT[tft_module.py<br/>Variable Selection · GRN/GLU ·<br/>LSTM encoder · interpretable attention]

    GNN -->|spatial embedding| FU[fusion_model.py<br/>GNN_TFT_FusionModel<br/>attention / gating / concat fusion]
    TFT -->|temporal embedding| FU
    FU --> H1[Classification head<br/>P late-delivery / disruption]
    FU --> H2[Quantile regression head<br/>delay days p10 · p50 · p90]

    TR[train.py + src/training<br/>trainer · metrics] --> FU
    TR --> ML[(MLflow runs<br/>mlruns/ · mlflow.db)]

    ML --> API[api/main.py — FastAPI<br/>/predict · /predict/batch ·<br/>/model/info · /health]
    API --> DASH[dashboard/app.py — Streamlit<br/>overview · prediction · global risk map ·<br/>analytics · settings]
```

### How it works

1. **Spatial context (GNN).** Orders are aggregated into a heterogeneous graph whose node types are sender, receiver, region, category, customer and product. Message passing with GraphSAGE, or optionally GAT, learns how risk propagates through the network.
2. **Temporal context (TFT).** A Temporal-Fusion-Transformer-style encoder made of variable-selection networks, gated residual networks, an LSTM and interpretable multi-head attention models shipping patterns over time, including Indian festival periods (Diwali, Pongal, Holi, Durga Puja) and monsoon windows.
3. **Fusion.** Spatial and temporal embeddings are combined by cross-attention, a learned gate, or concatenation. The choice is configurable in `config/config.yaml`.
4. **Multi-task output.** One head gives a disruption or late-delivery probability (`Late_delivery_risk`). The other gives **quantile** delay estimates, so every prediction comes with an uncertainty band.

## 📁 Project Structure

```
Routy/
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