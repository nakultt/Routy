"""
FastAPI Deployment for Supply Chain Disruption Prediction.

Provides REST API endpoints for:
- Single order prediction
- Batch predictions
- Model health check
- Feature importance
- Uncertainty estimation

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

import os
# Fix for Windows OpenMP error - MUST be before torch import
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch
import numpy as np
from typing import List, Dict, Optional, Any
from pathlib import Path
import logging
import yaml
import sys

import pickle
from torch_geometric.data import HeteroData

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.fusion_model import create_fusion_model
from src.utils.helpers import load_config, get_device

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="Supply Chain Disruption Predictor",
    description="""
    GNN-TFT hybrid model for predicting supply chain disruptions.
    
    ## Features
    - **Disruption Prediction**: Binary classification (risk/no risk)
    - **Delay Forecasting**: Quantile predictions for expected delays
    - **Uncertainty Estimation**: Monte Carlo dropout for confidence intervals
    - **Batch Processing**: Efficient batch predictions
    
    ## Model Architecture
    - Graph Neural Network (GraphSAGE) for spatial patterns
    - Temporal Fusion Transformer for time-series patterns
    - Multi-head attention fusion layer
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and config
MODEL = None
CONFIG = None
GRAPH_DATA = None
GRAPH_BUILDER = None
DEVICE = None


# ============================================================================
# Pydantic Models (Request/Response Schemas)
# ============================================================================

class OrderFeatures(BaseModel):
    """Features for a single order."""
    customer_id: int = Field(..., description="Customer identifier")
    product_id: int = Field(..., description="Product identifier")
    region: str = Field(..., description="Order region (e.g., 'South Asia')")
    market: str = Field(..., description="Market (e.g., 'Pacific Asia')")
    sales: float = Field(..., ge=0, description="Order sales amount")
    quantity: int = Field(..., ge=1, description="Order quantity")
    shipping_mode: str = Field(..., description="Shipping mode (Standard Class, First Class, etc.)")
    scheduled_days: int = Field(..., ge=1, description="Scheduled shipping days")
    
    # Graph features (optional - inferred if missing)
    sender_city: Optional[str] = Field(None, description="City of origin")
    receiver_city: Optional[str] = Field(None, description="City of destination")
    
    # Optional temporal features
    order_month: Optional[int] = Field(None, ge=1, le=12, description="Order month (1-12)")
    order_dayofweek: Optional[int] = Field(None, ge=0, le=6, description="Day of week (0=Monday)")
    is_weekend: Optional[bool] = Field(False, description="Is weekend order")
    is_festival_period: Optional[bool] = Field(False, description="Is during festival period")
    is_monsoon_season: Optional[bool] = Field(False, description="Is monsoon season")
    
    # Historical data
    historical_delays: Optional[List[float]] = Field(
        None, 
        description="List of recent delay values (last 30 days)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id": 12345,
                "product_id": 1360,
                "region": "South Asia",
                "market": "Pacific Asia",
                "sales": 327.75,
                "quantity": 1,
                "shipping_mode": "Standard Class",
                "scheduled_days": 4,
                "order_month": 7,
                "order_dayofweek": 2,
                "is_weekend": False,
                "is_festival_period": False,
                "is_monsoon_season": True,
                "historical_delays": [0, 1, 0, 2, 0, -1, 0]
            }
        }


class PredictionResponse(BaseModel):
    """Prediction response for a single order."""
    disruption_probability: float = Field(..., description="Probability of disruption (0-1)")
    risk_level: str = Field(..., description="Risk level: 'low', 'medium', 'high'")
    expected_delay_days: float = Field(..., description="Expected delay in days")
    confidence_interval: Dict[str, float] = Field(..., description="95% confidence interval")
    quantile_predictions: Dict[str, float] = Field(..., description="Delay predictions at various quantiles")
    recommendations: List[str] = Field(..., description="Actionable recommendations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "disruption_probability": 0.72,
                "risk_level": "high",
                "expected_delay_days": 3.5,
                "confidence_interval": {
                    "lower_95": 0.65,
                    "upper_95": 0.79
                },
                "quantile_predictions": {
                    "q10": 1.2,
                    "q25": 2.1,
                    "q50": 3.5,
                    "q75": 5.2,
                    "q90": 7.8
                },
                "recommendations": [
                    "⚠️ Consider switching to expedited shipping",
                    "📦 Increase safety stock for this product category",
                    "🌊 Check for monsoon/port congestion alerts"
                ]
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions."""
    orders: List[OrderFeatures] = Field(..., description="List of orders to predict")


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""
    predictions: List[PredictionResponse]
    summary: Dict[str, Any] = Field(..., description="Summary statistics")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gpu_available: bool
    gpu_name: Optional[str]
    model_info: Optional[Dict[str, Any]]


# ============================================================================
# Startup/Shutdown Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model and graph data on startup."""
    global MODEL, CONFIG, GRAPH_DATA, DEVICE
    
    logger.info("Starting up Supply Chain Disruption Predictor API...")
    
    # Get device
    DEVICE = get_device()
    
    # Load config
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    if config_path.exists():
        CONFIG = load_config(str(config_path))
        logger.info("Configuration loaded")
    else:
        CONFIG = {}
        logger.warning(f"Config not found at {config_path}, using defaults")
    
    # Load model
    model_path = Path(__file__).parent.parent / "models" / "best_model.pt"
    
    # Check timestamped folders if model not at root
    if not model_path.exists():
        models_dir = Path(__file__).parent.parent / "models"
        if models_dir.exists():
            subdirs = sorted([d for d in models_dir.iterdir() if d.is_dir()], reverse=True)
            for subdir in subdirs:
                candidate = subdir / "best_model.pt"
                if candidate.exists():
                    model_path = candidate
                    break
    
    if model_path.exists():
        try:
            checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
            
            # Create model with saved config
            saved_config = checkpoint.get('config', CONFIG)
            
            # Get node feature dims
            node_feature_dims = checkpoint.get('node_feature_dims', {
                'sender': 9, 'receiver': 8, 'region': 6, 'category': 6
            })
            temporal_input_size = checkpoint.get('temporal_input_size', 9)
            
            MODEL = create_fusion_model(
                config=saved_config,
                node_feature_dims=node_feature_dims,
                temporal_input_size=temporal_input_size
            )
            
            # Load static projection
            if 'static_dim' in checkpoint:
                 MODEL._init_static_proj(checkpoint['static_dim'])
            else:
                 # Fallback: Infer from state_dict if missing
                 state_dict = checkpoint['model_state_dict']
                 if 'static_proj.0.weight' in state_dict:
                     weight = state_dict['static_proj.0.weight']
                     # weight shape is (out_features, in_features)
                     input_dim = weight.shape[1]
                     logger.info(f"Inferring static_dim from state_dict: {input_dim}")
                     MODEL._init_static_proj(input_dim)
            
            MODEL.load_state_dict(checkpoint['model_state_dict'])
            MODEL.to(DEVICE)
            MODEL.eval()
            
            logger.info(f"Model loaded from {model_path}")
            
            # Load Graph Data
            latest_dir = model_path.parent
            graph_path = latest_dir / 'graph_data.pt'
            builder_path = latest_dir / 'graph_builder.pkl'
            
            if graph_path.exists() and builder_path.exists():
                logger.info(f"Loading graph data from {graph_path}...")
                GRAPH_DATA = torch.load(graph_path, map_location=DEVICE)
                with open(builder_path, 'rb') as f:
                    GRAPH_BUILDER = pickle.load(f)
                logger.info("Graph data and builder loaded")
            else:
                logger.warning("Graph artifacts not found. API will use dummy graph (predictions may be inaccurate).")
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            MODEL = None
    else:
        logger.warning(f"Model not found at {model_path}")
        MODEL = None
    
    logger.info("Startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down...")


# ============================================================================
# Helper Functions
# ============================================================================

def prepare_temporal_input(order: OrderFeatures) -> torch.Tensor:
    """
    Prepare temporal input tensor from order features.
    
    Args:
        order: Order features
        
    Returns:
        Temporal tensor of shape (1, seq_len, features)
    """
    seq_len = 30
    n_features = 6  # Updated to match dataset.py
    
    # If historical delays provided, use them
    if order.historical_delays:
        delays = order.historical_delays[-seq_len:]
        if len(delays) < seq_len:
            delays = [0] * (seq_len - len(delays)) + delays
    else:
        delays = [0] * seq_len
    
    # Calculate price
    price = order.sales / max(1, order.quantity)
    
    # Build temporal features for each timestep
    temporal = np.zeros((seq_len, n_features))
    
    for i, delay in enumerate(delays):
        temporal[i, 0] = delay  # Historical delay
        temporal[i, 1] = order.quantity
        temporal[i, 2] = int(order.is_weekend or False)
        temporal[i, 3] = int(order.is_festival_period or False)
        temporal[i, 4] = int(order.is_monsoon_season or False)
        temporal[i, 5] = price
    
    return torch.tensor(temporal, dtype=torch.float).unsqueeze(0)


def generate_recommendations(
    prob: float, 
    risk_level: str,
    shipping_mode: str,
    region: str,
    is_monsoon: bool
) -> List[str]:
    """Generate actionable recommendations based on prediction."""
    recommendations = []
    
    if risk_level == "high":
        recommendations.append("⚠️ Consider switching to expedited shipping")
        recommendations.append("📦 Increase safety stock for this product category")
        
        if is_monsoon:
            recommendations.append("🌊 Check for monsoon/port congestion alerts")
        
        if "Asia" in region:
            recommendations.append("🚢 Monitor Red Sea route for potential delays")
        
        if shipping_mode == "Standard Class":
            recommendations.append("🚀 Upgrade to First Class shipping recommended")
            
    elif risk_level == "medium":
        recommendations.append("📊 Monitor order status closely")
        recommendations.append("📅 Consider buffer time in delivery estimates")
        
        if shipping_mode == "Standard Class":
            recommendations.append("💡 Consider upgrading shipping class")
    else:
        recommendations.append("✅ Order looks good - standard processing")
        recommendations.append("📈 Continue normal operations")
    
    return recommendations


def classify_risk(prob: float) -> str:
    """Classify risk level based on probability."""
    if prob < 0.3:
        return "low"
    elif prob < 0.7:
        return "medium"
    else:
        return "high"


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Info"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Supply Chain Disruption Predictor",
        "version": "1.0.0",
        "description": "GNN-TFT hybrid model for supply chain disruption prediction",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns model status and GPU availability.
    """
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    
    model_info = None
    if MODEL is not None:
        total_params = sum(p.numel() for p in MODEL.parameters())
        model_info = {
            "total_parameters": total_params,
            "device": str(DEVICE),
            "status": "ready"
        }
    
    return HealthResponse(
        status="healthy" if MODEL is not None else "degraded",
        model_loaded=MODEL is not None,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        model_info=model_info
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_single(order: OrderFeatures):
    """
    Predict disruption risk for a single order.
    
    Returns disruption probability, risk level, expected delay,
    and actionable recommendations.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare inputs
        temporal_input = prepare_temporal_input(order).to(DEVICE)
        
        # Prepare Graph Data
        current_graph = None
        node_indices = None
        
        if GRAPH_DATA is not None and GRAPH_BUILDER is not None:
            # Use Real Graph
            current_graph = GRAPH_DATA
            
            # Helper to map region to city if city not provided
            region_city_map = {
                'South Asia': 'Mumbai',
                'Pacific Asia': 'Shanghai', 
                'Southeast Asia': 'Ho Chi Minh',
                'Europe': 'Berlin',
                'USCA': 'New York',
                'LATAM': 'Sao Paulo',
                'Africa': 'Cairo'
            }
            
            # Determine Cities
            sender = order.sender_city or 'Shanghai' # Default to major hub
            receiver = order.receiver_city or region_city_map.get(order.region, 'Mumbai')
            
            # Lookup Indices
            sender_idx = GRAPH_BUILDER.node_mappings.get('sender', {}).get(sender, 0)
            receiver_idx = GRAPH_BUILDER.node_mappings.get('receiver', {}).get(receiver, 0)
            
            # Node Indices for Model
            node_indices = {
                'sender': torch.tensor([sender_idx], device=DEVICE),
                'receiver': torch.tensor([receiver_idx], device=DEVICE)
            }
        else:
            # Fallback to Dummy Graph
            dummy_graph = HeteroData()
            meta = MODEL.node_feature_dims
            
            dummy_graph['sender'].x = torch.randn(40, meta['sender'], device=DEVICE)
            dummy_graph['receiver'].x = torch.randn(75, meta['receiver'], device=DEVICE)
            dummy_graph['region'].x = torch.randn(20, meta.get('region', 3), device=DEVICE)
            dummy_graph['category'].x = torch.randn(50, meta.get('category', 3), device=DEVICE)
            
            # Dummy edges
            s_r_src = torch.randint(0, 40, (1, 300))
            s_r_dst = torch.randint(0, 75, (1, 300))
            dummy_graph['sender', 'routes_to', 'receiver'].edge_index = torch.cat([s_r_src, s_r_dst], dim=0).to(DEVICE)
            
            r_reg_src = torch.randint(0, 75, (1, 300))
            r_reg_dst = torch.randint(0, 20, (1, 300))
            dummy_graph['receiver', 'in_region', 'region'].edge_index = torch.cat([r_reg_src, r_reg_dst], dim=0).to(DEVICE)
            
            current_graph = dummy_graph
            node_indices = {
                'sender': torch.tensor([0], device=DEVICE),
                'receiver': torch.tensor([0], device=DEVICE)
            }

        # Get prediction with uncertainty
        with torch.no_grad():
            outputs = MODEL.predict_with_uncertainty(
                current_graph,
                temporal_input,
                n_samples=30,
                static_features=None, # We don't use static features in API currently
                node_indices=node_indices
            )
        
        prob = float(outputs['mean_prob'][0])
        std = float(outputs['std_prob'][0])
        risk_level = classify_risk(prob)
        
        # Get delay predictions
        delay_quantiles = {}
        if 'mean_delay' in outputs:
            quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
            for i, q in enumerate(quantiles):
                if i < outputs['mean_delay'].shape[1]:
                    delay_quantiles[f'q{int(q*100)}'] = float(outputs['mean_delay'][0, i])
        
        expected_delay = delay_quantiles.get('q50', prob * 5)  # Fallback
        
        recommendations = generate_recommendations(
            prob, risk_level, order.shipping_mode, order.region,
            order.is_monsoon_season or False
        )
        
        return PredictionResponse(
            disruption_probability=prob,
            risk_level=risk_level,
            expected_delay_days=expected_delay,
            confidence_interval={
                "lower_95": float(outputs['lower_95'][0]),
                "upper_95": float(outputs['upper_95'][0])
            },
            quantile_predictions=delay_quantiles or {"q50": expected_delay},
            recommendations=recommendations
        )
        
    except Exception as e:
        import traceback
        tb_str = traceback.format_exc()
        logger.error(f"Prediction error: {e}")
        logger.error(tb_str)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}\nTraceback:\n{tb_str}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction for multiple orders.
    
    More efficient than calling /predict multiple times.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    predictions = []
    high_risk_count = 0
    total_prob = 0
    
    for order in request.orders:
        try:
            pred = await predict_single(order)
            predictions.append(pred)
            total_prob += pred.disruption_probability
            if pred.risk_level == "high":
                high_risk_count += 1
        except Exception as e:
            logger.error(f"Batch prediction error for order: {e}")
            # Return error response for this order
            predictions.append(PredictionResponse(
                disruption_probability=0.5,
                risk_level="unknown",
                expected_delay_days=0,
                confidence_interval={"lower_95": 0, "upper_95": 1},
                quantile_predictions={},
                recommendations=["❌ Prediction failed for this order"]
            ))
    
    summary = {
        "total_orders": len(request.orders),
        "high_risk_orders": high_risk_count,
        "average_disruption_probability": total_prob / len(request.orders) if request.orders else 0,
        "high_risk_percentage": (high_risk_count / len(request.orders) * 100) if request.orders else 0
    }
    
    return BatchPredictionResponse(predictions=predictions, summary=summary)


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get detailed model information."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    total_params = sum(p.numel() for p in MODEL.parameters())
    trainable_params = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)
    
    return {
        "architecture": "GNN-TFT Fusion Model",
        "components": {
            "gnn": "Heterogeneous GraphSAGE",
            "tft": "Temporal Fusion Transformer",
            "fusion": "Multi-Head Attention"
        },
        "parameters": {
            "total": total_params,
            "trainable": trainable_params
        },
        "device": str(DEVICE),
        "quantiles": MODEL.quantiles if hasattr(MODEL, 'quantiles') else None
    }


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
    # Reload trigger 8
