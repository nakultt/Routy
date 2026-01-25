"""
Utility Functions and Helpers.

Includes:
- Configuration loading
- Logging setup
- Device management
- Visualization helpers
- Model saving/loading
- SHAP explainability
"""

import os
import yaml
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

# Visualization
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

# SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# NetworkX for graph visualization
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False


def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config.yaml
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: dict, save_path: str):
    """Save configuration to YAML file."""
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: str = None
) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file to write logs
        log_format: Custom log format
        
    Returns:
        Root logger
    """
    if log_format is None:
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )
    
    return logging.getLogger()


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(gpu_id: Optional[int] = None) -> torch.device:
    """
    Get the best available device.
    
    Args:
        gpu_id: Specific GPU to use
        
    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        if gpu_id is not None:
            device = torch.device(f'cuda:{gpu_id}')
        else:
            device = torch.device('cuda')
        
        # Log GPU info
        logger = logging.getLogger(__name__)
        logger.info(f"Using GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        logging.getLogger(__name__).info("Using CPU")
    
    return device


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_model(
    model: nn.Module,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Dict] = None,
    config: Optional[Dict] = None
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        save_path: Path to save checkpoint
        optimizer: Optional optimizer state
        epoch: Current epoch
        metrics: Optional metrics dict
        config: Optional config dict
    """
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'timestamp': datetime.now().isoformat()
    }
    
    if optimizer:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if metrics:
        checkpoint['metrics'] = metrics
    
    if config:
        checkpoint['config'] = config
    
    torch.save(checkpoint, save_path)
    logging.getLogger(__name__).info(f"Model saved to {save_path}")


def load_model(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """
    Load model from checkpoint.
    
    Args:
        model: Model architecture (must match checkpoint)
        checkpoint_path: Path to checkpoint
        device: Device to load model on
        
    Returns:
        Tuple of (model, checkpoint_dict)
    """
    device = device or get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    logging.getLogger(__name__).info(
        f"Model loaded from {checkpoint_path} (epoch {checkpoint.get('epoch', 'unknown')})"
    )
    
    return model, checkpoint


class ModelExplainer:
    """
    Model explainability using SHAP and attention analysis.
    """
    
    def __init__(self, model: nn.Module, device: torch.device = None):
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()
        
    def explain_temporal_features(
        self,
        temporal_data: torch.Tensor,
        graph_data: HeteroData,
        feature_names: List[str] = None,
        num_samples: int = 100
    ) -> Dict[str, np.ndarray]:
        """
        Explain temporal feature importance using gradient-based attribution.
        
        Args:
            temporal_data: Input temporal sequence
            graph_data: Graph data
            feature_names: Names of temporal features
            num_samples: Number of samples for averaging
            
        Returns:
            Dict with feature importance scores
        """
        temporal_data = temporal_data.to(self.device)
        temporal_data.requires_grad = True
        
        # Forward pass
        outputs = self.model(graph_data.to(self.device), temporal_data)
        
        # Backward pass on disruption probability
        outputs['disruption_prob'].sum().backward()
        
        # Gradient-based importance
        gradients = temporal_data.grad.abs()
        
        # Average across batch and time
        importance = gradients.mean(dim=(0, 1)).cpu().numpy()
        
        if feature_names and len(feature_names) == len(importance):
            importance_dict = {name: float(imp) for name, imp in zip(feature_names, importance)}
        else:
            importance_dict = {f'feature_{i}': float(imp) for i, imp in enumerate(importance)}
        
        return importance_dict
    
    def get_attention_weights(
        self,
        temporal_data: torch.Tensor,
        graph_data: HeteroData
    ) -> Dict[str, np.ndarray]:
        """
        Extract attention weights from model.
        
        Returns:
            Dict with attention weights for interpretation
        """
        with torch.no_grad():
            outputs = self.model(graph_data.to(self.device), temporal_data.to(self.device))
        
        result = {}
        
        if 'fusion_weights' in outputs and outputs['fusion_weights'] is not None:
            result['fusion_attention'] = outputs['fusion_weights'].cpu().numpy()
        
        if 'modality_weights' in outputs:
            result['modality_importance'] = outputs['modality_weights'].cpu().numpy()
        
        return result
    
    def shap_explanation(
        self,
        temporal_data: torch.Tensor,
        graph_data: HeteroData,
        background_samples: int = 50
    ) -> Any:
        """
        SHAP explanation for model predictions.
        
        Requires shap library.
        """
        if not SHAP_AVAILABLE:
            logging.getLogger(__name__).warning("SHAP not available")
            return None
        
        # Create wrapper function for SHAP
        def model_fn(x):
            x_tensor = torch.tensor(x, dtype=torch.float).to(self.device)
            if x_tensor.dim() == 2:
                x_tensor = x_tensor.unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.model(graph_data.to(self.device), x_tensor)
            
            return outputs['disruption_prob'].cpu().numpy()
        
        # Background data
        if temporal_data.size(0) > background_samples:
            indices = np.random.choice(temporal_data.size(0), background_samples, replace=False)
            background = temporal_data[indices].numpy().reshape(background_samples, -1)
        else:
            background = temporal_data.numpy().reshape(temporal_data.size(0), -1)
        
        # Create explainer
        explainer = shap.KernelExplainer(model_fn, background)
        
        # Get SHAP values
        shap_values = explainer.shap_values(temporal_data[:10].numpy().reshape(10, -1))
        
        return shap_values


class Visualizer:
    """
    Visualization utilities for supply chain analysis.
    """
    
    @staticmethod
    def plot_training_history(
        history: List[Dict],
        metrics: List[str] = None,
        save_path: Optional[str] = None
    ):
        """Plot training history."""
        if not PLOTTING_AVAILABLE:
            logging.getLogger(__name__).warning("Matplotlib not available")
            return
        
        if metrics is None:
            metrics = ['loss', 'val_loss', 'auc', 'val_auc']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        epochs = range(1, len(history) + 1)
        
        if 'loss' in history[0]:
            axes[0].plot(epochs, [h['loss'] for h in history], label='Train Loss')
        if 'val_loss' in history[0]:
            axes[0].plot(epochs, [h['val_loss'] for h in history], label='Val Loss')
        
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # AUC plot
        if 'auc' in history[0]:
            axes[1].plot(epochs, [h['auc'] for h in history], label='Train AUC')
        if 'val_auc' in history[0]:
            axes[1].plot(epochs, [h['val_auc'] for h in history], label='Val AUC')
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('AUC')
        axes[1].set_title('Training & Validation AUC')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(
        cm: np.ndarray,
        labels: List[str] = None,
        save_path: Optional[str] = None
    ):
        """Plot confusion matrix heatmap."""
        if not PLOTTING_AVAILABLE:
            return
        
        labels = labels or ['No Disruption', 'Disruption']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels
        )
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_feature_importance(
        importance_dict: Dict[str, float],
        top_k: int = 15,
        save_path: Optional[str] = None
    ):
        """Plot feature importance bar chart."""
        if not PLOTTING_AVAILABLE:
            return
        
        # Sort by importance
        sorted_items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        features = [item[0] for item in sorted_items]
        importance = [item[1] for item in sorted_items]
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(features)), importance, color='steelblue')
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance Score')
        plt.title('Feature Importance (Top {})'.format(top_k))
        plt.gca().invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_graph_structure(
        G: 'nx.Graph',
        node_color_attr: str = 'type',
        save_path: Optional[str] = None
    ):
        """Visualize graph structure."""
        if not PLOTTING_AVAILABLE or not NETWORKX_AVAILABLE:
            return
        
        plt.figure(figsize=(12, 10))
        
        # Color mapping
        color_map = {
            'customer': '#3498db',
            'product': '#2ecc71',
            'region': '#e74c3c',
            'category': '#9b59b6'
        }
        
        colors = []
        for node in G.nodes():
            node_type = G.nodes[node].get(node_color_attr, 'unknown')
            colors.append(color_map.get(node_type, '#95a5a6'))
        
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        nx.draw(
            G, pos,
            node_color=colors,
            node_size=50,
            edge_color='gray',
            alpha=0.7,
            with_labels=False
        )
        
        plt.title('Supply Chain Graph Structure')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()


def calculate_class_weights(targets: np.ndarray) -> torch.Tensor:
    """
    Calculate class weights for imbalanced data.
    
    Args:
        targets: Array of class labels
        
    Returns:
        Tensor of class weights
    """
    unique, counts = np.unique(targets, return_counts=True)
    weights = len(targets) / (len(unique) * counts)
    return torch.tensor(weights, dtype=torch.float)


def get_timestamp() -> str:
    """Get formatted timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(directory: str):
    """Ensure directory exists."""
    Path(directory).mkdir(parents=True, exist_ok=True)
