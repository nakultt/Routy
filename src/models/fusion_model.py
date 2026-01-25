"""
GNN-TFT Fusion Model for Supply Chain Disruption Prediction.

This is the core hybrid architecture that combines:
- Graph Neural Networks for spatial/structural features
- Temporal Fusion Transformers for time-series patterns

Fusion methods:
- Multi-head attention fusion
- Concatenation fusion
- Gating mechanism fusion

Outputs:
- Disruption probability (classification)
- Delay quantiles (regression)
- Uncertainty estimates (Monte Carlo dropout)
- Attention weights for interpretability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from typing import Dict, List, Tuple, Optional, Any
import logging

from .gnn_module import HeteroGraphSAGE, HeteroGAT, GraphEmbedder, create_gnn
from .tft_module import TemporalFusionTransformer, TemporalEncoder, create_tft

logger = logging.getLogger(__name__)


class MultiHeadFusionAttention(nn.Module):
    """
    Multi-Head Attention for fusing graph and temporal embeddings.
    
    Uses cross-attention between modalities to learn
    which information source is more relevant for each prediction.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_layer_norm: bool = True
    ):
        """
        Initialize fusion attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_layer_norm: Whether to use layer normalization
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        if use_layer_norm:
            self.layer_norm1 = nn.LayerNorm(embed_dim)
            self.layer_norm2 = nn.LayerNorm(embed_dim)
        else:
            self.layer_norm1 = nn.Identity()
            self.layer_norm2 = nn.Identity()
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        graph_embed: torch.Tensor,
        temporal_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse graph and temporal embeddings.
        
        Args:
            graph_embed: Graph embedding (batch, embed_dim)
            temporal_embed: Temporal embedding (batch, embed_dim)
            
        Returns:
            Tuple of (fused_embedding, attention_weights)
        """
        # Stack modalities: (batch, 2, embed_dim)
        combined = torch.stack([graph_embed, temporal_embed], dim=1)
        
        # Self-attention across modalities
        attn_out, attn_weights = self.attention(combined, combined, combined)
        
        # Residual connection and layer norm
        combined = self.layer_norm1(combined + self.dropout(attn_out))
        
        # Feed-forward
        ffn_out = self.ffn(combined)
        combined = self.layer_norm2(combined + ffn_out)
        
        # Pool across modalities (mean)
        fused = combined.mean(dim=1)  # (batch, embed_dim)
        
        return fused, attn_weights


class GatingFusion(nn.Module):
    """
    Gating-based fusion mechanism.
    
    Learns a gate that controls the contribution
    of graph vs temporal features dynamically.
    """
    
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = None,
        dropout: float = 0.1
    ):
        """
        Initialize gating fusion.
        
        Args:
            embed_dim: Embedding dimension
            hidden_dim: Hidden layer dimension
            dropout: Dropout rate
        """
        super().__init__()
        
        hidden_dim = hidden_dim or embed_dim
        
        # Gate network
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1)
        )
        
        # Projection to common dimension
        self.graph_proj = nn.Linear(embed_dim, embed_dim)
        self.temporal_proj = nn.Linear(embed_dim, embed_dim)
        
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(
        self,
        graph_embed: torch.Tensor,
        temporal_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse with learned gating.
        
        Args:
            graph_embed: Graph embedding (batch, embed_dim)
            temporal_embed: Temporal embedding (batch, embed_dim)
            
        Returns:
            Tuple of (fused_embedding, gate_weights)
        """
        # Concatenate for gate computation
        concat = torch.cat([graph_embed, temporal_embed], dim=-1)
        
        # Compute gate weights
        gate_weights = self.gate(concat)  # (batch, 2)
        
        # Project embeddings
        graph_proj = self.graph_proj(graph_embed)
        temporal_proj = self.temporal_proj(temporal_embed)
        
        # Weighted combination
        fused = (
            gate_weights[:, 0:1] * graph_proj + 
            gate_weights[:, 1:2] * temporal_proj
        )
        
        fused = self.layer_norm(fused)
        
        return fused, gate_weights


class ConcatFusion(nn.Module):
    """
    Simple concatenation-based fusion.
    
    Concatenates embeddings and projects to output dimension.
    """
    
    def __init__(
        self,
        embed_dim: int,
        output_dim: int = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        output_dim = output_dim or embed_dim
        
        self.projection = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, output_dim)
        )
        
        self.layer_norm = nn.LayerNorm(output_dim)
        
    def forward(
        self,
        graph_embed: torch.Tensor,
        temporal_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, None]:
        """Fuse via concatenation."""
        concat = torch.cat([graph_embed, temporal_embed], dim=-1)
        fused = self.projection(concat)
        fused = self.layer_norm(fused)
        return fused, None


class GNN_TFT_FusionModel(nn.Module):
    """
    Complete GNN-TFT Hybrid Model for Supply Chain Disruption Prediction.
    
    Architecture Overview:
    ┌─────────────────────────────────────────────────────────────┐
    │                    INPUT LAYER                               │
    │  ┌─────────────────┐     ┌─────────────────────────────┐    │
    │  │  Graph Data     │     │  Time-Series Data           │    │
    │  │  (HeteroData)   │     │  (batch, seq_len, features) │    │
    │  └────────┬────────┘     └──────────────┬──────────────┘    │
    │           │                              │                   │
    │           ▼                              ▼                   │
    │  ┌─────────────────┐     ┌─────────────────────────────┐    │
    │  │   GNN MODULE    │     │        TFT MODULE           │    │
    │  │  (GraphSAGE/    │     │  (Temporal Encoder +        │    │
    │  │   GAT)          │     │   Attention Decoder)        │    │
    │  └────────┬────────┘     └──────────────┬──────────────┘    │
    │           │                              │                   │
    │           │      ┌────────────┐          │                   │
    │           └─────►│  FUSION    │◄─────────┘                   │
    │                  │  LAYER     │                              │
    │                  └─────┬──────┘                              │
    │                        │                                     │
    │                        ▼                                     │
    │           ┌────────────────────────────┐                     │
    │           │      PREDICTION HEADS      │                     │
    │           │  ┌───────────┬───────────┐ │                     │
    │           │  │Classifier │ Regressor │ │                     │
    │           │  │(Disruption│ (Delay    │ │                     │
    │           │  │ Prob)     │ Quantiles)│ │                     │
    │           │  └───────────┴───────────┘ │                     │
    │           └────────────────────────────┘                     │
    └─────────────────────────────────────────────────────────────┘
    """
    
    def __init__(
        self,
        config: dict,
        node_feature_dims: Dict[str, int],
        temporal_input_size: int = 10,
        gnn_type: str = 'GraphSAGE'
    ):
        """
        Initialize GNN-TFT Fusion Model.
        
        Args:
            config: Configuration dictionary
            node_feature_dims: Feature dimensions for each graph node type
            temporal_input_size: Number of temporal input features
            gnn_type: Type of GNN ('GraphSAGE' or 'GAT')
        """
        super().__init__()
        
        self.config = config
        self.node_feature_dims = node_feature_dims
        self.temporal_input_size = temporal_input_size
        
        # Extract config sections
        gnn_config = config.get('gnn', {})
        tft_config = config.get('tft', {})
        fusion_config = config.get('fusion', {})
        
        # Dimensions
        self.hidden_size = tft_config.get('hidden_size', 64)
        gnn_output_dim = gnn_config.get('output_channels', 64)
        
        # =====================================================================
        # GNN Branch
        # =====================================================================
        logger.info("Initializing GNN module...")
        
        self.gnn = create_gnn(config, node_feature_dims, gnn_type)
        self.graph_embedder = GraphEmbedder(
            self.gnn,
            hidden_channels=gnn_output_dim,
            output_dim=self.hidden_size,
            pooling='attention',
            node_types=list(node_feature_dims.keys())
        )
        
        # =====================================================================
        # TFT Branch
        # =====================================================================
        logger.info("Initializing TFT module...")
        
        self.tft = TemporalFusionTransformer(
            input_size=temporal_input_size,
            hidden_size=self.hidden_size,
            num_heads=tft_config.get('attention_heads', 4),
            lstm_layers=tft_config.get('lstm_layers', 2),
            dropout=tft_config.get('dropout', 0.1),
            output_size=len(tft_config.get('quantiles', [0.5])),
            encoder_length=tft_config.get('max_encoder_length', 30),
            prediction_length=tft_config.get('max_prediction_length', 7)
        )
        
        # Alternative: Simple temporal encoder
        self.temporal_encoder = TemporalEncoder(
            input_size=temporal_input_size,
            hidden_size=self.hidden_size,
            num_layers=tft_config.get('lstm_layers', 2),
            dropout=tft_config.get('dropout', 0.1),
            bidirectional=True
        )
        
        # =====================================================================
        # Fusion Layer
        # =====================================================================
        logger.info("Initializing fusion layer...")
        
        fusion_method = fusion_config.get('method', 'attention')
        
        if fusion_method == 'attention':
            self.fusion = MultiHeadFusionAttention(
                embed_dim=self.hidden_size,
                num_heads=fusion_config.get('attention_heads', 4),
                dropout=fusion_config.get('fusion_dropout', 0.1)
            )
        elif fusion_method == 'gating':
            self.fusion = GatingFusion(
                embed_dim=self.hidden_size,
                hidden_dim=fusion_config.get('gate_hidden_size', 32),
                dropout=fusion_config.get('fusion_dropout', 0.1)
            )
        else:  # concatenation
            self.fusion = ConcatFusion(
                embed_dim=self.hidden_size,
                dropout=fusion_config.get('fusion_dropout', 0.1)
            )
        
        # =====================================================================
        # Prediction Heads
        # =====================================================================
        logger.info("Initializing prediction heads...")
        
        # Classification head (binary disruption prediction)
        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_size // 2, 2)  # Binary: [no_risk, risk]
        )
        
        # Regression head (delay quantile prediction)
        self.quantiles = tft_config.get('quantiles', [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
        self.regression_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_size, len(self.quantiles))
        )
        
        # Severity head (multi-class: low/medium/high severity)
        self.severity_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_size // 2, 3)  # low, medium, high
        )
        
        # =====================================================================
        # Additional Components
        # =====================================================================
        
        # Static feature projection will be initialized lazily based on actual input
        self.static_proj = None
        self._static_proj_input_dim = None
        
        # Modality importance weights (learnable)
        self.modality_weights = nn.Parameter(torch.ones(2) * 0.5)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"Fusion model initialized: {total_params:,} total params, "
                   f"{trainable_params:,} trainable")
    
    def _init_static_proj(self, input_dim: int):
        """Initialize static projection layer with correct input dimension."""
        self.static_proj = nn.Sequential(
            nn.Linear(input_dim, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        ).to(next(self.parameters()).device)
        self._static_proj_input_dim = input_dim
        self.static_dim = input_dim
        logger.info(f"Static projection initialized with input dim: {input_dim}")
    
    def forward(
        self,
        graph_data: HeteroData,
        temporal_data: torch.Tensor,
        static_features: Optional[torch.Tensor] = None,
        node_indices: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the fusion model.
        
        Args:
            graph_data: HeteroData object with supply chain graph
            temporal_data: Time-series tensor (batch, seq_len, features)
            static_features: Optional static order features (batch, num_static)
            node_indices: Optional dict of node indices for each sample
                         {'customer_idx': tensor, 'product_idx': tensor, ...}
        
        Returns:
            Dict with:
            - disruption_logits: Raw classification logits
            - disruption_prob: Disruption probability
            - delay_quantiles: Quantile predictions for delay
            - severity_logits: Severity classification logits
            - fusion_weights: Attention/gate weights from fusion
            - graph_embedding: Embedding from GNN
            - temporal_embedding: Embedding from TFT
        """
        batch_size = temporal_data.size(0)
        device = temporal_data.device
        
        # =====================================================================
        # GNN Branch: Extract graph embeddings
        # =====================================================================
        
        # Get graph-level embedding
        graph_embed = self.graph_embedder(graph_data)  # (embed_dim,) or (1, embed_dim)
        
        # DEBUG LOGGING
        if graph_embed is None:
             logger.error("FATAL: graph_embedder returned None!")
        else:
             # logger.info(f"DEBUG: graph_embed shape: {graph_embed.shape}")
             pass
        
        # Ensure it's (1, embed_dim) first
        if graph_embed.dim() == 1:
            graph_embed = graph_embed.unsqueeze(0)
            
        # Expand to batch size if it's a single graph embedding
        if graph_embed.size(0) == 1 and batch_size > 1:
            graph_embed = graph_embed.expand(batch_size, -1)
        
        # If node indices provided, get specific node embeddings
        if node_indices is not None and hasattr(self.graph_embedder, 'get_node_embeddings'):
            node_embeds_dict = self.graph_embedder.get_node_embeddings(graph_data)
            
            selected_embeds = []
            for node_type, indices in node_indices.items():
                if node_type in node_embeds_dict:
                    # Gather embeddings for specific nodes
                    # indices should be (batch_size,) or (1,)
                    embeds = node_embeds_dict[node_type][indices]
                    selected_embeds.append(embeds)
            
            if selected_embeds:
                # Average embeddings of sender/receiver/etc to represent the route
                # (num_selected, batch, dim) -> (batch, dim)
                route_embed = torch.stack(selected_embeds).mean(dim=0)
                
                # Project to hidden size (same as global graph embedding)
                # This overrides the global graph embedding with the specific route embedding
                graph_embed = self.graph_embedder.output_proj(route_embed)
        
        # =====================================================================
        # TFT Branch: Extract temporal embeddings
        # =====================================================================
        
        # Use temporal encoder
        temporal_seq, temporal_embed = self.temporal_encoder(temporal_data)
        
        # Alternatively, use full TFT
        # tft_outputs = self.tft(temporal_data, static_features)
        # temporal_embed = tft_outputs['hidden']
        
        # =====================================================================
        # Add static features if provided
        # =====================================================================
        if static_features is not None and static_features.size(-1) > 0:
            # Lazily initialize static projection with correct dimension
            if self.static_proj is None or self._static_proj_input_dim != static_features.size(-1):
                self._init_static_proj(static_features.size(-1))
            static_embed = self.static_proj(static_features)
            temporal_embed = temporal_embed + static_embed
        
        # =====================================================================
        # Fusion
        # =====================================================================
        
        fused_embed, fusion_weights = self.fusion(graph_embed, temporal_embed)
        
        # =====================================================================
        # Predictions
        # =====================================================================
        
        # Classification (binary disruption)
        disruption_logits = self.classification_head(fused_embed)
        disruption_prob = F.softmax(disruption_logits, dim=-1)[:, 1]
        
        # Regression (delay quantiles)
        delay_quantiles = self.regression_head(fused_embed)
        
        # Severity classification
        severity_logits = self.severity_head(fused_embed)
        severity_probs = F.softmax(severity_logits, dim=-1)
        
        return {
            # Primary outputs
            'disruption_logits': disruption_logits,
            'disruption_prob': disruption_prob,
            'delay_quantiles': delay_quantiles,
            'severity_logits': severity_logits,
            'severity_probs': severity_probs,
            
            # Fusion info
            'fusion_weights': fusion_weights,
            
            # Embeddings (for analysis)
            'graph_embedding': graph_embed,
            'temporal_embedding': temporal_embed,
            'fused_embedding': fused_embed,
            
            # Modality importance
            'modality_weights': F.softmax(self.modality_weights, dim=0)
        }
    
    def predict_with_uncertainty(
        self,
        graph_data: HeteroData,
        temporal_data: torch.Tensor,
        n_samples: int = 50,
        static_features: Optional[torch.Tensor] = None,
        node_indices: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with uncertainty using Monte Carlo dropout.
        
        Args:
            graph_data: Graph data
            temporal_data: Time-series data
            n_samples: Number of forward passes for uncertainty
            static_features: Optional static features
            node_indices: Optional indices for specific node embedding extraction
            
        Returns:
            Dict with mean predictions and uncertainty estimates
        """
        self.train()  # Enable dropout
        
        predictions = []
        delay_preds = []
        
        for _ in range(n_samples):
            with torch.no_grad():
                outputs = self.forward(
                    graph_data=graph_data, 
                    temporal_data=temporal_data, 
                    static_features=static_features,
                    node_indices=node_indices
                )
                predictions.append(outputs['disruption_prob'])
                delay_preds.append(outputs['delay_quantiles'])
        
        predictions = torch.stack(predictions)  # (n_samples, batch)
        delay_preds = torch.stack(delay_preds)  # (n_samples, batch, quantiles)
        
        self.eval()  # Restore eval mode
        
        return {
            # Mean and uncertainty for disruption probability
            'mean_prob': predictions.mean(dim=0),
            'std_prob': predictions.std(dim=0),
            'lower_95': torch.quantile(predictions, 0.025, dim=0),
            'upper_95': torch.quantile(predictions, 0.975, dim=0),
            
            # Mean delay quantiles
            'mean_delay': delay_preds.mean(dim=0),
            'delay_std': delay_preds.std(dim=0),
            
            # Epistemic uncertainty (from MC dropout)
            'epistemic_uncertainty': predictions.std(dim=0),
            
            # Prediction interval width (higher = more uncertain)
            'interval_width': (
                torch.quantile(predictions, 0.975, dim=0) - 
                torch.quantile(predictions, 0.025, dim=0)
            )
        }
    
    def get_feature_importance(
        self,
        graph_data: HeteroData,
        temporal_data: torch.Tensor
    ) -> Dict[str, Dict[str, float]]:
        """
        Get feature importance scores using gradient-based attribution.
        
        Returns:
            Dict with importance scores for graph and temporal features
        """
        temporal_data.requires_grad = True
        
        outputs = self.forward(graph_data, temporal_data)
        loss = outputs['disruption_prob'].sum()
        loss.backward()
        
        # Temporal feature importance (gradient magnitude)
        temporal_importance = temporal_data.grad.abs().mean(dim=(0, 1)).tolist()
        
        return {
            'temporal_features': temporal_importance,
            'modality_weights': outputs['modality_weights'].tolist()
        }


class LightFusionModel(nn.Module):
    """
    Lightweight fusion model for faster training/inference.
    
    Uses simpler components:
    - 2-layer GNN
    - Single LSTM encoder
    - Concatenation fusion
    """
    
    def __init__(
        self,
        node_feature_dim: int,
        temporal_input_size: int,
        hidden_size: int = 32,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Simple GNN (2 layers)
        from torch_geometric.nn import SAGEConv
        
        self.conv1 = SAGEConv(node_feature_dim, hidden_size)
        self.conv2 = SAGEConv(hidden_size, hidden_size)
        
        # Simple LSTM
        self.lstm = nn.LSTM(
            temporal_input_size, hidden_size,
            num_layers=1, batch_first=True
        )
        
        # Simple fusion (concatenation)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)
        )
        
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        temporal: torch.Tensor
    ) -> torch.Tensor:
        # GNN
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.2, training=self.training)
        h = self.conv2(h, edge_index)
        graph_embed = h.mean(dim=0)  # Global pooling
        
        # LSTM
        _, (h_n, _) = self.lstm(temporal)
        temporal_embed = h_n[-1]
        
        # Fusion
        if graph_embed.dim() == 1:
            graph_embed = graph_embed.unsqueeze(0).expand(temporal_embed.size(0), -1)
            
        combined = torch.cat([graph_embed, temporal_embed], dim=-1)
        return self.head(combined)


def create_fusion_model(
    config: dict,
    node_feature_dims: Dict[str, int],
    temporal_input_size: int
) -> nn.Module:
    """
    Factory function to create fusion model.
    
    Args:
        config: Configuration dictionary
        node_feature_dims: Feature dimensions for each graph node type
        temporal_input_size: Number of temporal input features
        
    Returns:
        GNN_TFT_FusionModel instance
    """
    gnn_type = config.get('gnn', {}).get('model_type', 'GraphSAGE')
    
    return GNN_TFT_FusionModel(
        config=config,
        node_feature_dims=node_feature_dims,
        temporal_input_size=temporal_input_size,
        gnn_type=gnn_type
    )
