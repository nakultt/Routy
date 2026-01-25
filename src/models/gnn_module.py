"""
Graph Neural Network Module for Supply Chain Networks.

Implements:
- HeteroGraphSAGE: GraphSAGE for heterogeneous graphs
- HeteroGAT: Graph Attention Networks for heterogeneous graphs
- GraphEmbedder: Produces fixed-size graph embeddings

Supports:
- Multiple node types (customer, product, region, category)
- Multiple edge types (purchases, ships_to, belongs_to)
- Edge features
- Attention mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import (
    SAGEConv, GATConv, GCNConv, 
    HeteroConv, Linear, BatchNorm,
    global_mean_pool, global_max_pool, global_add_pool
)
from torch_geometric.nn.aggr import AttentionalAggregation
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class HeteroGraphSAGE(nn.Module):
    """
    Heterogeneous GraphSAGE for multi-type supply chain graphs.
    
    Architecture:
    - Input projection for each node type
    - Multiple HeteroConv layers with SAGEConv
    - Batch normalization and dropout
    - Skip connections
    
    Handles node types: customer, product, region, category
    Edge types: purchases, ships_to, belongs_to (and reverse edges)
    """
    
    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.3,
        aggregation: str = 'mean',
        use_batch_norm: bool = True,
        use_skip_connections: bool = True
    ):
        """
        Initialize HeteroGraphSAGE.
        
        Args:
            in_channels_dict: Input feature dimension for each node type
            hidden_channels: Hidden layer dimension
            out_channels: Output embedding dimension
            num_layers: Number of message passing layers
            dropout: Dropout probability
            aggregation: Aggregation type ('mean', 'max', 'sum')
            use_batch_norm: Whether to use batch normalization
            use_skip_connections: Whether to use residual connections
        """
        super().__init__()
        
        self.in_channels_dict = in_channels_dict
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.aggregation = aggregation
        self.use_batch_norm = use_batch_norm
        self.use_skip_connections = use_skip_connections
        
        self.node_types = list(in_channels_dict.keys())
        
        # Input projection layers for each node type
        self.input_projections = nn.ModuleDict({
            node_type: nn.Sequential(
                Linear(in_ch, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            for node_type, in_ch in in_channels_dict.items()
        })
        
        # Define edge types for new dataset (sender/receiver based)
        self.edge_types = [
            ('sender', 'routes_to', 'receiver'),
            ('receiver', 'rev_routes_to', 'sender'),
            ('receiver', 'in_region', 'region'),
            ('region', 'rev_in_region', 'receiver'),
        ]
        
        # HeteroConv layers
        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            conv_dict = {}
            for edge_type in self.edge_types:
                conv_dict[edge_type] = SAGEConv(
                    hidden_channels, 
                    hidden_channels,
                    aggr=aggregation,
                    normalize=True
                )
            self.convs.append(HeteroConv(conv_dict, aggr='mean'))
        
        # Batch normalization layers
        if use_batch_norm:
            self.batch_norms = nn.ModuleDict({
                node_type: nn.ModuleList([
                    BatchNorm(hidden_channels) for _ in range(num_layers)
                ])
                for node_type in self.node_types
            })
        
        # Output projection
        self.output_projections = nn.ModuleDict({
            node_type: Linear(hidden_channels, out_channels)
            for node_type in self.node_types
        })
        
        logger.info(f"Initialized HeteroGraphSAGE with {num_layers} layers, "
                   f"hidden={hidden_channels}, out={out_channels}")
    
    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through heterogeneous GNN.
        
        Args:
            x_dict: Node features for each type {node_type: tensor}
            edge_index_dict: Edge indices for each edge type
            
        Returns:
            Node embeddings for each type {node_type: tensor}
        """
        # Project inputs to hidden dimension
        h_dict = {
            node_type: self.input_projections[node_type](x)
            for node_type, x in x_dict.items()
            if node_type in self.input_projections
        }
        
        # DEBUG CHECK
        # logger.info(f"HeteroGraphSAGE h_dict keys: {list(h_dict.keys())}")
        missing_nodes = []
        for edge_type in self.edge_types:
             src, _, dst = edge_type
             if src not in h_dict and src in x_dict:
                 # Logic error in projection?
                 pass
             if src not in h_dict:
                 missing_nodes.append(src)
        if missing_nodes:
             logger.warning(f"Nodes missing from h_dict involved in edges: {list(set(missing_nodes))}")
             # This might cause HeteroConv to pass None for source, causing crash in SAGEConv aggregation depending on version
             
        # Filter edge_index_dict to only include existing edges AND existing nodes
        # This prevents SAGEConv from crashing if a node type is missing features
        valid_edge_dict = {}
        for k, v in edge_index_dict.items():
            # Handle reverse edges (tuples)
            src_type, rel, dst_type = k
            
            # Check edge type supported
            if k not in self.edge_types and k[::-1] not in self.edge_types:
                continue
                
            # CRITICAL FIX: Ensure both source and dest nodes have embeddings
            # logger.info(f"Checking edge {k}: src={src_type}, dst={dst_type}")
            if src_type in h_dict and dst_type in h_dict:
                valid_edge_dict[k] = v
                if h_dict[src_type] is None:
                     logger.error(f"FATAL: h_dict[{src_type}] is None!")
            else:
                logger.warning(f"Skipping edge {k} because node types missing from h_dict (src={src_type in h_dict}, dst={dst_type in h_dict})")
                
        # Debug filtered edges
        # logger.info(f"Valid edges: {list(valid_edge_dict.keys())}")
        
        # Message passing layers
        
        # Message passing layers
        for i, conv in enumerate(self.convs):
            # Store previous embeddings
            h_prev = h_dict
            
            # Apply heterogeneous convolution
            h_out = conv(h_dict, valid_edge_dict)
            
            # Post-processing for each node type
            new_h_dict = {}
            
            # Iterate over ALL input node types to ensure none are dropped
            for node_type, h_in in h_prev.items():
                if node_type in h_out:
                    h = h_out[node_type]
                    
                    # Batch normalization
                    if self.use_batch_norm and node_type in self.batch_norms:
                        h = self.batch_norms[node_type][i](h)
                    
                    # Activation
                    h = F.relu(h)
                    
                    # Skip connection
                    if self.use_skip_connections:
                        h = h + h_in
                    
                    # Dropout
                    h = F.dropout(h, p=self.dropout, training=self.training)
                    
                    new_h_dict[node_type] = h
                else:
                    # Node type not updated (no incoming edges) -> preserve previous embedding
                    new_h_dict[node_type] = h_in
            
            h_dict = new_h_dict
        
        # Output projection
        out_dict = {
            node_type: self.output_projections[node_type](h)
            for node_type, h in h_dict.items()
            if node_type in self.output_projections
        }
        
        return out_dict


class HeteroGAT(nn.Module):
    """
    Heterogeneous Graph Attention Network.
    
    Uses GAT convolutions with attention mechanisms
    for learning edge importance.
    """
    
    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.3,
        attention_dropout: float = 0.2
    ):
        """
        Initialize HeteroGAT.
        
        Args:
            in_channels_dict: Input feature dimension for each node type
            hidden_channels: Hidden layer dimension
            out_channels: Output embedding dimension
            num_layers: Number of attention layers
            heads: Number of attention heads
            dropout: Dropout probability
            attention_dropout: Attention coefficient dropout
        """
        super().__init__()
        
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout
        self.node_types = list(in_channels_dict.keys())
        
        # Input projections
        self.input_projections = nn.ModuleDict({
            node_type: Linear(in_ch, hidden_channels)
            for node_type, in_ch in in_channels_dict.items()
        })
        
        # Edge types for new dataset
        self.edge_types = [
            ('sender', 'routes_to', 'receiver'),
            ('receiver', 'rev_routes_to', 'sender'),
            ('receiver', 'in_region', 'region'),
            ('region', 'rev_in_region', 'receiver'),
        ]
        
        # GAT layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_channels if i == 0 else hidden_channels * heads
            out_dim = hidden_channels
            
            conv_dict = {}
            for edge_type in self.edge_types:
                conv_dict[edge_type] = GATConv(
                    in_dim, out_dim,
                    heads=heads if i < num_layers - 1 else 1,
                    concat=i < num_layers - 1,
                    dropout=attention_dropout
                )
            self.convs.append(HeteroConv(conv_dict, aggr='mean'))
        
        # Output projection
        final_dim = hidden_channels * heads if num_layers > 1 else hidden_channels
        self.output_projections = nn.ModuleDict({
            node_type: Linear(hidden_channels, out_channels)
            for node_type in self.node_types
        })
        
        logger.info(f"Initialized HeteroGAT with {num_layers} layers, "
                   f"{heads} heads, hidden={hidden_channels}")
    
    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with attention."""
        # Project inputs
        h_dict = {
            node_type: self.input_projections[node_type](x)
            for node_type, x in x_dict.items()
            if node_type in self.input_projections
        }
        
        # Filter edges
        valid_edge_dict = {
            k: v for k, v in edge_index_dict.items()
            if k in self.edge_types
        }
        
        # Attention layers
        for conv in self.convs:
            h_prev = h_dict
            h_out = conv(h_dict, valid_edge_dict)
            
            new_h_dict = {}
            for node_type, h_in in h_prev.items():
                if node_type in h_out:
                    h = F.elu(h_out[node_type])
                    h = F.dropout(h, p=self.dropout, training=self.training)
                    new_h_dict[node_type] = h
                else:
                    new_h_dict[node_type] = h_in
            h_dict = new_h_dict
        
        # Output
        out_dict = {
            node_type: self.output_projections[node_type](h)
            for node_type, h in h_dict.items()
            if node_type in self.output_projections
        }
        
        return out_dict


class GraphEmbedder(nn.Module):
    """
    Produces fixed-size graph embeddings from node embeddings.
    
    Supports:
    - Mean/Max/Sum pooling
    - Attentional aggregation
    - Node-specific weights
    """
    
    def __init__(
        self,
        gnn: nn.Module,
        hidden_channels: int,
        output_dim: int,
        pooling: str = 'mean',
        node_types: List[str] = None
    ):
        """
        Initialize GraphEmbedder.
        
        Args:
            gnn: GNN module (HeteroGraphSAGE or HeteroGAT)
            hidden_channels: GNN output dimension
            output_dim: Final embedding dimension
            pooling: Pooling method ('mean', 'max', 'attention')
            node_types: Node types to include in pooling
        """
        super().__init__()
        
        self.gnn = gnn
        self.pooling = pooling
        self.node_types = node_types or ['sender', 'receiver', 'region', 'category']
        self.hidden_channels = hidden_channels
        
        # Attentional pooling
        if pooling == 'attention':
            self.attention = AttentionalAggregation(
                gate_nn=nn.Sequential(
                    Linear(hidden_channels, hidden_channels // 2),
                    nn.ReLU(),
                    Linear(hidden_channels // 2, 1)
                ),
                nn=Linear(hidden_channels, hidden_channels)
            )
        
        # Node type weights
        self.type_weights = nn.Parameter(
            torch.ones(len(self.node_types)) / len(self.node_types)
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            Linear(hidden_channels, output_dim)
        )
    
    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Get graph-level embedding.
        
        Args:
            data: HeteroData object with node features and edges
            
        Returns:
            Graph embedding tensor of shape (output_dim,)
        """
        # Extract node features and edge indices
        x_dict = {
            key: data[key].x for key in data.node_types
            if hasattr(data[key], 'x')
        }
        
        edge_index_dict = {
            key: data[key].edge_index for key in data.edge_types
            if hasattr(data[key], 'edge_index')
        }
        
        # Get node embeddings from GNN
        # DEBUG LOGGING
        # logger.info(f"GraphEmbedder x_dict keys: {list(x_dict.keys())}")
        
        h_dict = self.gnn(x_dict, edge_index_dict)
        
        # Pool embeddings from each node type
        pooled_embeddings = []
        weights = F.softmax(self.type_weights, dim=0)
        
        for i, node_type in enumerate(self.node_types):
            if node_type not in h_dict:
                continue
                
            h = h_dict[node_type]
            
            # Get batch indices if available (for batched graphs)
            if hasattr(data[node_type], 'batch') and data[node_type].batch is not None:
                batch = data[node_type].batch
            else:
                # Single graph case
                batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            
            if self.pooling == 'mean':
                pooled = global_mean_pool(h, batch)
            elif self.pooling == 'max':
                pooled = global_max_pool(h, batch)
            elif self.pooling == 'attention':
                pooled = self.attention(h, batch)
            elif self.pooling == 'sum':
                pooled = global_add_pool(h, batch)
            else:
                pooled = global_mean_pool(h, batch)
            
            # Ensure pooled is at least (1, hidden) if single graph
            if pooled.dim() == 1:
                pooled = pooled.unsqueeze(0)
                
            pooled_embeddings.append(weights[i] * pooled)
        
        # Combine across node types
        if pooled_embeddings:
            # Stack: (num_types, batch_size, hidden) -> Sum: (batch_size, hidden)
            graph_emb = torch.stack(pooled_embeddings).sum(dim=0)
        else:
            # Fallback for empty graphs
            batch_size = 1
            if hasattr(data[self.node_types[0]], 'batch') and data[self.node_types[0]].batch is not None:
                 batch_size = data[self.node_types[0]].batch.max().item() + 1
            graph_emb = torch.zeros((batch_size, self.hidden_channels), 
                                  device=next(self.parameters()).device)
        
        # Project to output dimension
        return self.output_proj(graph_emb)
    
    def get_node_embeddings(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """Get individual node embeddings (for interpretability)."""
        x_dict = {
            key: data[key].x for key in data.node_types
            if hasattr(data[key], 'x')
        }
        
        edge_index_dict = {
            key: data[key].edge_index for key in data.edge_types
            if hasattr(data[key], 'edge_index')
        }
        
        return self.gnn(x_dict, edge_index_dict)


class NodeClassifier(nn.Module):
    """
    Node-level classifier for predicting disruptions per entity.
    
    Useful for:
    - Identifying high-risk customers
    - Finding problematic products
    - Detecting risky shipping routes
    """
    
    def __init__(
        self,
        gnn: nn.Module,
        hidden_channels: int,
        num_classes: int = 2,
        target_node_type: str = 'customer'
    ):
        """
        Initialize NodeClassifier.
        
        Args:
            gnn: GNN module
            hidden_channels: GNN output dimension
            num_classes: Number of output classes
            target_node_type: Node type to classify
        """
        super().__init__()
        
        self.gnn = gnn
        self.target_node_type = target_node_type
        
        self.classifier = nn.Sequential(
            Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            Linear(hidden_channels // 2, num_classes)
        )
    
    def forward(self, data: HeteroData) -> torch.Tensor:
        """Predict class for each node of target type."""
        x_dict = {
            key: data[key].x for key in data.node_types
            if hasattr(data[key], 'x')
        }
        
        edge_index_dict = {
            key: data[key].edge_index for key in data.edge_types
            if hasattr(data[key], 'edge_index')
        }
        
        h_dict = self.gnn(x_dict, edge_index_dict)
        
        if self.target_node_type in h_dict:
            return self.classifier(h_dict[self.target_node_type])
        else:
            raise ValueError(f"Target node type {self.target_node_type} not in graph")


class EdgePredictor(nn.Module):
    """
    Edge-level predictor for link/risk prediction.
    
    Predicts:
    - Whether a delivery link will have delay
    - Risk score for supplier-manufacturer connections
    """
    
    def __init__(
        self,
        gnn: nn.Module,
        hidden_channels: int,
        edge_type: Tuple[str, str, str] = ('customer', 'purchases', 'product')
    ):
        """
        Initialize EdgePredictor.
        
        Args:
            gnn: GNN module
            hidden_channels: GNN output dimension
            edge_type: Edge type to predict
        """
        super().__init__()
        
        self.gnn = gnn
        self.edge_type = edge_type
        
        # Edge decoder (concatenation + MLP)
        self.decoder = nn.Sequential(
            Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            Linear(hidden_channels, 1)
        )
    
    def forward(
        self,
        data: HeteroData,
        edge_index: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Predict edge scores."""
        x_dict = {
            key: data[key].x for key in data.node_types
            if hasattr(data[key], 'x')
        }
        
        edge_index_dict = {
            key: data[key].edge_index for key in data.edge_types
            if hasattr(data[key], 'edge_index')
        }
        
        h_dict = self.gnn(x_dict, edge_index_dict)
        
        # Get source and target node types
        src_type, _, dst_type = self.edge_type
        
        # Use provided edge_index or existing edges
        if edge_index is None:
            edge_index = data[self.edge_type].edge_index
        
        src_h = h_dict[src_type][edge_index[0]]
        dst_h = h_dict[dst_type][edge_index[1]]
        
        # Concatenate and decode
        edge_features = torch.cat([src_h, dst_h], dim=1)
        return self.decoder(edge_features).squeeze(-1)


def create_gnn(
    config: dict,
    node_feature_dims: Dict[str, int],
    model_type: str = 'GraphSAGE'
) -> nn.Module:
    """
    Factory function to create GNN module.
    
    Args:
        config: Configuration dictionary
        node_feature_dims: Feature dimensions for each node type
        model_type: 'GraphSAGE' or 'GAT'
        
    Returns:
        GNN module
    """
    gnn_config = config.get('gnn', {})
    
    if model_type == 'GraphSAGE':
        return HeteroGraphSAGE(
            in_channels_dict=node_feature_dims,
            hidden_channels=gnn_config.get('hidden_channels', 128),
            out_channels=gnn_config.get('output_channels', 64),
            num_layers=gnn_config.get('num_layers', 3),
            dropout=gnn_config.get('dropout', 0.3),
            aggregation=gnn_config.get('aggregation', 'mean'),
            use_batch_norm=gnn_config.get('batch_norm', True),
            use_skip_connections=True
        )
    elif model_type == 'GAT':
        return HeteroGAT(
            in_channels_dict=node_feature_dims,
            hidden_channels=gnn_config.get('hidden_channels', 128),
            out_channels=gnn_config.get('output_channels', 64),
            num_layers=gnn_config.get('num_layers', 2),
            heads=gnn_config.get('attention_heads', 4),
            dropout=gnn_config.get('dropout', 0.3),
            attention_dropout=gnn_config.get('attention_dropout', 0.2)
        )
    else:
        raise ValueError(f"Unknown GNN type: {model_type}")
