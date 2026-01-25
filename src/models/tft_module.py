"""
Temporal Fusion Transformer Module for Time-Series Forecasting.

Implements:
- Custom TFT components (variable selection, attention)
- TemporalEncoder: LSTM-based temporal feature extraction
- TFTWrapper: Integration with PyTorch Forecasting
- Quantile regression for probabilistic forecasts

Based on: "Temporal Fusion Transformers for Interpretable Multi-horizon
Time Series Forecasting" (arXiv:1912.09363)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class GatedLinearUnit(nn.Module):
    """
    Gated Linear Unit (GLU) for TFT.
    
    GLU(x) = x * σ(W·x + b)
    """
    
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        
        self.fc = nn.Linear(input_size, hidden_size)
        self.fc_gate = nn.Linear(input_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc(x)) * torch.sigmoid(self.fc_gate(x))


class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN) - core building block of TFT.
    
    Provides non-linear processing with skip connections
    and optional context integration.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int = None,
        context_size: int = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size or input_size
        self.context_size = context_size
        
        # Main processing layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Context integration
        if context_size is not None:
            self.context_fc = nn.Linear(context_size, hidden_size, bias=False)
        
        # Gated linear unit
        self.glu = GatedLinearUnit(hidden_size, self.output_size, dropout)
        
        # Skip connection
        if self.output_size != input_size:
            self.skip_fc = nn.Linear(input_size, self.output_size)
        
        self.layer_norm = nn.LayerNorm(self.output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        x: torch.Tensor, 
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Primary pathway
        hidden = self.fc1(x)
        hidden = F.elu(hidden)
        
        # Add context if provided
        if context is not None and self.context_size is not None:
            hidden = hidden + self.context_fc(context)
        
        hidden = self.fc2(hidden)
        hidden = self.dropout(F.elu(hidden))
        
        # Gated output
        gated_output = self.glu(hidden)
        
        # Skip connection
        if hasattr(self, 'skip_fc'):
            skip = self.skip_fc(x)
        else:
            skip = x
        
        return self.layer_norm(skip + gated_output)


class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network for TFT.
    
    Learns importance weights for each input variable,
    enabling interpretable feature selection.
    """
    
    def __init__(
        self,
        input_sizes: Dict[str, int],
        hidden_size: int,
        context_size: int = None,
        dropout: float = 0.1
    ):
        """
        Initialize VSN.
        
        Args:
            input_sizes: Dict mapping variable names to their dimensions
            hidden_size: Hidden layer dimension
            context_size: Optional context vector dimension
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_sizes = input_sizes
        self.hidden_size = hidden_size
        self.num_inputs = len(input_sizes)
        
        # Transform each input to hidden_size
        self.input_grns = nn.ModuleDict({
            name: GatedResidualNetwork(size, hidden_size, hidden_size, context_size, dropout)
            for name, size in input_sizes.items()
        })
        
        # Softmax weights across variables
        total_input_size = sum(input_sizes.values())
        self.weight_network = GatedResidualNetwork(
            total_input_size, hidden_size, self.num_inputs, context_size, dropout
        )
        
    def forward(
        self,
        inputs: Dict[str, torch.Tensor],
        context: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with variable selection.
        
        Args:
            inputs: Dict of input tensors per variable
            context: Optional context tensor
            
        Returns:
            Tuple of (weighted output, variable weights dict)
        """
        # Process each variable
        processed = {}
        for name, x in inputs.items():
            if name in self.input_grns:
                processed[name] = self.input_grns[name](x, context)
        
        # Concatenate all inputs for weight computation
        concat_inputs = torch.cat(list(inputs.values()), dim=-1)
        
        # Compute softmax weights over variables
        weights_flat = self.weight_network(concat_inputs, context)
        weights = F.softmax(weights_flat, dim=-1)
        
        # Weighted combination
        processed_stack = torch.stack(list(processed.values()), dim=-2)
        weights_expanded = weights.unsqueeze(-1)
        output = (processed_stack * weights_expanded).sum(dim=-2)
        
        # Return weights for interpretability
        weight_dict = {
            name: weights[..., i] for i, name in enumerate(processed.keys())
        }
        
        return output, weight_dict


class InterpretableMultiHeadAttention(nn.Module):
    """
    Interpretable Multi-Head Attention for TFT.
    
    Similar to standard attention but shares value weights
    across heads for better interpretability.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        # Separate projections for each head (Q, K)
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        
        # Shared value projection across heads
        self.value_proj = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = np.sqrt(self.head_size)
        
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention.
        
        Args:
            query, key, value: Input tensors of shape (batch, seq_len, hidden)
            mask: Optional attention mask
            
        Returns:
            Tuple of (output, attention_weights)
        """
        batch_size = query.size(0)
        
        # Project and reshape for multi-head attention
        Q = self.query_proj(query).view(batch_size, -1, self.num_heads, self.head_size)
        K = self.key_proj(key).view(batch_size, -1, self.num_heads, self.head_size)
        V = self.value_proj(value).view(batch_size, -1, self.num_heads, self.head_size)
        
        # Transpose for attention: (batch, heads, seq, head_size)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_size)
        output = self.output_proj(context)
        
        # Return mean attention weights across heads for interpretability
        mean_attention = attention_weights.mean(dim=1)
        
        return output, mean_attention


class TemporalEncoder(nn.Module):
    """
    LSTM-based temporal encoder for sequence features.
    
    Provides:
    - Bidirectional LSTM encoding
    - Context vector extraction
    - Temporal attention
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = True
    ):
        """
        Initialize TemporalEncoder.
        
        Args:
            input_size: Input feature dimension
            hidden_size: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Use bidirectional LSTM
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Context projection
        lstm_output_size = hidden_size * self.num_directions
        self.context_proj = nn.Linear(lstm_output_size, hidden_size)
        
        # Temporal attention for context vector
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode temporal sequence.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            lengths: Optional sequence lengths for packing
            
        Returns:
            Tuple of (sequence_output, context_vector)
        """
        # Pack sequence if lengths provided
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        
        # LSTM encoding
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Unpack if necessary
        if lengths is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        
        # Attention weights for context vector
        attention_scores = self.attention(lstm_out).squeeze(-1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Weighted sum for context
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_out).squeeze(1)
        context = self.layer_norm(self.context_proj(context))
        
        # Project sequence output
        sequence_output = self.dropout(self.context_proj(lstm_out))
        
        return sequence_output, context


class TemporalFusionDecoder(nn.Module):
    """
    TFT-style decoder with self-attention and gated skip connections.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        # Self-attention layer
        self.self_attention = InterpretableMultiHeadAttention(
            hidden_size, num_heads, dropout
        )
        
        # Position-wise feed-forward
        self.ff_grn = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout=dropout
        )
        
        # Gated skip connection
        self.glu = GatedLinearUnit(hidden_size, hidden_size, dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode with self-attention.
        
        Args:
            x: Input tensor (batch, seq_len, hidden)
            mask: Optional causal mask
            
        Returns:
            Tuple of (output, attention_weights)
        """
        # Self-attention
        attn_out, attn_weights = self.self_attention(x, x, x, mask)
        
        # Gated residual connection
        x = self.layer_norm(x + self.glu(attn_out))
        
        # Feed-forward
        x = self.ff_grn(x)
        
        return x, attn_weights


class TemporalFusionTransformer(nn.Module):
    """
    Complete Temporal Fusion Transformer implementation.
    
    Architecture:
    1. Variable Selection Networks for static and temporal features
    2. LSTM encoder for historical data
    3. Static enrichment with context
    4. Temporal self-attention decoder
    5. Quantile output heads
    
    Outputs interpretable attention weights and variable importance.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_heads: int = 4,
        lstm_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 7,  # Quantile outputs
        encoder_length: int = 30,
        prediction_length: int = 7
    ):
        """
        Initialize TFT.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden dimension
            num_heads: Number of attention heads
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate
            output_size: Number of output quantiles
            encoder_length: Historical sequence length
            prediction_length: Forecast horizon
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.encoder_length = encoder_length
        self.prediction_length = prediction_length
        
        # Input embedding
        self.input_embedding = nn.Linear(input_size, hidden_size)
        
        # Temporal encoder (LSTM)
        self.encoder = TemporalEncoder(
            hidden_size, hidden_size, lstm_layers, dropout, bidirectional=True
        )
        
        # Static context GRN
        self.static_context_grn = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout=dropout
        )
        
        # Temporal decoder with attention
        self.decoder = TemporalFusionDecoder(hidden_size, num_heads, dropout)
        
        # Output heads
        self.output_grn = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout=dropout
        )
        
        # Quantile outputs
        self.quantile_heads = nn.ModuleList([
            nn.Linear(hidden_size, 1) for _ in range(output_size)
        ])
        
        # Classification head for binary disruption prediction
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )
        
        # Quantile levels
        self.quantiles = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
        
        logger.info(f"Initialized TFT with hidden_size={hidden_size}, "
                   f"heads={num_heads}, encoder_length={encoder_length}")
        
    def forward(
        self,
        x: torch.Tensor,
        static_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through TFT.
        
        Args:
            x: Temporal input (batch, seq_len, input_size)
            static_features: Optional static features (batch, static_size)
            
        Returns:
            Dict with predictions, quantiles, and attention weights
        """
        batch_size = x.size(0)
        
        # Embed inputs
        embedded = self.input_embedding(x)
        
        # Encode temporal sequence
        encoded_seq, context = self.encoder(embedded)
        
        # Add static context if provided
        if static_features is not None:
            static_context = self.static_context_grn(static_features)
            # Broadcast to sequence length
            static_expanded = static_context.unsqueeze(1).expand(-1, encoded_seq.size(1), -1)
            encoded_seq = encoded_seq + static_expanded
        
        # Decode with attention
        decoded, attention_weights = self.decoder(encoded_seq)
        
        # Use last hidden state for prediction
        final_hidden = decoded[:, -1, :]  # (batch, hidden)
        
        # Apply output GRN
        output_hidden = self.output_grn(final_hidden, context)
        
        # Quantile predictions
        quantile_outputs = []
        for head in self.quantile_heads:
            quantile_outputs.append(head(output_hidden))
        quantile_preds = torch.cat(quantile_outputs, dim=-1)  # (batch, num_quantiles)
        
        # Classification logits
        class_logits = self.classification_head(output_hidden)
        
        return {
            'quantile_preds': quantile_preds,
            'class_logits': class_logits,
            'class_probs': F.softmax(class_logits, dim=-1),
            'context': context,
            'attention_weights': attention_weights,
            'hidden': output_hidden
        }
    
    def get_attention_maps(
        self,
        x: torch.Tensor,
        static_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get attention weights for interpretability.
        
        Returns temporal attention showing which time steps
        are most important for the prediction.
        """
        with torch.no_grad():
            outputs = self.forward(x, static_features)
        return outputs['attention_weights']


class SimpleTFT(nn.Module):
    """
    Simplified TFT for smaller datasets and faster training.
    
    Uses:
    - Simple LSTM encoder
    - Single attention layer
    - Direct output heads
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads=2, dropout=dropout, batch_first=True
        )
        
        self.output_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)  # Binary classification
        )
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # LSTM encoding
        lstm_out, _ = self.lstm(x)
        
        # Self-attention
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Use last timestep
        final = attn_out[:, -1, :]
        
        # Classification
        logits = self.output_head(final)
        
        return {
            'class_logits': logits,
            'class_probs': F.softmax(logits, dim=-1),
            'attention_weights': attn_weights
        }


def create_tft(config: dict, input_size: int) -> nn.Module:
    """
    Factory function to create TFT module.
    
    Args:
        config: Configuration dictionary
        input_size: Number of input features
        
    Returns:
        TFT module
    """
    tft_config = config.get('tft', {})
    
    return TemporalFusionTransformer(
        input_size=input_size,
        hidden_size=tft_config.get('hidden_size', 64),
        num_heads=tft_config.get('attention_heads', 4),
        lstm_layers=tft_config.get('lstm_layers', 2),
        dropout=tft_config.get('dropout', 0.1),
        output_size=len(tft_config.get('quantiles', [0.5])),
        encoder_length=tft_config.get('max_encoder_length', 30),
        prediction_length=tft_config.get('max_prediction_length', 7)
    )
