"""
PyTorch Dataset Classes for Supply Chain Disruption Prediction.

Provides:
- SupplyChainDataset: Graph-based dataset for GNN
- TemporalDataset: Time-series dataset for TFT
- FusionDataset: Combined dataset for GNN-TFT fusion
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import HeteroData, Data
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class SupplyChainDataset(Dataset):
    """
    Dataset for supply chain disruption prediction.
    
    Each sample contains:
    - Order features (numerical + categorical)
    - Temporal features (for TFT)
    - Graph context (node indices)
    - Labels (Late_delivery_risk, delay_days)
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        graph_builder,
        sequence_length: int = 30,
        prediction_length: int = 7,
        feature_cols: List[str] = None,
        mode: str = 'train'
    ):
        """
        Initialize dataset.
        
        Args:
            df: Preprocessed DataFrame
            graph_builder: SupplyChainGraphBuilder instance with node mappings
            sequence_length: Number of historical time steps
            prediction_length: Number of future time steps to predict
            feature_cols: List of feature column names
            mode: 'train', 'val', or 'test'
        """
        self.df = df.reset_index(drop=True)
        self.graph_builder = graph_builder
        self.sequence_length = sequence_length
        self.prediction_length = prediction_length
        self.mode = mode
        
        # Default feature columns
        if feature_cols is None:
            self.feature_cols = self._get_default_features()
        else:
            self.feature_cols = [c for c in feature_cols if c in df.columns]
        
        # Target columns
        self.target_col = 'Late_delivery_risk'
        self.delay_col = 'delay_days'
        
        # Get valid indices
        self.valid_indices = self._get_valid_indices()
        
        logger.info(f"Created {mode} dataset with {len(self.valid_indices)} samples")
    
    def _get_default_features(self) -> List[str]:
        """Get default feature columns."""
        candidate_cols = [
            # Numerical features (both old and new datasets)
            'Order Item Quantity', 'Product Price',
            'Days for shipment (scheduled)',
            'route_risk_score',
            
            # Old dataset specific
            'Sales', 'Order Profit Per Order',
            'profit_margin', 'discount_rate_actual',
            
            # Temporal features
            'order_month', 'order_dayofweek', 'order_quarter',
            'is_weekend', 'is_month_end', 'order_hour',
            
            # India features
            'is_festival_period', 'festival_demand_multiplier',
            'is_monsoon_season', 'monsoon_risk_factor',
            'regional_risk_score', 'red_sea_route_risk',
            'composite_risk_score',
            
            # Encoded categoricals
            'Shipping Mode_encoded', 'Market_encoded',
            'Order Region_encoded', 'Category Name_encoded',
            'Customer Segment_encoded', 'shipping_mode_risk',
            'Customer Country_encoded', 'disruption_type_encoded'
        ]
        
        return [c for c in candidate_cols if c in self.df.columns]
    
    def _get_valid_indices(self) -> List[int]:
        """Get indices with valid data."""
        valid = (
            self.df[self.target_col].notna() &
            self.df[self.feature_cols].notna().all(axis=1)
        )
        return self.df[valid].index.tolist()
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Dictionary with:
            - features: Order features tensor
            - temporal: Historical time-series features
            - target: Binary disruption label
            - delay_target: Delay days (regression target)
            - customer_idx: Customer node index in graph
            - product_idx: Product node index in graph
            - region_idx: Region node index in graph
        """
        real_idx = self.valid_indices[idx]
        row = self.df.iloc[real_idx]
        
        # Order features
        features = torch.tensor(
            row[self.feature_cols].values.astype(np.float32),
            dtype=torch.float
        )
        
        # Target
        target = torch.tensor(row[self.target_col], dtype=torch.float)
        
        # Delay target (for regression)
        delay_target = torch.tensor(
            row.get(self.delay_col, 0), dtype=torch.float
        )
        
        # Get graph node indices (supports both old and new dataset)
        # New dataset: use sender/receiver/region
        # Old dataset: use customer/product/region
        if 'sender' in self.graph_builder.node_mappings:
            # New dataset
            sender_idx = self._get_node_index('sender', row.get('Order City'))
            receiver_idx = self._get_node_index('receiver', row.get('Customer City'))
            region_idx = self._get_node_index('region', row.get('Order Region'))
            node1_idx = sender_idx
            node2_idx = receiver_idx
        else:
            # Old dataset
            node1_idx = self._get_node_index('customer', row.get('Customer Id'))
            node2_idx = self._get_node_index('product', row.get('Product Card Id'))
            region_idx = self._get_node_index('region', row.get('Order Region'))
        
        # Create temporal sequence from nearby records
        temporal = self._get_temporal_sequence(real_idx)
        
        return {
            'features': features,
            'temporal': temporal,
            'target': target,
            'delay_target': delay_target,
            'customer_idx': torch.tensor(node1_idx, dtype=torch.long),
            'product_idx': torch.tensor(node2_idx, dtype=torch.long),
            'region_idx': torch.tensor(region_idx, dtype=torch.long),
            'idx': torch.tensor(real_idx, dtype=torch.long)
        }
    
    def _get_node_index(self, node_type: str, node_id: Any) -> int:
        """Get node index from graph builder mapping."""
        if self.graph_builder is None:
            return 0
            
        mappings = self.graph_builder.node_mappings.get(node_type, {})
        return mappings.get(node_id, 0)
    
    def _get_temporal_sequence(self, center_idx: int) -> torch.Tensor:
        """
        Get temporal sequence around the current order.
        
        Uses orders from the same region to build historical context.
        """
        # Get the region for this order
        current_region = self.df.iloc[center_idx].get('Order Region')
        
        # Get historical orders from same region
        region_mask = self.df['Order Region'] == current_region
        region_indices = self.df[region_mask].index[
            self.df[region_mask].index < center_idx
        ]
        
        # Take last sequence_length orders
        seq_indices = list(region_indices[-self.sequence_length:])
        
        # Temporal features to include (works with both datasets)
        temporal_features = [
            'delay_days', 'Order Item Quantity',
            'composite_risk_score', 'Late_delivery_risk',
            'route_risk_score', 'Product Price',
            'Sales'  # Old dataset
        ]
        temporal_features = [c for c in temporal_features if c in self.df.columns]
        
        # Build sequence
        if len(seq_indices) > 0:
            seq_data = self.df.iloc[seq_indices][temporal_features].fillna(0).values
        else:
            seq_data = np.zeros((1, len(temporal_features)))
        
        # Pad if necessary
        if len(seq_data) < self.sequence_length:
            padding = np.zeros((self.sequence_length - len(seq_data), len(temporal_features)))
            seq_data = np.vstack([padding, seq_data])
        
        return torch.tensor(seq_data.astype(np.float32), dtype=torch.float)


class TemporalDataset(Dataset):
    """
    Time-series dataset for Temporal Fusion Transformer.
    
    Creates sequences grouped by entity (region, customer, product).
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        group_col: str = 'Order Region',
        encoder_length: int = 30,
        prediction_length: int = 7,
        target_col: str = 'Late_delivery_risk'
    ):
        """
        Initialize temporal dataset.
        
        Args:
            df: DataFrame sorted by time
            group_col: Column to group sequences by
            encoder_length: Historical sequence length
            prediction_length: Prediction horizon
            target_col: Target variable
        """
        self.df = df.sort_values('order_date').reset_index(drop=True)
        self.group_col = group_col
        self.encoder_length = encoder_length
        self.prediction_length = prediction_length
        self.target_col = target_col
        
        # Feature columns for time-series (support both datasets)
        self.ts_features = [
            'delay_days', 'Order Item Quantity',
            'is_weekend', 'is_festival_period', 'is_monsoon_season',
            'Product Price'
        ]
        self.ts_features = [c for c in self.ts_features if c in df.columns]
        
        # Create sequences
        self.sequences = self._create_sequences()
        
        logger.info(f"Created {len(self.sequences)} temporal sequences")
    
    def _create_sequences(self) -> List[Dict]:
        """Create sequence indices for each group."""
        sequences = []
        
        for group, group_df in self.df.groupby(self.group_col):
            indices = group_df.index.tolist()
            
            # Create sliding windows
            for i in range(len(indices) - self.encoder_length - self.prediction_length + 1):
                encoder_end = i + self.encoder_length
                decoder_end = encoder_end + self.prediction_length
                
                sequences.append({
                    'group': group,
                    'encoder_indices': indices[i:encoder_end],
                    'decoder_indices': indices[encoder_end:decoder_end]
                })
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sequence sample."""
        seq_info = self.sequences[idx]
        
        # Encoder sequence (historical)
        encoder_df = self.df.loc[seq_info['encoder_indices']]
        encoder_features = encoder_df[self.ts_features].fillna(0).values
        encoder_target = encoder_df[self.target_col].fillna(0).values
        
        # Decoder sequence (prediction horizon)
        decoder_df = self.df.loc[seq_info['decoder_indices']]
        decoder_target = decoder_df[self.target_col].fillna(0).values
        
        # Known future features (time features we know in advance)
        known_features = ['is_weekend', 'is_festival_period', 'is_monsoon_season']
        known_features = [c for c in known_features if c in self.df.columns]
        decoder_known = decoder_df[known_features].fillna(0).values if known_features else np.zeros((len(decoder_df), 1))
        
        return {
            'encoder_features': torch.tensor(encoder_features, dtype=torch.float),
            'encoder_target': torch.tensor(encoder_target, dtype=torch.float),
            'decoder_target': torch.tensor(decoder_target, dtype=torch.float),
            'decoder_known': torch.tensor(decoder_known, dtype=torch.float),
            'group_idx': torch.tensor(hash(seq_info['group']) % 10000, dtype=torch.long)
        }


class FusionDataset(Dataset):
    """
    Combined dataset for GNN-TFT fusion model.
    
    Provides both graph context and temporal sequences.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        graph_data: HeteroData,
        graph_builder,
        encoder_length: int = 30,
        prediction_length: int = 7
    ):
        """
        Initialize fusion dataset.
        
        Args:
            df: Preprocessed DataFrame
            graph_data: Pre-built HeteroData graph
            graph_builder: Graph builder with node mappings
            encoder_length: Historical sequence length
            prediction_length: Prediction horizon
        """
        self.df = df.sort_values('order_date').reset_index(drop=True)
        self.graph_data = graph_data
        self.graph_builder = graph_builder
        self.encoder_length = encoder_length
        self.prediction_length = prediction_length
        
        # Feature sets
        self.order_features = self._get_order_features()
        self.temporal_features = self._get_temporal_features()
        
        # Create samples
        self.samples = self._create_samples()
        
        logger.info(f"Created fusion dataset with {len(self.samples)} samples")
    
    def _get_order_features(self) -> List[str]:
        """Get static order features."""
        candidates = [
            # Both datasets
            'Order Item Quantity', 'Product Price',
            'shipping_mode_risk', 'composite_risk_score',
            'route_risk_score',
            
            # New dataset encoded columns
            'Shipping Mode_encoded', 'Market_encoded',
            'Category Name_encoded', 'Customer Country_encoded',
            'disruption_type_encoded',
            
            # Old dataset specific
            'Sales', 'profit_margin', 'discount_rate_actual',
            'Customer Segment_encoded'
        ]
        return [c for c in candidates if c in self.df.columns]
    
    def _get_temporal_features(self) -> List[str]:
        """Get temporal features for sequences."""
        candidates = [
            'delay_days', 'Order Item Quantity',
            'is_weekend', 'is_festival_period', 'is_monsoon_season',
            'Product Price'
        ]
        return [c for c in candidates if c in self.df.columns]
    
    def _create_samples(self) -> List[Dict]:
        """Create sample indices."""
        samples = []
        
        # Group by region for temporal sequences
        for region, group_df in self.df.groupby('Order Region'):
            indices = group_df.index.tolist()
            
            # Start from encoder_length to have enough history
            for i in range(self.encoder_length, len(indices)):
                samples.append({
                    'target_idx': indices[i],
                    'history_indices': indices[max(0, i - self.encoder_length):i],
                    'region': region
                })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a fusion sample."""
        sample = self.samples[idx]
        target_row = self.df.loc[sample['target_idx']]
        
        # Order features
        order_features = torch.tensor(
            target_row[self.order_features].fillna(0).values.astype(np.float32),
            dtype=torch.float
        )
        
        # Temporal sequence
        history_df = self.df.loc[sample['history_indices']]
        temporal_seq = torch.tensor(
            history_df[self.temporal_features].fillna(0).values.astype(np.float32),
            dtype=torch.float
        )
        
        # Pad if necessary
        if len(temporal_seq) < self.encoder_length:
            padding = torch.zeros(self.encoder_length - len(temporal_seq), len(self.temporal_features))
            temporal_seq = torch.cat([padding, temporal_seq], dim=0)
        
        # Graph node indices (support both old and new datasets)
        if 'sender' in self.graph_builder.node_mappings:
            # New dataset: use sender/receiver
            customer_idx = self.graph_builder.node_mappings.get('sender', {}).get(
                target_row.get('Order City'), 0
            )
            product_idx = self.graph_builder.node_mappings.get('receiver', {}).get(
                target_row.get('Customer City'), 0
            )
        else:
            # Old dataset: use customer/product
            customer_idx = self.graph_builder.node_mappings.get('customer', {}).get(
                target_row.get('Customer Id'), 0
            )
            product_idx = self.graph_builder.node_mappings.get('product', {}).get(
                target_row.get('Product Card Id'), 0
            )
        
        region_idx = self.graph_builder.node_mappings.get('region', {}).get(
            sample['region'], 0
        )
        
        # Targets
        target = torch.tensor(target_row['Late_delivery_risk'], dtype=torch.float)
        delay = torch.tensor(target_row.get('delay_days', 0), dtype=torch.float)
        
        return {
            'order_features': order_features,
            'temporal_seq': temporal_seq,
            'target': target,
            'delay_target': delay,
            'customer_idx': torch.tensor(customer_idx, dtype=torch.long),
            'product_idx': torch.tensor(product_idx, dtype=torch.long),
            'region_idx': torch.tensor(region_idx, dtype=torch.long)
        }


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train/val/test datasets.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
