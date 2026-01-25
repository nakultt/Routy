"""
Graph Builder Module for Supply Chain Networks.

Constructs heterogeneous graphs from supply chain transaction data:
- Node types: Sender (Hub), Receiver (Customer), Region, Category
- Edge types: routes_to, belongs_to, etc.

Supports both old dataset (with Customer Id, Product Card Id) and 
new diverse dataset (location-based).
"""

import pandas as pd
import numpy as np
import networkx as nx
import torch
from torch_geometric.data import HeteroData, Data
from torch_geometric.transforms import ToUndirected
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class SupplyChainGraphBuilder:
    """
    Builds heterogeneous supply chain graphs from transaction data.
    
    Graph Structure (New Dataset):
    - Nodes: Sender Hubs, Receiver Locations, Regions, Categories
    - Edges: Sender-routes_to-Receiver, Route-belongs_to-Region, etc.
    
    Graph Structure (Old Dataset):
    - Nodes: Customers, Products, Regions, Categories
    - Edges: Customer-purchases-Product, Customer-ships_to-Region, etc.
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.graph_config = config.get('graph', {})
        
        # Node type mappings (id -> index)
        self.node_mappings: Dict[str, Dict[Any, int]] = {}
        
        # Reverse mappings (index -> id)
        self.reverse_mappings: Dict[str, Dict[int, Any]] = {}
        
        # Node feature dimensions
        self.node_feature_dims: Dict[str, int] = {}
        
        # Statistics for normalization
        self.stats: Dict[str, Dict[str, float]] = {}
        
        # Detect which dataset type we're working with
        self.dataset_type = None
        
    def build_heterogeneous_graph(self, df: pd.DataFrame) -> HeteroData:
        """
        Build a PyTorch Geometric HeteroData object.
        
        Args:
            df: Preprocessed DataFrame with transaction data
            
        Returns:
            HeteroData object with node/edge features and indices
        """
        logger.info("Building heterogeneous supply chain graph...")
        
        # Detect dataset type
        self.dataset_type = self._detect_dataset_type(df)
        logger.info(f"Detected dataset type: {self.dataset_type}")
        
        data = HeteroData()
        
        if self.dataset_type == 'new':
            # New diverse dataset - location-based graph
            data = self._build_location_based_graph(data, df)
        else:
            # Old dataset - ID-based graph
            data = self._build_id_based_graph(data, df)
        
        # Add reverse edges for message passing
        data = self._add_reverse_edges(data)
        
        # Log graph statistics
        self._log_graph_stats(data)
        
        return data
    
    def _detect_dataset_type(self, df: pd.DataFrame) -> str:
        """Detect if we're using old or new dataset format."""
        if 'Customer Id' in df.columns and 'Product Card Id' in df.columns:
            return 'old'
        elif 'Order City' in df.columns and 'Sender_Latitude' in df.columns:
            return 'new'
        else:
            # Default to new if unsure
            logger.warning("Could not definitively detect dataset type, defaulting to 'new'")
            return 'new'
    
    def _build_location_based_graph(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Build graph from new diverse dataset (location-based)."""
        logger.info("Building location-based graph for new dataset...")
        
        # Add nodes
        data = self._add_sender_hub_nodes(data, df)
        data = self._add_receiver_nodes(data, df)
        data = self._add_region_nodes_new(data, df)
        data = self._add_category_nodes_new(data, df)
        
        # Add edges
        data = self._add_route_edges(data, df)
        data = self._add_receiver_region_edges(data, df)
        
        return data
    
    def _add_sender_hub_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add sender hub (distribution center) nodes."""
        logger.info("Adding sender hub nodes...")
        
        # Aggregate by sender city
        sender_agg = df.groupby('Order City').agg({
            'Sender_Latitude': 'first',
            'Sender_Longitude': 'first',
            'Order Country': 'first',
            'Market': 'first',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean',
            'Days for shipping (real)': 'mean',
            'route_risk_score': 'mean' if 'route_risk_score' in df.columns else 'size',
            'Product Price': 'mean' if 'Product Price' in df.columns else 'size'
        }).reset_index()
        
        # Add order count
        order_counts = df.groupby('Order City').size().reset_index(name='order_count')
        sender_agg = sender_agg.merge(order_counts, on='Order City')
        
        sender_agg.columns = [
            'hub', 'latitude', 'longitude', 'country', 'market',
            'late_risk_rate', 'avg_delay', 'avg_shipping_days',
            'route_risk', 'avg_price', 'order_count'
        ]
        
        sender_agg = sender_agg.fillna(0)
        
        # Create node mapping
        self.node_mappings['sender'] = {
            hub: idx for idx, hub in enumerate(sender_agg['hub'])
        }
        self.reverse_mappings['sender'] = {
            idx: hub for hub, idx in self.node_mappings['sender'].items()
        }
        
        # Encode market as numeric
        market_encoded = pd.factorize(sender_agg['market'])[0]
        sender_agg['market_encoded'] = market_encoded
        
        # Node features tensor
        feature_cols = [
            'latitude', 'longitude', 'late_risk_rate', 'avg_delay',
            'avg_shipping_days', 'route_risk', 'avg_price', 'order_count',
            'market_encoded'
        ]
        features = sender_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'sender')
        
        data['sender'].x = torch.tensor(features, dtype=torch.float)
        data['sender'].num_nodes = len(sender_agg)
        
        self.node_feature_dims['sender'] = features.shape[1]
        
        logger.info(f"Added {len(sender_agg)} sender hub nodes with {features.shape[1]} features")
        
        return data
    
    def _add_receiver_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add receiver (customer location) nodes."""
        logger.info("Adding receiver nodes...")
        
        # Aggregate by customer city
        receiver_agg = df.groupby('Customer City').agg({
            'Latitude': 'first',
            'Longitude': 'first',
            'Customer Country': 'first',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean',
            'Days for shipping (real)': 'mean',
            'Product Price': 'mean' if 'Product Price' in df.columns else 'size'
        }).reset_index()
        
        # Add order count
        order_counts = df.groupby('Customer City').size().reset_index(name='order_count')
        receiver_agg = receiver_agg.merge(order_counts, on='Customer City')
        
        receiver_agg.columns = [
            'city', 'latitude', 'longitude', 'country',
            'late_risk_rate', 'avg_delay', 'avg_shipping_days',
            'avg_price', 'order_count'
        ]
        
        receiver_agg = receiver_agg.fillna(0)
        
        # Create node mapping
        self.node_mappings['receiver'] = {
            city: idx for idx, city in enumerate(receiver_agg['city'])
        }
        self.reverse_mappings['receiver'] = {
            idx: city for city, idx in self.node_mappings['receiver'].items()
        }
        
        # Encode country as numeric
        country_encoded = pd.factorize(receiver_agg['country'])[0]
        receiver_agg['country_encoded'] = country_encoded
        
        feature_cols = [
            'latitude', 'longitude', 'late_risk_rate', 'avg_delay',
            'avg_shipping_days', 'avg_price', 'order_count', 'country_encoded'
        ]
        features = receiver_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'receiver')
        
        data['receiver'].x = torch.tensor(features, dtype=torch.float)
        data['receiver'].num_nodes = len(receiver_agg)
        
        self.node_feature_dims['receiver'] = features.shape[1]
        
        logger.info(f"Added {len(receiver_agg)} receiver nodes with {features.shape[1]} features")
        
        return data
    
    def _add_region_nodes_new(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add region nodes for new dataset."""
        logger.info("Adding region nodes...")
        
        # Use Order Region
        region_agg = df.groupby('Order Region').agg({
            'Latitude': 'mean',
            'Longitude': 'mean',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean',
            'route_risk_score': 'mean' if 'route_risk_score' in df.columns else 'size'
        }).reset_index()
        
        # Add order count
        order_counts = df.groupby('Order Region').size().reset_index(name='order_count')
        region_agg = region_agg.merge(order_counts, on='Order Region')
        
        region_agg.columns = [
            'region', 'latitude', 'longitude', 'late_risk_rate',
            'avg_delay', 'route_risk', 'order_count'
        ]
        
        region_agg = region_agg.fillna(0)
        
        self.node_mappings['region'] = {
            rid: idx for idx, rid in enumerate(region_agg['region'])
        }
        self.reverse_mappings['region'] = {
            idx: rid for rid, idx in self.node_mappings['region'].items()
        }
        
        feature_cols = [
            'latitude', 'longitude', 'late_risk_rate', 'avg_delay',
            'route_risk', 'order_count'
        ]
        features = region_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'region')
        
        data['region'].x = torch.tensor(features, dtype=torch.float)
        data['region'].num_nodes = len(region_agg)
        
        self.node_feature_dims['region'] = features.shape[1]
        
        logger.info(f"Added {len(region_agg)} region nodes with {features.shape[1]} features")
        
        return data
    
    def _add_category_nodes_new(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add category nodes for new dataset."""
        logger.info("Adding category nodes...")
        
        category_agg = df.groupby('Category Name').agg({
            'Product Price': 'mean' if 'Product Price' in df.columns else 'size',
            'Late_delivery_risk': 'mean',
            'Order Item Quantity': 'mean' if 'Order Item Quantity' in df.columns else 'size',
            'delay_days': 'mean'
        }).reset_index()
        
        # Add order count
        order_counts = df.groupby('Category Name').size().reset_index(name='order_count')
        category_agg = category_agg.merge(order_counts, on='Category Name')
        
        category_agg.columns = [
            'category', 'avg_price', 'late_risk_rate', 'avg_quantity',
            'avg_delay', 'order_count'
        ]
        
        category_agg = category_agg.fillna(0)
        
        # Encode category as numeric
        category_encoded = pd.factorize(category_agg['category'])[0]
        category_agg['category_encoded'] = category_encoded
        
        self.node_mappings['category'] = {
            cat: idx for idx, cat in enumerate(category_agg['category'])
        }
        self.reverse_mappings['category'] = {
            idx: cat for cat, idx in self.node_mappings['category'].items()
        }
        
        feature_cols = [
            'avg_price', 'late_risk_rate', 'avg_quantity', 'avg_delay',
            'order_count', 'category_encoded'
        ]
        features = category_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'category')
        
        data['category'].x = torch.tensor(features, dtype=torch.float)
        data['category'].num_nodes = len(category_agg)
        
        self.node_feature_dims['category'] = features.shape[1]
        
        logger.info(f"Added {len(category_agg)} category nodes with {features.shape[1]} features")
        
        return data
    
    def _add_route_edges(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add sender -> receiver route edges."""
        logger.info("Adding route edges...")
        
        # Aggregate edges
        edge_df = df.groupby(['Order City', 'Customer City']).agg({
            'Days for shipping (real)': 'mean',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean',
            'route_risk_score': 'mean' if 'route_risk_score' in df.columns else 'size'
        }).reset_index()
        
        # Add shipment count
        shipment_counts = df.groupby(['Order City', 'Customer City']).size().reset_index(name='shipment_count')
        edge_df = edge_df.merge(shipment_counts, on=['Order City', 'Customer City'])
        
        edge_df.columns = [
            'sender', 'receiver', 'avg_shipping_days', 'late_risk',
            'avg_delay', 'route_risk', 'shipment_count'
        ]
        
        # Map to indices
        src_indices = edge_df['sender'].map(self.node_mappings['sender'])
        dst_indices = edge_df['receiver'].map(self.node_mappings['receiver'])
        
        # Filter valid edges
        valid_mask = src_indices.notna() & dst_indices.notna()
        
        src = src_indices[valid_mask].values.astype(np.int64)
        dst = dst_indices[valid_mask].values.astype(np.int64)
        
        data['sender', 'routes_to', 'receiver'].edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        
        # Edge features
        edge_features = edge_df[valid_mask][
            ['avg_shipping_days', 'late_risk', 'avg_delay', 'route_risk', 'shipment_count']
        ].values.astype(np.float32)
        
        data['sender', 'routes_to', 'receiver'].edge_attr = torch.tensor(
            edge_features, dtype=torch.float
        )
        
        logger.info(f"Added {len(src)} route edges")
        
        return data
    
    def _add_receiver_region_edges(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add receiver -> region edges."""
        logger.info("Adding receiver-region edges...")
        
        edge_df = df[['Customer City', 'Order Region']].drop_duplicates()
        
        src_indices = edge_df['Customer City'].map(self.node_mappings['receiver'])
        dst_indices = edge_df['Order Region'].map(self.node_mappings['region'])
        
        valid_mask = src_indices.notna() & dst_indices.notna()
        
        src = src_indices[valid_mask].values.astype(np.int64)
        dst = dst_indices[valid_mask].values.astype(np.int64)
        
        data['receiver', 'in_region', 'region'].edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        
        logger.info(f"Added {len(src)} receiver-region edges")
        
        return data
    
    def _build_id_based_graph(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Build graph from old dataset (ID-based) - legacy support."""
        logger.info("Building ID-based graph for old dataset...")
        
        # Add nodes for each type
        data = self._add_customer_nodes(data, df)
        data = self._add_product_nodes(data, df)
        data = self._add_region_nodes(data, df)
        data = self._add_category_nodes(data, df)
        
        # Add edges
        data = self._add_purchase_edges(data, df)
        data = self._add_shipping_edges(data, df)
        data = self._add_product_category_edges(data, df)
        
        return data
    
    def _add_customer_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add customer nodes (old dataset)."""
        logger.info("Adding customer nodes...")
        
        agg_dict = {
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean'
        }
        
        # Add optional columns
        if 'Sales' in df.columns:
            agg_dict['Sales'] = ['mean', 'sum', 'std']
        if 'Order Profit Per Order' in df.columns:
            agg_dict['Order Profit Per Order'] = 'mean'
        if 'Order Item Quantity' in df.columns:
            agg_dict['Order Item Quantity'] = ['mean', 'sum']
        if 'Customer Segment_encoded' in df.columns:
            agg_dict['Customer Segment_encoded'] = 'first'
        if 'composite_risk_score' in df.columns:
            agg_dict['composite_risk_score'] = 'mean'
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        
        customer_agg = df.groupby('Customer Id').agg(agg_dict).reset_index()
        
        # Flatten column names
        customer_agg.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                                for col in customer_agg.columns.values]
        
        customer_agg = customer_agg.fillna(0)
        
        # Create node mapping
        cid_col = 'Customer Id' if 'Customer Id' in customer_agg.columns else customer_agg.columns[0]
        self.node_mappings['customer'] = {
            cid: idx for idx, cid in enumerate(customer_agg[cid_col])
        }
        self.reverse_mappings['customer'] = {
            idx: cid for cid, idx in self.node_mappings['customer'].items()
        }
        
        # Use all numeric columns as features
        feature_cols = [c for c in customer_agg.columns if c != cid_col]
        features = customer_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'customer')
        
        data['customer'].x = torch.tensor(features, dtype=torch.float)
        data['customer'].num_nodes = len(customer_agg)
        
        self.node_feature_dims['customer'] = features.shape[1]
        
        logger.info(f"Added {len(customer_agg)} customer nodes with {features.shape[1]} features")
        
        return data
    
    def _add_product_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add product nodes (old dataset)."""
        logger.info("Adding product nodes...")
        
        agg_dict = {
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean'
        }
        
        if 'Product Price' in df.columns:
            agg_dict['Product Price'] = 'first'
        if 'Category Name_encoded' in df.columns:
            agg_dict['Category Name_encoded'] = 'first'
        if 'Order Item Quantity' in df.columns:
            agg_dict['Order Item Quantity'] = 'sum'
        if 'Sales' in df.columns:
            agg_dict['Sales'] = ['sum', 'mean']
        if 'Order Profit Per Order' in df.columns:
            agg_dict['Order Profit Per Order'] = 'mean'
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        
        product_agg = df.groupby('Product Card Id').agg(agg_dict).reset_index()
        
        product_agg.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                               for col in product_agg.columns.values]
        
        product_agg = product_agg.fillna(0)
        
        pid_col = 'Product Card Id' if 'Product Card Id' in product_agg.columns else product_agg.columns[0]
        self.node_mappings['product'] = {
            pid: idx for idx, pid in enumerate(product_agg[pid_col])
        }
        self.reverse_mappings['product'] = {
            idx: pid for pid, idx in self.node_mappings['product'].items()
        }
        
        feature_cols = [c for c in product_agg.columns if c != pid_col]
        features = product_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'product')
        
        data['product'].x = torch.tensor(features, dtype=torch.float)
        data['product'].num_nodes = len(product_agg)
        
        self.node_feature_dims['product'] = features.shape[1]
        
        logger.info(f"Added {len(product_agg)} product nodes with {features.shape[1]} features")
        
        return data
    
    def _add_region_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add region nodes (old dataset)."""
        logger.info("Adding region nodes...")
        
        agg_dict = {
            'Latitude': 'mean',
            'Longitude': 'mean',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean'
        }
        
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        if 'Sales' in df.columns:
            agg_dict['Sales'] = ['sum', 'mean']
        if 'regional_risk_score' in df.columns:
            agg_dict['regional_risk_score'] = 'first'
        if 'monsoon_risk_factor' in df.columns:
            agg_dict['monsoon_risk_factor'] = 'mean'
        if 'Market_encoded' in df.columns:
            agg_dict['Market_encoded'] = 'first'
        
        region_agg = df.groupby('Order Region').agg(agg_dict).reset_index()
        
        region_agg.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                              for col in region_agg.columns.values]
        
        region_agg = region_agg.fillna(0)
        
        rid_col = 'Order Region' if 'Order Region' in region_agg.columns else region_agg.columns[0]
        self.node_mappings['region'] = {
            rid: idx for idx, rid in enumerate(region_agg[rid_col])
        }
        self.reverse_mappings['region'] = {
            idx: rid for rid, idx in self.node_mappings['region'].items()
        }
        
        feature_cols = [c for c in region_agg.columns if c != rid_col]
        features = region_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'region')
        
        data['region'].x = torch.tensor(features, dtype=torch.float)
        data['region'].num_nodes = len(region_agg)
        
        self.node_feature_dims['region'] = features.shape[1]
        
        logger.info(f"Added {len(region_agg)} region nodes with {features.shape[1]} features")
        
        return data
    
    def _add_category_nodes(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add category nodes (old dataset)."""
        logger.info("Adding category nodes...")
        
        agg_dict = {
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean'
        }
        
        if 'Category Name_encoded' in df.columns:
            agg_dict['Category Name_encoded'] = 'first'
        if 'Product Price' in df.columns:
            agg_dict['Product Price'] = 'mean'
        if 'Order Item Quantity' in df.columns:
            agg_dict['Order Item Quantity'] = ['sum', 'mean']
        if 'Sales' in df.columns:
            agg_dict['Sales'] = ['sum', 'mean']
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        
        category_agg = df.groupby('Category Name').agg(agg_dict).reset_index()
        
        category_agg.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                                for col in category_agg.columns.values]
        
        category_agg = category_agg.fillna(0)
        
        cat_col = 'Category Name' if 'Category Name' in category_agg.columns else category_agg.columns[0]
        self.node_mappings['category'] = {
            cat: idx for idx, cat in enumerate(category_agg[cat_col])
        }
        self.reverse_mappings['category'] = {
            idx: cat for cat, idx in self.node_mappings['category'].items()
        }
        
        feature_cols = [c for c in category_agg.columns if c != cat_col]
        features = category_agg[feature_cols].values.astype(np.float32)
        features = self._normalize_features(features, 'category')
        
        data['category'].x = torch.tensor(features, dtype=torch.float)
        data['category'].num_nodes = len(category_agg)
        
        self.node_feature_dims['category'] = features.shape[1]
        
        logger.info(f"Added {len(category_agg)} category nodes with {features.shape[1]} features")
        
        return data
    
    def _add_purchase_edges(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add customer -> product purchase edges (old dataset)."""
        logger.info("Adding purchase edges...")
        
        agg_dict = {'Late_delivery_risk': 'mean'}
        if 'Sales' in df.columns:
            agg_dict['Sales'] = 'sum'
        if 'Order Item Quantity' in df.columns:
            agg_dict['Order Item Quantity'] = 'sum'
        if 'Order Profit Per Order' in df.columns:
            agg_dict['Order Profit Per Order'] = 'sum'
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        
        edge_df = df.groupby(['Customer Id', 'Product Card Id']).agg(agg_dict).reset_index()
        
        edge_df.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                           for col in edge_df.columns.values]
        
        # Map to indices
        src_indices = edge_df['Customer Id'].map(self.node_mappings['customer'])
        dst_indices = edge_df['Product Card Id'].map(self.node_mappings['product'])
        
        # Filter valid edges
        valid_mask = src_indices.notna() & dst_indices.notna()
        
        src = src_indices[valid_mask].values.astype(np.int64)
        dst = dst_indices[valid_mask].values.astype(np.int64)
        
        data['customer', 'purchases', 'product'].edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        
        # Edge features
        feature_cols = [c for c in edge_df.columns if c not in ['Customer Id', 'Product Card Id']]
        if feature_cols:
            edge_features = edge_df[valid_mask][feature_cols].values.astype(np.float32)
            data['customer', 'purchases', 'product'].edge_attr = torch.tensor(
                edge_features, dtype=torch.float
            )
        
        logger.info(f"Added {len(src)} purchase edges")
        
        return data
    
    def _add_shipping_edges(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add customer -> region shipping edges (old dataset)."""
        logger.info("Adding shipping edges...")
        
        agg_dict = {
            'Days for shipping (real)': 'mean',
            'Late_delivery_risk': 'mean',
            'delay_days': 'mean'
        }
        if 'Order Id' in df.columns:
            agg_dict['Order Id'] = 'nunique'
        
        edge_df = df.groupby(['Customer Id', 'Order Region']).agg(agg_dict).reset_index()
        
        edge_df.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                           for col in edge_df.columns.values]
        
        src_indices = edge_df['Customer Id'].map(self.node_mappings['customer'])
        dst_indices = edge_df['Order Region'].map(self.node_mappings['region'])
        
        valid_mask = src_indices.notna() & dst_indices.notna()
        
        src = src_indices[valid_mask].values.astype(np.int64)
        dst = dst_indices[valid_mask].values.astype(np.int64)
        
        data['customer', 'ships_to', 'region'].edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        
        feature_cols = [c for c in edge_df.columns if c not in ['Customer Id', 'Order Region']]
        if feature_cols:
            edge_features = edge_df[valid_mask][feature_cols].values.astype(np.float32)
            data['customer', 'ships_to', 'region'].edge_attr = torch.tensor(
                edge_features, dtype=torch.float
            )
        
        logger.info(f"Added {len(src)} shipping edges")
        
        return data
    
    def _add_product_category_edges(self, data: HeteroData, df: pd.DataFrame) -> HeteroData:
        """Add product -> category edges (old dataset)."""
        logger.info("Adding product-category edges...")
        
        edge_df = df[['Product Card Id', 'Category Name']].drop_duplicates()
        
        src_indices = edge_df['Product Card Id'].map(self.node_mappings['product'])
        dst_indices = edge_df['Category Name'].map(self.node_mappings['category'])
        
        valid_mask = src_indices.notna() & dst_indices.notna()
        
        src = src_indices[valid_mask].values.astype(np.int64)
        dst = dst_indices[valid_mask].values.astype(np.int64)
        
        data['product', 'belongs_to', 'category'].edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        
        logger.info(f"Added {len(src)} product-category edges")
        
        return data
    
    def _add_reverse_edges(self, data: HeteroData) -> HeteroData:
        """Add reverse edges for bidirectional message passing."""
        logger.info("Adding reverse edges...")
        
        edge_types = list(data.edge_types)
        
        for edge_type in edge_types:
            src_type, relation, dst_type = edge_type
            rev_relation = f'rev_{relation}'
            
            if (dst_type, rev_relation, src_type) not in data.edge_types:
                # Reverse edge index
                data[dst_type, rev_relation, src_type].edge_index = (
                    data[edge_type].edge_index.flip(0)
                )
                
                # Copy edge attributes if they exist
                if hasattr(data[edge_type], 'edge_attr'):
                    data[dst_type, rev_relation, src_type].edge_attr = (
                        data[edge_type].edge_attr
                    )
        
        return data
    
    def _normalize_features(self, features: np.ndarray, node_type: str) -> np.ndarray:
        """Normalize features using z-score normalization."""
        mean = features.mean(axis=0)
        std = features.std(axis=0) + 1e-8
        
        self.stats[node_type] = {'mean': mean, 'std': std}
        
        return (features - mean) / std
    
    def _log_graph_stats(self, data: HeteroData):
        """Log graph statistics."""
        logger.info("=" * 50)
        logger.info("Graph Statistics:")
        logger.info("=" * 50)
        
        # Node statistics
        for node_type in data.node_types:
            num_nodes = data[node_type].num_nodes
            num_features = data[node_type].x.shape[1] if hasattr(data[node_type], 'x') else 0
            logger.info(f"  {node_type}: {num_nodes} nodes, {num_features} features")
        
        # Edge statistics
        for edge_type in data.edge_types:
            num_edges = data[edge_type].edge_index.shape[1]
            has_attr = hasattr(data[edge_type], 'edge_attr')
            logger.info(f"  {edge_type}: {num_edges} edges, has_attr={has_attr}")
        
        logger.info("=" * 50)
    
    def get_node_feature_dims(self) -> Dict[str, int]:
        """Get the feature dimensions for each node type."""
        return self.node_feature_dims.copy()
    
    def get_node_mappings(self) -> Dict[str, Dict]:
        """Get the node ID to index mappings."""
        return self.node_mappings.copy()


class SimpleGraphBuilder:
    """
    Simplified graph builder for homogeneous graphs.
    
    Creates a single-type graph where:
    - Nodes are order locations (lat/long clusters)
    - Edges connect related orders
    """
    
    def __init__(self, config: dict):
        self.config = config
        
    def build_order_graph(self, df: pd.DataFrame) -> Data:
        """
        Build a simple homogeneous graph of orders.
        
        Args:
            df: Order DataFrame
            
        Returns:
            PyTorch Geometric Data object
        """
        # Use a subset for simplicity
        df = df.head(10000).copy()
        
        # Node features (adapt to available columns)
        feature_cols = []
        for col in ['delay_days', 'Order Item Quantity', 'composite_risk_score', 
                    'Late_delivery_risk', 'route_risk_score', 'Product Price']:
            if col in df.columns:
                feature_cols.append(col)
        
        if not feature_cols:
            feature_cols = ['Late_delivery_risk', 'delay_days']
        
        existing_cols = [c for c in feature_cols if c in df.columns]
        x = torch.tensor(df[existing_cols].fillna(0).values, dtype=torch.float)
        
        # Labels
        y = torch.tensor(df['Late_delivery_risk'].values, dtype=torch.long)
        
        # Create edges based on same region
        region_groups = df.groupby('Order Region').indices
        
        edge_list = []
        for region, indices in region_groups.items():
            indices = list(indices)
            # Connect nodes in same region (limit connections)
            for i, idx1 in enumerate(indices[:50]):
                for idx2 in indices[i+1:i+6]:  # Connect to 5 nearest
                    edge_list.append([idx1, idx2])
                    edge_list.append([idx2, idx1])
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        return Data(x=x, edge_index=edge_index, y=y)
