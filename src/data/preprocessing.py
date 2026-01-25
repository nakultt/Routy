"""
Data Preprocessing Module for Supply Chain Disruption Prediction.

This module handles:
- Data loading and cleaning
- Feature engineering (temporal, spatial, financial)
- India-specific feature extraction (festivals, monsoons)
- Categorical encoding
- Temporal train/val/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from typing import Tuple, Dict, List, Optional, Any
from datetime import datetime
import warnings
import logging

# Try to import holidays for India-specific features
try:
    import holidays
    HOLIDAYS_AVAILABLE = True
except ImportError:
    HOLIDAYS_AVAILABLE = False

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class IndiaFeatureExtractor:
    """
    Extracts India-specific features for supply chain modeling.
    
    Includes:
    - Festival indicators (Diwali, Pongal, Holi, Durga Puja)
    - Monsoon season indicators
    - Regional risk factors
    - Trade route disruption indicators
    """
    
    def __init__(self, config: dict):
        self.config = config.get('india_features', {})
        self.enabled = self.config.get('enabled', True)
        
        # Initialize Indian holidays calendar
        if HOLIDAYS_AVAILABLE:
            self.india_holidays = holidays.India()
        else:
            self.india_holidays = None
            
        # Major festivals with high supply chain impact
        self.festival_periods = {
            'diwali': {'months': [10, 11], 'days_before': 15, 'days_after': 5},
            'pongal': {'months': [1], 'days_before': 7, 'days_after': 3},
            'holi': {'months': [3], 'days_before': 5, 'days_after': 2},
            'durga_puja': {'months': [9, 10], 'days_before': 10, 'days_after': 5},
            'eid': {'months': [4, 5, 6, 7], 'days_before': 7, 'days_after': 3},
            'christmas': {'months': [12], 'days_before': 15, 'days_after': 5},
        }
        
        # Monsoon periods
        self.monsoon_periods = {
            'southwest': {'start_month': 6, 'end_month': 9},
            'northeast': {'start_month': 10, 'end_month': 12}
        }
        
        # High-risk regions during monsoon
        self.monsoon_affected_regions = [
            'South Asia', 'Southeast Asia', 'West of USA ', 'West Africa'
        ]
        
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all India-specific features."""
        if not self.enabled:
            return df
            
        logger.info("Extracting India-specific features...")
        
        # Ensure date column is datetime
        if 'order_date' not in df.columns:
            logger.warning("order_date column not found, skipping India features")
            return df
            
        df = self._add_festival_features(df)
        df = self._add_monsoon_features(df)
        df = self._add_regional_risk_features(df)
        df = self._add_trade_route_features(df)
        
        return df
    
    def _add_festival_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add festival period indicators."""
        df['is_festival_period'] = 0
        df['festival_demand_multiplier'] = 1.0
        
        for festival, params in self.festival_periods.items():
            mask = df['order_date'].dt.month.isin(params['months'])
            df.loc[mask, 'is_festival_period'] = 1
            df.loc[mask, 'festival_demand_multiplier'] = 1.3  # 30% demand increase
            
        # Special handling for Diwali (highest impact)
        diwali_mask = df['order_date'].dt.month.isin([10, 11])
        df.loc[diwali_mask, 'festival_demand_multiplier'] = 1.5
        
        # Add Indian public holidays
        if self.india_holidays:
            df['is_indian_holiday'] = df['order_date'].apply(
                lambda x: 1 if x in self.india_holidays else 0
            )
        else:
            df['is_indian_holiday'] = 0
            
        return df
    
    def _add_monsoon_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add monsoon season indicators."""
        df['is_monsoon_season'] = 0
        df['monsoon_risk_factor'] = 0.0
        
        # Southwest monsoon (Jun-Sep)
        sw_mask = df['order_date'].dt.month.between(6, 9)
        df.loc[sw_mask, 'is_monsoon_season'] = 1
        df.loc[sw_mask, 'monsoon_risk_factor'] = 0.3
        
        # Northeast monsoon (Oct-Dec)
        ne_mask = df['order_date'].dt.month.between(10, 12)
        df.loc[ne_mask, 'is_monsoon_season'] = 1
        df.loc[ne_mask & (df['Order Region'].isin(['South Asia', 'Southeast Asia']))
               , 'monsoon_risk_factor'] = 0.25
        
        # Peak monsoon months (Jul-Aug) have higher risk
        peak_mask = df['order_date'].dt.month.isin([7, 8])
        df.loc[peak_mask, 'monsoon_risk_factor'] = 0.4
        
        return df
    
    def _add_regional_risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add regional risk indicators based on historical patterns."""
        # Risk scores by region (based on typical supply chain challenges)
        region_risk = {
            'South Asia': 0.25,
            'Southeast Asia': 0.20,
            'West Africa': 0.35,
            'Central Africa': 0.40,
            'East Africa': 0.30,
            'Western Europe': 0.10,
            'Northern Europe': 0.08,
            'Eastern Europe': 0.18,
            'Central America': 0.22,
            'South America': 0.20,
            'Oceania': 0.12,
            'Eastern Asia': 0.15,
            'West Asia': 0.28,
            'Central Asia': 0.30,
        }
        
        df['regional_risk_score'] = df['Order Region'].map(region_risk).fillna(0.15)
        
        # Market-based risk
        market_risk = {
            'Pacific Asia': 0.18,
            'USCA': 0.12,
            'Africa': 0.35,
            'Europe': 0.10,
            'LATAM': 0.22
        }
        df['market_risk_score'] = df['Market'].map(market_risk).fillna(0.15)
        
        return df
    
    def _add_trade_route_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trade route risk indicators (e.g., Red Sea crisis simulation)."""
        # Simulate Red Sea route impact for Europe/Asia trade
        df['red_sea_route_risk'] = 0.0
        
        # Orders between Asia and Europe are affected
        asia_to_europe = (
            (df['Market'].isin(['Pacific Asia', 'LATAM'])) & 
            (df['Order Region'].str.contains('Europe|Africa', case=False, na=False))
        )
        df.loc[asia_to_europe, 'red_sea_route_risk'] = 0.25
        
        # Chennai/Tamil Nadu port congestion simulation
        df['port_congestion_risk'] = 0.0
        south_asia_orders = df['Order Region'].str.contains('Asia', case=False, na=False)
        df.loc[south_asia_orders, 'port_congestion_risk'] = 0.15
        
        return df


class SupplyChainPreprocessor:
    """
    Main preprocessing class for supply chain data.
    
    Handles:
    - Data loading and validation
    - Missing value imputation
    - Feature engineering
    - Categorical encoding
    - Feature scaling
    - Temporal splitting
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.numerical_scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.india_extractor = IndiaFeatureExtractor(config)
        
        # Feature lists
        self.numerical_features = config.get('data', {}).get('numerical_features', [])
        self.categorical_features = config.get('data', {}).get('categorical_features', [])
        
        # Fitted state
        self._fitted = False
        
    def load_data(self, path: str) -> pd.DataFrame:
        """
        Load raw data and perform initial cleaning.
        
        Args:
            path: Path to CSV file
            
        Returns:
            Cleaned DataFrame
        """
        logger.info(f"Loading data from {path}")
        
        encoding = self.config.get('data', {}).get('encoding', 'latin-1')
        df = pd.read_csv(path, encoding=encoding)
        
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        
        # Parse datetime columns
        df['order_date'] = pd.to_datetime(
            df['order date (DateOrders)'], 
            format='mixed',
            errors='coerce'
        )
        
        # Handle shipping_date if it exists (old dataset)
        if 'shipping date (DateOrders)' in df.columns:
            df['shipping_date'] = pd.to_datetime(
                df['shipping date (DateOrders)'], 
                format='mixed',
                errors='coerce'
            )
        
        # Calculate delay if not already present (old dataset)
        if 'delay_days' not in df.columns:
            df['delay_days'] = (
                df['Days for shipping (real)'] - df['Days for shipment (scheduled)']
            )
        
        # Drop unnecessary columns
        drop_cols = [
            'Customer Email', 'Customer Password', 'Product Description',
            'Product Image', 'Customer Street', 'Order Zipcode', 
            'Customer Zipcode', 'Customer Fname', 'Customer Lname',
            'order date (DateOrders)', 'shipping date (DateOrders)'
        ]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
        
        # Remove rows with invalid dates
        df = df.dropna(subset=['order_date'])
        
        logger.info(f"After cleaning: {len(df)} records")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features for modeling.
        
        Includes:
        - Temporal features (month, day of week, quarter)
        - Financial ratios
        - Risk indicators
        - India-specific features
        """
        logger.info("Engineering features...")
        
        # =====================================================================
        # Temporal Features
        # =====================================================================
        df['order_month'] = df['order_date'].dt.month
        df['order_day'] = df['order_date'].dt.day
        df['order_dayofweek'] = df['order_date'].dt.dayofweek
        df['order_quarter'] = df['order_date'].dt.quarter
        df['order_year'] = df['order_date'].dt.year
        df['order_week'] = df['order_date'].dt.isocalendar().week.astype(int)
        df['order_hour'] = df['order_date'].dt.hour
        
        # Weekend indicator
        df['is_weekend'] = df['order_dayofweek'].isin([5, 6]).astype(int)
        
        # Month-end indicator (typically high order volume)
        df['is_month_end'] = (df['order_day'] >= 25).astype(int)
        
        # Quarter-end indicator
        df['is_quarter_end'] = (
            (df['order_month'].isin([3, 6, 9, 12])) & 
            (df['order_day'] >= 25)
        ).astype(int)
        
        # Time index for TFT (days since start)
        min_date = df['order_date'].min()
        df['time_idx'] = (df['order_date'] - min_date).dt.days
        
        # =====================================================================
        # Financial Features
        # =====================================================================
        # Use Product Price for value-based features (works for both old/new datasets)
        price_col = 'Product Price' if 'Product Price' in df.columns else 'Sales'
        
        if price_col in df.columns:
            price_quantiles = df[price_col].quantile([0.25, 0.5, 0.75])
            df['order_value_category'] = pd.cut(
                df[price_col],
                bins=[-np.inf, price_quantiles[0.25], price_quantiles[0.5], 
                      price_quantiles[0.75], np.inf],
                labels=['low', 'medium', 'high', 'premium']
            )
            
            # High value order flag
            df['is_high_value_order'] = (
                df[price_col] > df[price_col].quantile(0.75)
            ).astype(int)
        
        # Quantity-based features
        if 'Order Item Quantity' in df.columns:
            df['is_bulk_order'] = (df['Order Item Quantity'] >= 3).astype(int)
        else:
            df['is_bulk_order'] = 0
        
        # =====================================================================
        # Shipping Features
        # =====================================================================
        # Shipping delay ratio
        df['shipping_delay_ratio'] = (
            df['delay_days'] / (df['Days for shipment (scheduled)'] + 1e-6)
        )
        
        # Expected vs actual shipping time
        df['shipping_efficiency'] = (
            df['Days for shipment (scheduled)'] / (df['Days for shipping (real)'] + 1e-6)
        )
        
        # Shipping mode risk (updated for new shipping modes)
        shipping_risk = {
            'Standard Class': 0.4,
            'Second Class': 0.25,
            'First Class': 0.15,
            'Same Day': 0.05,
            'Ocean': 0.35,
            'Air Standard': 0.20,
            'Air Express': 0.10,
            'Ground': 0.30,
            'Rail': 0.25
        }
        if 'Shipping Mode' in df.columns:
            df['shipping_mode_risk'] = df['Shipping Mode'].map(shipping_risk).fillna(0.3)
        else:
            df['shipping_mode_risk'] = 0.3
        
        # =====================================================================
        # Geographic Features
        # =====================================================================
        # Distance from equator (proxy for tropical climate challenges)
        df['abs_latitude'] = df['Latitude'].abs()
        
        # Hemisphere
        df['is_southern_hemisphere'] = (df['Latitude'] < 0).astype(int)
        
        # =====================================================================
        # Customer/Route Features
        # =====================================================================
        # Use route_risk_score if available (new dataset)
        if 'route_risk_score' in df.columns:
            df['customer_segment_risk'] = df['route_risk_score']
        elif 'Customer Segment' in df.columns:
            # Customer segment risk (old dataset)
            segment_risk = {
                'Consumer': 0.20,
                'Corporate': 0.15,
                'Home Office': 0.25
            }
            df['customer_segment_risk'] = df['Customer Segment'].map(segment_risk).fillna(0.20)
        else:
            df['customer_segment_risk'] = 0.20
        
        # =====================================================================
        # India-Specific Features
        # =====================================================================
        df = self.india_extractor.extract_features(df)
        
        # =====================================================================
        # Aggregated Risk Score
        # =====================================================================
        df['composite_risk_score'] = (
            df.get('shipping_mode_risk', 0) * 0.25 +
            df.get('regional_risk_score', 0) * 0.25 +
            df.get('monsoon_risk_factor', 0) * 0.15 +
            df.get('red_sea_route_risk', 0) * 0.15 +
            df.get('customer_segment_risk', 0) * 0.10 +
            df.get('port_congestion_risk', 0) * 0.10
        )
        
        logger.info(f"Feature engineering complete. Total features: {len(df.columns)}")
        
        return df
    
    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical variables using LabelEncoder.
        
        Args:
            df: DataFrame with categorical columns
            fit: Whether to fit encoders (True for training data)
            
        Returns:
            DataFrame with encoded categorical columns
        """
        logger.info("Encoding categorical features...")
        
        categorical_cols = [
            'Type', 'Category Name', 'Shipping Mode',
            'Market', 'Order Region', 'Order Country', 'Customer Country',
            'Customer City', 'Order City', 'order_value_category',
            'disruption_type',  # New dataset
            # Old dataset columns (if present)
            'Customer Segment', 'Department Name', 'Order Status',
            'Delivery Status', 'Customer State'
        ]
        
        for col in categorical_cols:
            if col not in df.columns:
                continue
                
            encoded_col = f'{col}_encoded'
            
            # Convert to string first to handle Categorical dtype
            # This avoids the "Cannot setitem on a Categorical with a new category" error
            df[col] = df[col].astype(str).replace('nan', 'Unknown').replace('None', 'Unknown')
            
            if fit:
                self.label_encoders[col] = LabelEncoder()
                # Get unique values and ensure 'Unknown' is included for handling unseen values
                unique_values = list(df[col].unique())
                if 'Unknown' not in unique_values:
                    unique_values.append('Unknown')
                self.label_encoders[col].fit(unique_values)
                df[encoded_col] = self.label_encoders[col].transform(df[col])
            else:
                if col in self.label_encoders:
                    # Handle unseen categories by mapping to 'Unknown'
                    known_classes = set(self.label_encoders[col].classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_classes else 'Unknown'
                    )
                    df[encoded_col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            df: DataFrame with numerical columns
            fit: Whether to fit scaler (True for training data)
            
        Returns:
            DataFrame with scaled numerical columns
        """
        logger.info("Scaling numerical features...")
        
        numerical_cols = [
            'Days for shipping (real)', 'Days for shipment (scheduled)',
            'Product Price', 'Order Item Quantity', 
            'Latitude', 'Longitude', 'Sender_Latitude', 'Sender_Longitude',
            'delay_days', 'route_risk_score',
            'shipping_delay_ratio', 'shipping_efficiency', 'abs_latitude',
            'composite_risk_score',
            # Old dataset columns (if present)
            'Benefit per order', 'Sales per customer', 'Sales',
            'Order Item Discount', 'Order Item Total', 'Order Profit Per Order'
        ]
        
        # Filter to existing columns
        existing_numerical = [c for c in numerical_cols if c in df.columns]
        
        if not existing_numerical:
            return df
            
        # Handle missing values first
        df[existing_numerical] = df[existing_numerical].fillna(0)
        
        if fit:
            scaled_values = self.numerical_scaler.fit_transform(df[existing_numerical])
        else:
            scaled_values = self.numerical_scaler.transform(df[existing_numerical])
        
        # Create scaled column names
        for i, col in enumerate(existing_numerical):
            df[f'{col}_scaled'] = scaled_values[:, i]
        
        return df
    
    def temporal_split(
        self, 
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Chronological train/validation/test split.
        
        Ensures no data leakage by splitting based on time.
        
        Args:
            df: Full DataFrame sorted by date
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Performing temporal train/val/test split...")
        
        df = df.sort_values('order_date').reset_index(drop=True)
        n = len(df)
        
        test_size = self.config.get('data', {}).get('test_size', 0.1)
        val_size = self.config.get('data', {}).get('val_size', 0.1)
        
        train_end = int(n * (1 - test_size - val_size))
        val_end = int(n * (1 - test_size))
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        logger.info(f"Train dates: {train_df['order_date'].min()} to {train_df['order_date'].max()}")
        logger.info(f"Val dates: {val_df['order_date'].min()} to {val_df['order_date'].max()}")
        logger.info(f"Test dates: {test_df['order_date'].min()} to {test_df['order_date'].max()}")
        
        return train_df, val_df, test_df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform training data.
        
        Args:
            df: Raw training DataFrame
            
        Returns:
            Fully processed DataFrame
        """
        df = self.engineer_features(df)
        df = self.encode_categoricals(df, fit=True)
        df = self.scale_features(df, fit=True)
        self._fitted = True
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform validation/test data using fitted transformers.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Processed DataFrame
        """
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before transform")
            
        df = self.engineer_features(df)
        df = self.encode_categoricals(df, fit=False)
        df = self.scale_features(df, fit=False)
        return df
    
    def get_feature_names(self) -> Dict[str, List[str]]:
        """Get lists of feature names by type."""
        return {
            'numerical': self.numerical_features,
            'categorical': list(self.label_encoders.keys()),
            'temporal': [
                'order_month', 'order_day', 'order_dayofweek', 'order_quarter',
                'order_week', 'is_weekend', 'is_month_end', 'is_quarter_end'
            ],
            'india_specific': [
                'is_festival_period', 'festival_demand_multiplier',
                'is_indian_holiday', 'is_monsoon_season', 'monsoon_risk_factor',
                'regional_risk_score', 'market_risk_score', 'red_sea_route_risk',
                'port_congestion_risk'
            ]
        }


def create_time_series_features(
    df: pd.DataFrame,
    group_cols: List[str],
    value_col: str,
    window_sizes: List[int] = [7, 14, 30]
) -> pd.DataFrame:
    """
    Create rolling/lagged time-series features.
    
    Args:
        df: DataFrame with time-indexed data
        group_cols: Columns to group by
        value_col: Column to create features for
        window_sizes: Rolling window sizes
        
    Returns:
        DataFrame with additional time-series features
    """
    df = df.sort_values(['order_date'] + group_cols)
    
    for window in window_sizes:
        # Rolling mean
        df[f'{value_col}_rolling_mean_{window}d'] = (
            df.groupby(group_cols)[value_col]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        
        # Rolling std
        df[f'{value_col}_rolling_std_{window}d'] = (
            df.groupby(group_cols)[value_col]
            .transform(lambda x: x.rolling(window, min_periods=1).std())
        )
        
        # Lag features
        df[f'{value_col}_lag_{window}d'] = (
            df.groupby(group_cols)[value_col]
            .transform(lambda x: x.shift(window))
        )
    
    # Fill NaN values from rolling operations
    df = df.fillna(method='bfill').fillna(0)
    
    return df
