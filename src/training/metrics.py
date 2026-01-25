"""
Evaluation Metrics for Supply Chain Disruption Prediction.

Includes:
- Classification metrics (AUC-ROC, F1, Precision, Recall)
- Regression metrics (MAE, RMSE, MAPE)
- Quantile metrics (coverage, calibration)
- Graph-specific metrics
- Interpretability metrics
"""

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, precision_recall_curve,
    average_precision_score, mean_absolute_error, mean_squared_error,
    r2_score, log_loss
)
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class DisruptionMetrics:
    """
    Comprehensive metrics for supply chain disruption prediction.
    
    Computes:
    - Binary classification metrics
    - Multi-class severity metrics
    - Regression metrics for delay prediction
    - Calibration metrics for probabilities
    """
    
    def __init__(self, threshold: float = 0.5):
        """
        Initialize metrics calculator.
        
        Args:
            threshold: Probability threshold for binary classification
        """
        self.threshold = threshold
        
    def compute(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predictions: Predicted probabilities (0-1)
            targets: True binary labels (0 or 1)
            threshold: Optional custom threshold
            
        Returns:
            Dict with metric names and values
        """
        threshold = threshold or self.threshold
        
        # Ensure predictions are probabilities
        if predictions.max() > 1 or predictions.min() < 0:
            predictions = self._to_probabilities(predictions)
        
        # Binary predictions using threshold
        binary_preds = (predictions >= threshold).astype(int)
        
        # Handle edge cases
        if len(np.unique(targets)) < 2:
            logger.warning("Only one class present in targets, AUC undefined")
            auc = 0.5
        else:
            try:
                auc = roc_auc_score(targets, predictions)
            except ValueError:
                auc = 0.5
        
        metrics = {
            'auc': auc,
            'accuracy': accuracy_score(targets, binary_preds),
            'f1': f1_score(targets, binary_preds, zero_division=0),
            'precision': precision_score(targets, binary_preds, zero_division=0),
            'recall': recall_score(targets, binary_preds, zero_division=0),
            'specificity': self._specificity(targets, binary_preds),
            'balanced_accuracy': self._balanced_accuracy(targets, binary_preds),
        }
        
        # Add log loss if valid
        try:
            predictions_clipped = np.clip(predictions, 1e-7, 1 - 1e-7)
            metrics['log_loss'] = log_loss(targets, predictions_clipped)
        except ValueError:
            metrics['log_loss'] = float('inf')
        
        return metrics
    
    def compute_all(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        delay_preds: Optional[np.ndarray] = None,
        delay_targets: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute all metrics including regression.
        
        Args:
            predictions: Disruption probabilities
            targets: Binary disruption labels
            delay_preds: Optional delay predictions (quantiles or point)
            delay_targets: Optional actual delay values
            
        Returns:
            Comprehensive metrics dict
        """
        metrics = self.compute(predictions, targets)
        
        # Add regression metrics if delay predictions provided
        if delay_preds is not None and delay_targets is not None:
            if delay_preds.ndim == 2:
                # Quantile predictions - use median (0.5 quantile)
                median_idx = delay_preds.shape[1] // 2
                point_preds = delay_preds[:, median_idx]
            else:
                point_preds = delay_preds
            
            reg_metrics = self.compute_regression(point_preds, delay_targets)
            metrics.update({f'delay_{k}': v for k, v in reg_metrics.items()})
            
            # Quantile coverage if applicable
            if delay_preds.ndim == 2:
                quantiles = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
                coverage = self.compute_quantile_coverage(
                    delay_preds, delay_targets, quantiles
                )
                metrics.update(coverage)
        
        return metrics
    
    def compute_regression(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute regression metrics for delay prediction.
        
        Args:
            predictions: Predicted delay values
            targets: Actual delay values
            
        Returns:
            Dict with MAE, RMSE, MAPE, R²
        """
        # Handle NaN
        valid_mask = ~(np.isnan(predictions) | np.isnan(targets))
        predictions = predictions[valid_mask]
        targets = targets[valid_mask]
        
        if len(predictions) == 0:
            return {'mae': float('inf'), 'rmse': float('inf'), 'mape': float('inf'), 'r2': 0.0}
        
        mae = mean_absolute_error(targets, predictions)
        rmse = np.sqrt(mean_squared_error(targets, predictions))
        
        # MAPE (avoid division by zero)
        non_zero_mask = targets != 0
        if non_zero_mask.sum() > 0:
            mape = np.mean(np.abs((targets[non_zero_mask] - predictions[non_zero_mask]) 
                                   / targets[non_zero_mask])) * 100
        else:
            mape = float('inf')
        
        r2 = r2_score(targets, predictions) if len(targets) > 1 else 0.0
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2
        }
    
    def compute_quantile_coverage(
        self,
        quantile_preds: np.ndarray,
        targets: np.ndarray,
        quantiles: List[float]
    ) -> Dict[str, float]:
        """
        Check if quantile predictions cover actual values at expected rates.
        
        Args:
            quantile_preds: Predictions for each quantile (n_samples, n_quantiles)
            targets: Actual values
            quantiles: List of quantile levels
            
        Returns:
            Coverage rate for each quantile
        """
        coverage = {}
        
        for i, q in enumerate(quantiles):
            # What fraction of true values are below the q-quantile prediction?
            actual_coverage = np.mean(targets <= quantile_preds[:, i])
            coverage[f'coverage_q{int(q*100)}'] = actual_coverage
            
            # Calibration error (difference from expected)
            coverage[f'calibration_error_q{int(q*100)}'] = abs(actual_coverage - q)
        
        # Mean calibration error
        calibration_errors = [v for k, v in coverage.items() if 'calibration_error' in k]
        coverage['mean_calibration_error'] = np.mean(calibration_errors)
        
        # Prediction interval coverage (e.g., 90% interval)
        if len(quantiles) >= 7:
            # Assuming quantiles [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
            lower_90 = quantile_preds[:, 1]  # 0.1 quantile
            upper_90 = quantile_preds[:, 5]  # 0.9 quantile
            coverage['interval_coverage_90'] = np.mean(
                (targets >= lower_90) & (targets <= upper_90)
            )
        
        return coverage
    
    def confusion_matrix_analysis(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Detailed confusion matrix analysis.
        
        Returns:
            Dict with confusion matrix and derived metrics
        """
        threshold = threshold or self.threshold
        binary_preds = (predictions >= threshold).astype(int)
        
        cm = confusion_matrix(targets, binary_preds)
        
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            # Handle edge cases
            tn = fp = fn = tp = 0
            if len(np.unique(targets)) == 1:
                if targets[0] == 0:
                    tn = len(targets) - (binary_preds == 1).sum()
                    fp = (binary_preds == 1).sum()
                else:
                    tp = (binary_preds == 1).sum()
                    fn = len(targets) - (binary_preds == 1).sum()
        
        return {
            'confusion_matrix': cm,
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp + 1e-8),
            'sensitivity': tp / (tp + fn + 1e-8),
            'ppv': tp / (tp + fp + 1e-8),  # Positive predictive value
            'npv': tn / (tn + fn + 1e-8),  # Negative predictive value
            'false_positive_rate': fp / (fp + tn + 1e-8),
            'false_negative_rate': fn / (fn + tp + 1e-8),
        }
    
    def find_optimal_threshold(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        metric: str = 'f1'
    ) -> Tuple[float, float]:
        """
        Find optimal classification threshold.
        
        Args:
            predictions: Predicted probabilities
            targets: True labels
            metric: Metric to optimize ('f1', 'balanced_accuracy', 'youden')
            
        Returns:
            Tuple of (optimal_threshold, metric_value)
        """
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_threshold = 0.5
        best_score = 0
        
        for thresh in thresholds:
            binary_preds = (predictions >= thresh).astype(int)
            
            if metric == 'f1':
                score = f1_score(targets, binary_preds, zero_division=0)
            elif metric == 'balanced_accuracy':
                score = self._balanced_accuracy(targets, binary_preds)
            elif metric == 'youden':
                # Youden's J statistic = sensitivity + specificity - 1
                sensitivity = recall_score(targets, binary_preds, zero_division=0)
                specificity = self._specificity(targets, binary_preds)
                score = sensitivity + specificity - 1
            else:
                score = accuracy_score(targets, binary_preds)
            
            if score > best_score:
                best_score = score
                best_threshold = thresh
        
        return best_threshold, best_score
    
    def _to_probabilities(self, x: np.ndarray) -> np.ndarray:
        """Convert logits to probabilities using sigmoid."""
        return 1 / (1 + np.exp(-x))
    
    def _specificity(self, targets: np.ndarray, predictions: np.ndarray) -> float:
        """Calculate specificity (true negative rate)."""
        tn = np.sum((targets == 0) & (predictions == 0))
        fp = np.sum((targets == 0) & (predictions == 1))
        return tn / (tn + fp + 1e-8)
    
    def _balanced_accuracy(self, targets: np.ndarray, predictions: np.ndarray) -> float:
        """Calculate balanced accuracy."""
        sensitivity = recall_score(targets, predictions, zero_division=0)
        specificity = self._specificity(targets, predictions)
        return (sensitivity + specificity) / 2


class GraphMetrics:
    """
    Graph-specific metrics for supply chain network analysis.
    """
    
    @staticmethod
    def compute_node_metrics(
        node_predictions: Dict[str, np.ndarray],
        node_targets: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute per-node-type metrics.
        
        Args:
            node_predictions: Predictions per node type
            node_targets: Targets per node type
            
        Returns:
            Metrics for each node type
        """
        metrics = {}
        calculator = DisruptionMetrics()
        
        for node_type in node_predictions:
            if node_type in node_targets:
                preds = node_predictions[node_type]
                targets = node_targets[node_type]
                
                node_metrics = calculator.compute(preds, targets)
                for k, v in node_metrics.items():
                    metrics[f'{node_type}_{k}'] = v
        
        return metrics
    
    @staticmethod
    def compute_edge_metrics(
        edge_predictions: np.ndarray,
        edge_targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute edge-level prediction metrics.
        
        Useful for link/risk prediction tasks.
        """
        calculator = DisruptionMetrics()
        return calculator.compute(edge_predictions, edge_targets)


class InterpretabilityMetrics:
    """
    Metrics for model interpretability and attention analysis.
    """
    
    @staticmethod
    def attention_entropy(attention_weights: np.ndarray) -> float:
        """
        Calculate entropy of attention weights.
        
        Higher entropy = more uniform attention (less focused)
        Lower entropy = more focused attention
        """
        # Normalize to ensure sum = 1
        attention_weights = attention_weights / (attention_weights.sum() + 1e-8)
        
        # Avoid log(0)
        attention_weights = np.clip(attention_weights, 1e-10, 1)
        
        entropy = -np.sum(attention_weights * np.log(attention_weights))
        return entropy
    
    @staticmethod
    def attention_concentration(attention_weights: np.ndarray, top_k: int = 3) -> float:
        """
        Calculate concentration of attention on top-k elements.
        
        Returns fraction of attention on top-k elements.
        """
        sorted_weights = np.sort(attention_weights.flatten())[::-1]
        return sorted_weights[:top_k].sum() / (sorted_weights.sum() + 1e-8)
    
    @staticmethod
    def feature_importance_correlation(
        predicted_importance: np.ndarray,
        true_importance: np.ndarray
    ) -> float:
        """
        Correlation between predicted and ground-truth feature importance.
        """
        return np.corrcoef(predicted_importance, true_importance)[0, 1]
    
    @staticmethod
    def modality_balance(graph_weight: float, temporal_weight: float) -> Dict[str, float]:
        """
        Analyze balance between graph and temporal modalities.
        """
        total = graph_weight + temporal_weight
        return {
            'graph_contribution': graph_weight / total,
            'temporal_contribution': temporal_weight / total,
            'modality_entropy': InterpretabilityMetrics.attention_entropy(
                np.array([graph_weight, temporal_weight])
            )
        }


def compute_all_metrics(
    outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """
    Convenience function to compute all metrics from model outputs.
    
    Args:
        outputs: Model output dict with 'disruption_prob', 'delay_quantiles', etc.
        targets: Target dict with 'target', 'delay_target'
        
    Returns:
        Comprehensive metrics dict
    """
    calculator = DisruptionMetrics()
    
    # Convert to numpy
    preds = outputs['disruption_prob'].detach().cpu().numpy()
    labels = targets['target'].cpu().numpy()
    
    metrics = calculator.compute(preds, labels)
    
    # Add regression if available
    if 'delay_quantiles' in outputs and 'delay_target' in targets:
        delay_preds = outputs['delay_quantiles'].detach().cpu().numpy()
        delay_labels = targets['delay_target'].cpu().numpy()
        
        # Use median for point prediction
        if delay_preds.ndim == 2:
            point_preds = delay_preds[:, delay_preds.shape[1] // 2]
        else:
            point_preds = delay_preds
        
        reg_metrics = calculator.compute_regression(point_preds, delay_labels)
        metrics.update({f'delay_{k}': v for k, v in reg_metrics.items()})
    
    # Add interpretability metrics if attention available
    if 'fusion_weights' in outputs and outputs['fusion_weights'] is not None:
        fusion_weights = outputs['fusion_weights'].detach().cpu().numpy()
        if fusion_weights.ndim > 1:
            fusion_weights = fusion_weights.mean(axis=0)
        
        interp_metrics = InterpretabilityMetrics()
        metrics['attention_entropy'] = interp_metrics.attention_entropy(fusion_weights)
    
    return metrics
