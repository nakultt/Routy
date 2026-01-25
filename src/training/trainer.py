"""
Training Pipeline for GNN-TFT Fusion Model.

Features:
- Full training loop with validation
- MLflow experiment tracking
- Early stopping
- Learning rate scheduling
- Mixed precision training (for RTX 4060)
- Gradient accumulation
- Model checkpointing
- Ray Tune hyperparameter optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch_geometric.data import HeteroData
import numpy as np
from typing import Dict, Optional, List, Tuple, Callable, Any
from pathlib import Path
from tqdm import tqdm
import time
import yaml
import logging

# MLflow
try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    
# Ray Tune
try:
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

from .metrics import DisruptionMetrics, compute_all_metrics

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Monitors validation metric and stops training
    if no improvement for patience epochs.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = 'max'
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum improvement required
            mode: 'max' for metrics like AUC, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score
            
        Returns:
            True if should stop training
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs: logits (N, C), targets: class indices (N,)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class QuantileLoss(nn.Module):
    """
    Quantile (Pinball) Loss for probabilistic regression.
    """
    
    def __init__(self, quantiles: List[float] = None):
        super().__init__()
        self.quantiles = quantiles or [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute quantile loss.
        
        Args:
            predictions: (batch, num_quantiles)
            targets: (batch,)
            
        Returns:
            Scalar loss
        """
        if targets.dim() == 1:
            targets = targets.unsqueeze(1).expand_as(predictions)
        
        errors = targets - predictions
        
        losses = []
        for i, q in enumerate(self.quantiles):
            quantile_error = torch.max((q - 1) * errors[:, i], q * errors[:, i])
            losses.append(quantile_error)
        
        return torch.stack(losses, dim=1).mean()


# Import F for FocalLoss
import torch.nn.functional as F


class FusionTrainer:
    """
    Complete trainer for GNN-TFT Fusion Model.
    
    Features:
    - Multi-task learning (classification + regression)
    - MLflow experiment tracking
    - Mixed precision training
    - Gradient accumulation
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: torch.device = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: GNN-TFT fusion model
            config: Configuration dictionary
            device: Training device (auto-detected if None)
        """
        self.model = model
        self.config = config
        self.training_config = config.get('training', {})
        
        # Device setup
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model.to(self.device)
        
        logger.info(f"Training on device: {self.device}")
        if self.device.type == 'cuda':
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.training_config.get('learning_rate', 0.001),
            weight_decay=self.training_config.get('weight_decay', 0.0001)
        )
        
        # Learning rate scheduler
        scheduler_type = self.training_config.get('scheduler', 'reduce_on_plateau')
        if scheduler_type == 'reduce_on_plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.training_config.get('scheduler_factor', 0.5),
                patience=self.training_config.get('scheduler_patience', 5)
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=10, T_mult=2
            )
        else:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=20, gamma=0.5
            )
        
        # Loss functions
        self.use_focal_loss = self.training_config.get('focal_loss_gamma', 0) > 0
        if self.use_focal_loss:
            self.classification_loss = FocalLoss(
                gamma=self.training_config.get('focal_loss_gamma', 2.0)
            )
        else:
            # Class weights for imbalance
            if self.training_config.get('use_class_weights', True):
                self.classification_loss = nn.CrossEntropyLoss()  # weights set during training
            else:
                self.classification_loss = nn.CrossEntropyLoss()
        
        self.regression_loss = QuantileLoss()
        
        # Loss weights
        self.cls_weight = self.training_config.get('classification_weight', 1.0)
        self.reg_weight = self.training_config.get('regression_weight', 0.5)
        
        # Mixed precision
        self.use_amp = self.training_config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # Gradient accumulation
        self.accumulation_steps = self.training_config.get('accumulation_steps', 1)
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.training_config.get('early_stopping_patience', 10),
            min_delta=self.training_config.get('min_delta', 0.001),
            mode='max'  # Maximize AUC
        )
        
        # Metrics calculator
        self.metrics = DisruptionMetrics()
        
        # Training state
        self.best_val_auc = 0
        self.best_model_state = None
        self.training_history: List[Dict] = []
        
        # MLflow status
        self.mlflow_enabled = MLFLOW_AVAILABLE and self.config.get('mlflow', {}).get('enabled', True)
        
    def train_epoch(
        self,
        train_loader: DataLoader,
        graph_data: HeteroData
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            graph_data: Supply chain graph
            
        Returns:
            Dict with training metrics
        """
        self.model.train()
        
        total_loss = 0
        total_cls_loss = 0
        total_reg_loss = 0
        
        all_preds = []
        all_targets = []
        all_delay_preds = []
        all_delay_targets = []
        
        n_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            temporal_data = batch['temporal_seq'].to(self.device)
            targets = batch['target'].to(self.device).long()
            delay_targets = batch.get('delay_target')
            if delay_targets is not None:
                delay_targets = delay_targets.to(self.device)
            
            # Optional static features
            static_features = batch.get('order_features')
            if static_features is not None:
                static_features = static_features.to(self.device)
            
            # Node indices for graph lookup
            node_indices = {
                'customer_idx': batch.get('customer_idx', torch.zeros(1)).to(self.device),
                'product_idx': batch.get('product_idx', torch.zeros(1)).to(self.device),
                'region_idx': batch.get('region_idx', torch.zeros(1)).to(self.device)
            }
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(
                        graph_data.to(self.device),
                        temporal_data,
                        static_features,
                        node_indices
                    )
                    
                    # Classification loss
                    cls_loss = self.classification_loss(
                        outputs['disruption_logits'],
                        targets
                    )
                    
                    # Regression loss (if delay targets available)
                    if delay_targets is not None:
                        reg_loss = self.regression_loss(
                            outputs['delay_quantiles'],
                            delay_targets
                        )
                    else:
                        reg_loss = torch.tensor(0.0, device=self.device)
                    
                    # Combined loss
                    loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss
                    loss = loss / self.accumulation_steps
            else:
                outputs = self.model(
                    graph_data.to(self.device),
                    temporal_data,
                    static_features,
                    node_indices
                )
                
                cls_loss = self.classification_loss(outputs['disruption_logits'], targets)
                
                if delay_targets is not None:
                    reg_loss = self.regression_loss(outputs['delay_quantiles'], delay_targets)
                else:
                    reg_loss = torch.tensor(0.0, device=self.device)
                
                loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss
                loss = loss / self.accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient step (with accumulation)
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if self.use_amp:
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.training_config.get('gradient_clip', 1.0)
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.training_config.get('gradient_clip', 1.0)
                    )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
            
            # Track losses
            total_loss += loss.item() * self.accumulation_steps
            total_cls_loss += cls_loss.item()
            total_reg_loss += reg_loss.item()
            
            # Collect predictions
            all_preds.append(outputs['disruption_prob'].detach().cpu())
            all_targets.append(targets.cpu())
            
            if delay_targets is not None:
                all_delay_preds.append(outputs['delay_quantiles'].detach().cpu())
                all_delay_targets.append(delay_targets.cpu())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item() * self.accumulation_steps:.4f}",
                'cls': f"{cls_loss.item():.4f}"
            })
        
        # Compute epoch metrics
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        epoch_metrics = self.metrics.compute(all_preds, all_targets)
        epoch_metrics['loss'] = total_loss / n_batches
        epoch_metrics['cls_loss'] = total_cls_loss / n_batches
        epoch_metrics['reg_loss'] = total_reg_loss / n_batches
        
        # Add regression metrics if available
        if all_delay_preds:
            delay_preds = torch.cat(all_delay_preds).numpy()
            delay_targets = torch.cat(all_delay_targets).numpy()
            
            # Use median quantile
            if delay_preds.ndim == 2:
                point_preds = delay_preds[:, delay_preds.shape[1] // 2]
            else:
                point_preds = delay_preds
            
            reg_metrics = self.metrics.compute_regression(point_preds, delay_targets)
            epoch_metrics.update({f'delay_{k}': v for k, v in reg_metrics.items()})
        
        return epoch_metrics
    
    def validate(
        self,
        val_loader: DataLoader,
        graph_data: HeteroData
    ) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            graph_data: Supply chain graph
            
        Returns:
            Dict with validation metrics
        """
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_targets = []
        all_delay_preds = []
        all_delay_targets = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating", leave=False):
                temporal_data = batch['temporal_seq'].to(self.device)
                targets = batch['target'].to(self.device).long()
                delay_targets = batch.get('delay_target')
                
                static_features = batch.get('order_features')
                if static_features is not None:
                    static_features = static_features.to(self.device)
                
                outputs = self.model(
                    graph_data.to(self.device),
                    temporal_data,
                    static_features
                )
                
                # Loss
                cls_loss = self.classification_loss(outputs['disruption_logits'], targets)
                total_loss += cls_loss.item()
                
                # Collect predictions
                all_preds.append(outputs['disruption_prob'].cpu())
                all_targets.append(targets.cpu())
                
                if delay_targets is not None:
                    all_delay_preds.append(outputs['delay_quantiles'].cpu())
                    all_delay_targets.append(delay_targets)
        
        # Compute metrics
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        val_metrics = self.metrics.compute(all_preds, all_targets)
        val_metrics = {f'val_{k}': v for k, v in val_metrics.items()}
        val_metrics['val_loss'] = total_loss / len(val_loader)
        
        # Regression metrics
        if all_delay_preds:
            delay_preds = torch.cat(all_delay_preds).numpy()
            delay_targets = torch.cat(all_delay_targets).numpy()
            
            if delay_preds.ndim == 2:
                point_preds = delay_preds[:, delay_preds.shape[1] // 2]
            else:
                point_preds = delay_preds
            
            reg_metrics = self.metrics.compute_regression(point_preds, delay_targets)
            val_metrics.update({f'val_delay_{k}': v for k, v in reg_metrics.items()})
        
        return val_metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        graph_data: HeteroData,
        experiment_name: str = None,
        save_dir: str = "models"
    ) -> Dict[str, float]:
        """
        Full training loop with MLflow tracking.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            graph_data: Supply chain graph
            experiment_name: MLflow experiment name
            save_dir: Directory to save model checkpoints
            
        Returns:
            Best validation metrics
        """
        n_epochs = self.training_config.get('epochs', 100)
        experiment_name = experiment_name or self.config.get('mlflow', {}).get(
            'experiment_name', 'supply-chain-disruption'
        )
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Setup MLflow
        if self.mlflow_enabled:
            mlflow.set_experiment(experiment_name)
            run = mlflow.start_run()
            run_id = run.info.run_id
            
            # Log configuration
            mlflow.log_params({
                'gnn_layers': self.config.get('gnn', {}).get('num_layers', 3),
                'gnn_hidden': self.config.get('gnn', {}).get('hidden_channels', 128),
                'tft_hidden': self.config.get('tft', {}).get('hidden_size', 64),
                'tft_heads': self.config.get('tft', {}).get('attention_heads', 4),
                'learning_rate': self.training_config.get('learning_rate', 0.001),
                'batch_size': self.training_config.get('batch_size', 64),
                'epochs': n_epochs,
                'fusion_method': self.config.get('fusion', {}).get('method', 'attention'),
                'use_amp': self.use_amp,
                'device': str(self.device)
            })
            
            logger.info(f"MLflow run started: {run_id}")
        else:
            logger.warning("MLflow not available, skipping experiment tracking")
        
        best_metrics = {}
        
        try:
            for epoch in range(n_epochs):
                epoch_start = time.time()
                
                logger.info(f"\n{'='*60}")
                logger.info(f"Epoch {epoch + 1}/{n_epochs}")
                logger.info('='*60)
                
                # Training
                train_metrics = self.train_epoch(train_loader, graph_data)
                
                # Validation
                val_metrics = self.validate(val_loader, graph_data)
                
                # Update learning rate
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['val_loss'])
                else:
                    self.scheduler.step()
                
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # Combine metrics
                all_metrics = {**train_metrics, **val_metrics, 'lr': current_lr}
                self.training_history.append(all_metrics)
                
                # Log to MLflow
                if self.mlflow_enabled:
                    mlflow.log_metrics(all_metrics, step=epoch)
                
                # Check for best model
                if val_metrics['val_auc'] > self.best_val_auc:
                    self.best_val_auc = val_metrics['val_auc']
                    self.best_model_state = self.model.state_dict().copy()
                    best_metrics = val_metrics.copy()
                    
                    # Save checkpoint
                    checkpoint_path = save_path / 'best_model.pt'
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'metrics': val_metrics,
                        'config': self.config,
                        # Store model dimensions for API loading
                        'node_feature_dims': getattr(self.model, 'node_feature_dims', None),
                        'temporal_input_size': getattr(self.model, 'temporal_input_size', 9),
                        'static_dim': getattr(self.model, 'static_dim', 10)
                    }, checkpoint_path)
                    
                    logger.info(f"  ★ New best AUC: {self.best_val_auc:.4f}")
                    
                    if self.mlflow_enabled:
                        mlflow.log_artifact(str(checkpoint_path))
                
                # Early stopping check
                if self.early_stopping(val_metrics['val_auc']):
                    logger.info(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break
                
                # Print epoch summary
                epoch_time = time.time() - epoch_start
                logger.info(f"  Train: Loss={train_metrics['loss']:.4f}, AUC={train_metrics['auc']:.4f}, "
                           f"F1={train_metrics['f1']:.4f}")
                logger.info(f"  Val:   Loss={val_metrics['val_loss']:.4f}, AUC={val_metrics['val_auc']:.4f}, "
                           f"F1={val_metrics['val_f1']:.4f}")
                logger.info(f"  LR={current_lr:.6f}, Time={epoch_time:.1f}s")
        
        finally:
            if self.mlflow_enabled:
                # Log final best metrics
                if best_metrics:
                    mlflow.log_metrics({f'best_{k}': v for k, v in best_metrics.items()})
                
                # Log model
                if self.best_model_state is not None:
                    self.model.load_state_dict(self.best_model_state)
                    mlflow.pytorch.log_model(self.model, "model")
                
                mlflow.end_run()
        
        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return best_metrics
    
    def test(
        self,
        test_loader: DataLoader,
        graph_data: HeteroData
    ) -> Dict[str, float]:
        """
        Test the model on held-out data.
        
        Returns comprehensive test metrics.
        """
        logger.info("\n" + "="*60)
        logger.info("Testing on held-out data")
        logger.info("="*60)
        
        # Use validate method
        test_metrics = self.validate(test_loader, graph_data)
        
        # Rename metrics from val_ to test_
        test_metrics = {k.replace('val_', 'test_'): v for k, v in test_metrics.items()}
        
        # Detailed confusion matrix analysis
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                temporal_data = batch['temporal_seq'].to(self.device)
                targets = batch['target'].to(self.device)
                
                outputs = self.model(graph_data.to(self.device), temporal_data)
                
                all_preds.append(outputs['disruption_prob'].cpu())
                all_targets.append(targets.cpu())
        
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        cm_analysis = self.metrics.confusion_matrix_analysis(all_preds, all_targets)
        
        logger.info("\nTest Results:")
        for k, v in test_metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")
        
        logger.info("\nConfusion Matrix Analysis:")
        logger.info(f"  True Positives:  {cm_analysis['true_positives']}")
        logger.info(f"  True Negatives:  {cm_analysis['true_negatives']}")
        logger.info(f"  False Positives: {cm_analysis['false_positives']}")
        logger.info(f"  False Negatives: {cm_analysis['false_negatives']}")
        
        test_metrics.update(cm_analysis)
        
        return test_metrics


def hyperparameter_search(
    config: dict,
    train_fn: Callable,
    num_samples: int = 20
) -> Dict[str, Any]:
    """
    Hyperparameter optimization using Ray Tune.
    
    Args:
        config: Base configuration
        train_fn: Training function
        num_samples: Number of trials
        
    Returns:
        Best configuration found
    """
    if not RAY_AVAILABLE:
        logger.warning("Ray Tune not available, skipping hyperparameter search")
        return config
    
    ray_config = config.get('ray_tune', {})
    search_space = ray_config.get('search_space', {})
    
    # Build tune config
    tune_config = {}
    
    for param, spec in search_space.items():
        if spec['type'] == 'choice':
            tune_config[param] = tune.choice(spec['values'])
        elif spec['type'] == 'uniform':
            tune_config[param] = tune.uniform(spec['min'], spec['max'])
        elif spec['type'] == 'loguniform':
            tune_config[param] = tune.loguniform(spec['min'], spec['max'])
    
    # ASHA scheduler for early stopping
    scheduler = ASHAScheduler(
        metric="val_auc",
        mode="max",
        max_t=config.get('training', {}).get('epochs', 100),
        grace_period=ray_config.get('grace_period', 10),
        reduction_factor=ray_config.get('reduction_factor', 2)
    )
    
    # Run search
    result = tune.run(
        train_fn,
        config=tune_config,
        num_samples=num_samples,
        scheduler=scheduler,
        resources_per_trial={"cpu": 2, "gpu": 0.5}
    )
    
    best_trial = result.get_best_trial("val_auc", "max", "last")
    logger.info(f"Best trial config: {best_trial.config}")
    logger.info(f"Best trial AUC: {best_trial.last_result['val_auc']:.4f}")
    
    return best_trial.config
