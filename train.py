"""
Main Training Script for Supply Chain Disruption Prediction.

Usage:
    python train.py --config config/config.yaml

This script:
1. Loads and preprocesses the DataCo Supply Chain dataset
2. Builds the heterogeneous supply chain graph
3. Creates GNN-TFT fusion model
4. Trains with MLflow tracking
5. Evaluates on test set
6. Saves best model and results
"""

import os
# Fix OpenMP duplicate library error on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import pandas as pd
import logging

from src.data.preprocessing import SupplyChainPreprocessor
from src.data.graph_builder import SupplyChainGraphBuilder
from src.data.dataset import FusionDataset, create_dataloaders
from src.models.fusion_model import create_fusion_model
from src.training.trainer import FusionTrainer
from src.utils.helpers import (
    load_config, setup_logging, set_seed, get_device,
    save_model, count_parameters, Visualizer, get_timestamp
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train GNN-TFT Fusion Model for Supply Chain Disruption Prediction"
    )
    parser.add_argument(
        '--config', type=str, default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to dataset CSV (defaults to config.yaml data.path)'
    )
    parser.add_argument(
        '--output', type=str, default='models',
        help='Output directory for models and results'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='Override number of epochs from config'
    )
    parser.add_argument(
        '--batch-size', type=int, default=None,
        help='Override batch size from config'
    )
    parser.add_argument(
        '--lr', type=float, default=None,
        help='Override learning rate from config'
    )
    parser.add_argument(
        '--no-mlflow', action='store_true',
        help='Disable MLflow tracking'
    )
    parser.add_argument(
        '--quick', action='store_true',
        help='Quick run with reduced data for testing'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup
    timestamp = get_timestamp()
    output_dir = Path(args.output) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(
        log_level="INFO",
        log_file=str(output_dir / "training.log")
    )
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Supply Chain Disruption Prediction - Training")
    logger.info("=" * 60)
    
    # Set seed
    set_seed(args.seed)
    logger.info(f"Random seed: {args.seed}")
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Configuration loaded from {args.config}")
    
    # Override config with command line args
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    # Handle MLflow disable flag
    if args.no_mlflow:
        if 'mlflow' not in config:
            config['mlflow'] = {}
        config['mlflow']['enabled'] = False
        logger.info("MLflow tracking disabled via CLI")
    
    # Get device
    device = get_device()
    
    # =========================================================================
    # Data Loading and Preprocessing
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 1: Loading and Preprocessing Data")
    logger.info("=" * 60)
    
    preprocessor = SupplyChainPreprocessor(config)
    
    # Load data - use config path if not specified via CLI
    data_path = args.data if args.data else config.get('data', {}).get('path', 'DataCoSupplyChainDataset.csv')
    df = preprocessor.load_data(data_path)
    
    if args.quick:
        logger.info("Quick mode: using 10% of data")
        df = df.sample(frac=0.1, random_state=args.seed).reset_index(drop=True)
    
    logger.info(f"Dataset size: {len(df)} records")
    
    # Split data first (before preprocessing to avoid leakage)
    train_df, val_df, test_df = preprocessor.temporal_split(df)
    
    # Preprocess each split
    logger.info("Preprocessing training data...")
    train_df = preprocessor.fit_transform(train_df)
    
    logger.info("Preprocessing validation data...")
    val_df = preprocessor.transform(val_df)
    
    logger.info("Preprocessing test data...")
    test_df = preprocessor.transform(test_df)
    
    logger.info(f"Features engineered: {len(train_df.columns)} columns")
    
    # =========================================================================
    # Graph Construction
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: Building Supply Chain Graph")
    logger.info("=" * 60)
    
    graph_builder = SupplyChainGraphBuilder(config)
    
    # Build graph from training data
    graph_data = graph_builder.build_heterogeneous_graph(train_df)
    
    # Get node feature dimensions
    node_feature_dims = graph_builder.get_node_feature_dims()
    logger.info(f"Node feature dimensions: {node_feature_dims}")
    
    # =========================================================================
    # Create Datasets and DataLoaders
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: Creating Datasets")
    logger.info("=" * 60)
    
    encoder_length = config.get('tft', {}).get('max_encoder_length', 30)
    prediction_length = config.get('tft', {}).get('max_prediction_length', 7)
    
    train_dataset = FusionDataset(
        train_df, graph_data, graph_builder,
        encoder_length=encoder_length,
        prediction_length=prediction_length
    )
    
    val_dataset = FusionDataset(
        val_df, graph_data, graph_builder,
        encoder_length=encoder_length,
        prediction_length=prediction_length
    )
    
    test_dataset = FusionDataset(
        test_df, graph_data, graph_builder,
        encoder_length=encoder_length,
        prediction_length=prediction_length
    )
    
    batch_size = config.get('training', {}).get('batch_size', 64)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=batch_size,
        num_workers=0  # Windows compatibility
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Get temporal input size from first batch
    sample_batch = next(iter(train_loader))
    temporal_input_size = sample_batch['temporal_seq'].shape[-1]
    logger.info(f"Temporal input size: {temporal_input_size}")
    
    # =========================================================================
    # Create Model
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: Creating GNN-TFT Fusion Model")
    logger.info("=" * 60)
    
    model = create_fusion_model(
        config=config,
        node_feature_dims=node_feature_dims,
        temporal_input_size=temporal_input_size
    )
    
    total_params, trainable_params = count_parameters(model)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # =========================================================================
    # Training
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 5: Training Model")
    logger.info("=" * 60)
    
    trainer = FusionTrainer(model, config, device)
    
    experiment_name = config.get('mlflow', {}).get(
        'experiment_name', 'supply-chain-disruption'
    )
    
    best_metrics = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        graph_data=graph_data,
        experiment_name=experiment_name,
        save_dir=str(output_dir)
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("Best Validation Metrics:")
    logger.info("=" * 60)
    for k, v in best_metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")
    
    # =========================================================================
    # Testing
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 6: Testing on Held-Out Data")
    logger.info("=" * 60)
    
    test_metrics = trainer.test(test_loader, graph_data)
    
    # =========================================================================
    # Save Results
    # =========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("Step 7: Saving Results")
    logger.info("=" * 60)
    
    # Save final model
    save_model(
        model=model,
        save_path=str(output_dir / 'final_model.pt'),
        epoch=config['training']['epochs'],
        metrics=test_metrics,
        config=config
    )
    
    # Save graph artifacts for API
    logger.info("Saving graph artifacts...")
    import pickle
    with open(output_dir / 'graph_builder.pkl', 'wb') as f:
        pickle.dump(graph_builder, f)
    torch.save(graph_data, output_dir / 'graph_data.pt')
    logger.info("Graph artifacts saved.")
    
    # Save metrics
    import json
    with open(output_dir / 'metrics.json', 'w') as f:
        # Convert numpy types to Python types
        metrics_to_save = {
            'best_validation': {k: float(v) if isinstance(v, (float, int)) else str(v) 
                               for k, v in best_metrics.items()},
            'test': {k: float(v) if isinstance(v, (float, int)) else str(v) 
                    for k, v in test_metrics.items() if not isinstance(v, (list, dict, type(None)))}
        }
        json.dump(metrics_to_save, f, indent=2)
    
    # Plot training history
    if trainer.training_history:
        try:
            Visualizer.plot_training_history(
                trainer.training_history,
                save_path=str(output_dir / 'training_history.png')
            )
        except Exception as e:
            logger.warning(f"Could not save training plot: {e}")
    
    # Plot confusion matrix
    if 'confusion_matrix' in test_metrics:
        try:
            Visualizer.plot_confusion_matrix(
                test_metrics['confusion_matrix'],
                save_path=str(output_dir / 'confusion_matrix.png')
            )
        except Exception as e:
            logger.warning(f"Could not save confusion matrix: {e}")
    
    logger.info(f"\nResults saved to: {output_dir}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    logger.info(f"Best Val AUC: {best_metrics.get('val_auc', 'N/A'):.4f}")
    logger.info(f"Test AUC: {test_metrics.get('test_auc', 'N/A'):.4f}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
