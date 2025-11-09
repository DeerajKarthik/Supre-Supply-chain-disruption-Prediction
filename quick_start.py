#!/usr/bin/env python3
"""
Quick Start Script for Supply Chain Disruption Predictor
Runs the complete pipeline from data loading to model training.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import SupplyChainDataLoader
from feature_engineer import SupplyChainFeatureEngineer
from hierarchical_model import HierarchicalSupplyChainModel
from evaluation_metrics import SupplyChainEvaluator

def main():
    print("\n" + "="*80)
    print("SUPPLY CHAIN DISRUPTION PREDICTOR - QUICK START")
    print("="*80)
    
    start_time = time.time()
    
    # Step 1: Download and load data
    print("\n[1/5] Loading datasets...")
    loader = SupplyChainDataLoader(data_dir='./data', use_cache=True)
    
    try:
        loader.download_all_datasets()
    except Exception as e:
        print(f"⚠️  Download error: {e}")
        print("Attempting to load cached data...")
    
    datasets = loader.load_all_datasets()
    print(f"✅ Loaded {len(datasets)} datasets")
    
    # Step 2: Engineer features
    print("\n[2/5] Engineering features...")
    engineer = SupplyChainFeatureEngineer(random_seed=42)
    features, targets = engineer.create_all_features(datasets)
    print(f"✅ Created {len(features.columns)} features from {len(features)} samples")
    
    # Save features
    features.to_csv('./data/engineered_features.csv', index=False)
    targets.to_csv('./data/target_variables.csv', index=False)
    print("✅ Features saved")
    
    # Step 3: Train models
    print("\n[3/5] Training hierarchical models...")
    model = HierarchicalSupplyChainModel(random_seed=42)
    metrics = model.train(features, targets, validation_split=0.2)
    print("✅ Models trained")
    
    # Step 4: Make predictions
    print("\n[4/5] Generating predictions...")
    predictions = model.predict(features)
    predictions.to_csv('./results/predictions.csv', index=False)
    print("✅ Predictions saved")
    
    # Step 5: Evaluate
    print("\n[5/5] Evaluating results...")
    evaluator = SupplyChainEvaluator()
    evaluator.print_evaluation_summary(targets, predictions)
    
    # Save models
    model.save_models('./models')
    print("\n✅ Models saved to models/ directory")
    
    # Calculate total time
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("QUICK START COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"\n📊 Key Results:")
    print(f"  • Severity Accuracy: {metrics['severity_val_accuracy']:.1%}")
    print(f"  • Duration MAE: {metrics['duration_val_mae']:.2f} days")
    print(f"  • Probability Accuracy: {metrics['probability_val_accuracy']:.1%}")
    
    business_metrics = evaluator.calculate_business_impact(targets, predictions)
    print(f"\n💰 Business Impact:")
    print(f"  • Cost Savings: ${business_metrics['Cost_Savings']:,.2f}")
    print(f"  • ROI: {business_metrics['ROI_Percentage']:.1f}%")
    
    print("\n📂 Next Steps:")
    print("  1. Explore notebooks/ for detailed analysis")
    print("  2. Check results/ for visualizations")
    print("  3. Review models/ for trained models")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
