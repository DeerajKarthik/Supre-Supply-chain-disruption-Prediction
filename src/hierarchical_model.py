"""
Hierarchical Model Module for Supply Chain Disruption Predictor
Implements 3-level XGBoost models with multi-output prediction.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import pickle
import logging
from pathlib import Path
from typing import Dict, Tuple, List
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HierarchicalSupplyChainModel:
    """
    Three-level hierarchical model for supply chain disruption prediction.
    
    Levels:
    - Global: Economic and trade features
    - Regional: Weather and route features  
    - Local: Delivery and customer features
    
    Outputs:
    - Disruption severity (1-5): Multi-class classification
    - Disruption duration (days): Regression
    - Impact probability (0-1): Binary classification
    """
    
    def __init__(self, random_seed: int = 42):
        """Initialize hierarchical model."""
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Feature groups
        self.global_features = []
        self.regional_features = []
        self.local_features = []
        
        # Models for each target
        self.severity_model = None
        self.duration_model = None
        self.probability_model = None
        
        # Scalers
        self.scaler = StandardScaler()
        
        # Model parameters
        self.xgb_params = {
            'random_state': random_seed,
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'n_jobs': -1
        }
        
    def identify_feature_levels(self, feature_names: List[str]):
        """
        Identify which features belong to which hierarchical level.
        
        Args:
            feature_names: List of all feature column names
        """
        # Global level keywords
        global_keywords = ['economic', 'gdp', 'inflation', 'oil', 'trade', 
                          'manufacturing', 'commodity', 'dependency', 'stability']
        
        # Regional level keywords
        regional_keywords = ['weather', 'seasonal', 'route', 'regional', 
                            'port', 'congestion', 'demand_volatility']
        
        # Local level keywords
        local_keywords = ['delivery', 'customer', 'shipping', 'product', 
                         'last_mile', 'order', 'region_diversity']
        
        for feature in feature_names:
            feature_lower = feature.lower()
            
            if any(keyword in feature_lower for keyword in global_keywords):
                self.global_features.append(feature)
            elif any(keyword in feature_lower for keyword in regional_keywords):
                self.regional_features.append(feature)
            elif any(keyword in feature_lower for keyword in local_keywords):
                self.local_features.append(feature)
            else:
                # Default to local level
                self.local_features.append(feature)
        
        logger.info(f"Feature distribution - Global: {len(self.global_features)}, "
                   f"Regional: {len(self.regional_features)}, Local: {len(self.local_features)}")
    
    def train(self, 
              X: pd.DataFrame, 
              y: pd.DataFrame,
              validation_split: float = 0.2) -> Dict:
        """
        Train hierarchical models for all targets.
        
        Args:
            X: Feature dataframe
            y: Target dataframe with columns: disruption_severity, disruption_duration, impact_probability
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary of training metrics
        """
        logger.info("Starting model training...")
        
        # Identify feature levels
        self.identify_feature_levels(X.columns.tolist())
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Split data (temporal split to avoid leakage)
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X_scaled.iloc[:split_idx], X_scaled.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        metrics = {}
        
        # Train severity model (multi-class classification)
        logger.info("Training disruption severity model...")
        self.severity_model = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=5,
            **self.xgb_params
        )
        
        self.severity_model.fit(
            X_train, 
            y_train['disruption_severity'] - 1,  # XGBoost expects 0-indexed classes
            eval_set=[(X_val, y_val['disruption_severity'] - 1)],
            verbose=False
        )
        
        severity_pred_train = self.severity_model.predict(X_train) + 1
        severity_pred_val = self.severity_model.predict(X_val) + 1
        
        metrics['severity_train_accuracy'] = (severity_pred_train == y_train['disruption_severity']).mean()
        metrics['severity_val_accuracy'] = (severity_pred_val == y_val['disruption_severity']).mean()
        
        # Train duration model (regression)
        logger.info("Training disruption duration model...")
        self.duration_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            **self.xgb_params
        )
        
        self.duration_model.fit(
            X_train,
            y_train['disruption_duration'],
            eval_set=[(X_val, y_val['disruption_duration'])],
            verbose=False
        )
        
        duration_pred_train = self.duration_model.predict(X_train)
        duration_pred_val = self.duration_model.predict(X_val)
        
        metrics['duration_train_mse'] = np.mean((duration_pred_train - y_train['disruption_duration']) ** 2)
        metrics['duration_val_mse'] = np.mean((duration_pred_val - y_val['disruption_duration']) ** 2)
        metrics['duration_train_mae'] = np.mean(np.abs(duration_pred_train - y_train['disruption_duration']))
        metrics['duration_val_mae'] = np.mean(np.abs(duration_pred_val - y_val['disruption_duration']))
        
        # Train probability model (binary classification)
        logger.info("Training impact probability model...")
        
        # Convert continuous probability to binary (threshold at 0.5)
        y_train_binary = (y_train['impact_probability'] > 0.5).astype(int)
        y_val_binary = (y_val['impact_probability'] > 0.5).astype(int)
        
        self.probability_model = xgb.XGBClassifier(
            objective='binary:logistic',
            **self.xgb_params
        )
        
        self.probability_model.fit(
            X_train,
            y_train_binary,
            eval_set=[(X_val, y_val_binary)],
            verbose=False
        )
        
        prob_pred_train = self.probability_model.predict_proba(X_train)[:, 1]
        prob_pred_val = self.probability_model.predict_proba(X_val)[:, 1]
        
        metrics['probability_train_accuracy'] = (
            (prob_pred_train > 0.5).astype(int) == y_train_binary
        ).mean()
        metrics['probability_val_accuracy'] = (
            (prob_pred_val > 0.5).astype(int) == y_val_binary
        ).mean()
        
        logger.info("Model training completed!")
        logger.info(f"Severity validation accuracy: {metrics['severity_val_accuracy']:.4f}")
        logger.info(f"Duration validation MAE: {metrics['duration_val_mae']:.4f} days")
        logger.info(f"Probability validation accuracy: {metrics['probability_val_accuracy']:.4f}")
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions for all targets.
        
        Args:
            X: Feature dataframe
            
        Returns:
            Dataframe with predictions for all targets
        """
        if self.severity_model is None:
            raise ValueError("Models not trained. Call train() first.")
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        predictions = pd.DataFrame(index=X.index)
        
        # Predict severity (add 1 to convert from 0-indexed)
        predictions['predicted_severity'] = self.severity_model.predict(X_scaled) + 1
        
        # Predict duration
        predictions['predicted_duration'] = self.duration_model.predict(X_scaled)
        
        # Predict probability
        predictions['predicted_probability'] = self.probability_model.predict_proba(X_scaled)[:, 1]
        
        return predictions
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, pd.DataFrame]:
        """
        Get feature importance for each model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Dictionary of model_name -> importance dataframe
        """
        importance_dict = {}
        
        if self.severity_model:
            severity_imp = pd.DataFrame({
                'feature': self.severity_model.feature_names_in_,
                'importance': self.severity_model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            importance_dict['severity'] = severity_imp
        
        if self.duration_model:
            duration_imp = pd.DataFrame({
                'feature': self.duration_model.feature_names_in_,
                'importance': self.duration_model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            importance_dict['duration'] = duration_imp
        
        if self.probability_model:
            probability_imp = pd.DataFrame({
                'feature': self.probability_model.feature_names_in_,
                'importance': self.probability_model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
            importance_dict['probability'] = probability_imp
        
        return importance_dict
    
    def save_models(self, output_dir: str = './models'):
        """Save trained models to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save models
        if self.severity_model:
            with open(output_path / 'severity_model.pkl', 'wb') as f:
                pickle.dump(self.severity_model, f)
        
        if self.duration_model:
            with open(output_path / 'duration_model.pkl', 'wb') as f:
                pickle.dump(self.duration_model, f)
        
        if self.probability_model:
            with open(output_path / 'probability_model.pkl', 'wb') as f:
                pickle.dump(self.probability_model, f)
        
        # Save scaler
        with open(output_path / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save feature groups
        feature_groups = {
            'global_features': self.global_features,
            'regional_features': self.regional_features,
            'local_features': self.local_features
        }
        with open(output_path / 'feature_groups.json', 'w') as f:
            json.dump(feature_groups, f, indent=2)
        
        logger.info(f"Models saved to {output_path}")
    
    def load_models(self, input_dir: str = './models'):
        """Load trained models from disk."""
        input_path = Path(input_dir)
        
        # Load models
        with open(input_path / 'severity_model.pkl', 'rb') as f:
            self.severity_model = pickle.load(f)
        
        with open(input_path / 'duration_model.pkl', 'rb') as f:
            self.duration_model = pickle.load(f)
        
        with open(input_path / 'probability_model.pkl', 'rb') as f:
            self.probability_model = pickle.load(f)
        
        # Load scaler
        with open(input_path / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Load feature groups
        with open(input_path / 'feature_groups.json', 'r') as f:
            feature_groups = json.load(f)
            self.global_features = feature_groups['global_features']
            self.regional_features = feature_groups['regional_features']
            self.local_features = feature_groups['local_features']
        
        logger.info(f"Models loaded from {input_path}")
    
    def predict_batch(self, X: pd.DataFrame, batch_size: int = 1000) -> pd.DataFrame:
        """
        Make predictions in batches for memory efficiency.
        
        Args:
            X: Feature dataframe
            batch_size: Number of samples per batch
            
        Returns:
            Dataframe with predictions
        """
        all_predictions = []
        
        for i in range(0, len(X), batch_size):
            batch = X.iloc[i:i+batch_size]
            batch_predictions = self.predict(batch)
            all_predictions.append(batch_predictions)
        
        return pd.concat(all_predictions, axis=0)


if __name__ == "__main__":
    # Example usage
    from data_loader import SupplyChainDataLoader
    from feature_engineer import SupplyChainFeatureEngineer
    
    # Load data
    loader = SupplyChainDataLoader(data_dir='./data')
    datasets = loader.load_all_datasets()
    
    # Create features
    engineer = SupplyChainFeatureEngineer(random_seed=42)
    features, targets = engineer.create_all_features(datasets)
    
    # Train model
    model = HierarchicalSupplyChainModel(random_seed=42)
    metrics = model.train(features, targets)
    
    print("\n" + "="*80)
    print("MODEL TRAINING METRICS")
    print("="*80)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("="*80)
    
    # Save models
    model.save_models('./models')
    
    # Make predictions
    predictions = model.predict(features.head(10))
    print("\nSample Predictions:")
    print(predictions)
