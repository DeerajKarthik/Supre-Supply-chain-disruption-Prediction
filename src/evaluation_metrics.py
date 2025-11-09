"""
Evaluation Metrics Module for Supply Chain Disruption Predictor
Comprehensive metrics for regression, classification, and business impact.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainEvaluator:
    """
    Comprehensive evaluation framework for supply chain disruption models.
    Includes technical metrics and business impact assessment.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        # Business constants
        self.avg_shipment_value = 5000  # Average shipment value in USD
        self.delay_cost_per_day = 200   # Cost per day of delay
        self.prevention_cost = 150      # Cost to prevent disruption
        
    def evaluate_regression(self, 
                           y_true: np.ndarray, 
                           y_pred: np.ndarray,
                           name: str = "Regression") -> Dict[str, float]:
        """
        Evaluate regression predictions (duration).
        
        Args:
            y_true: True values
            y_pred: Predicted values
            name: Name of the metric set
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            f'{name}_MSE': mean_squared_error(y_true, y_pred),
            f'{name}_RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            f'{name}_MAE': mean_absolute_error(y_true, y_pred),
            f'{name}_R2': r2_score(y_true, y_pred),
            f'{name}_MAPE': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        }
        
        return metrics
    
    def evaluate_classification(self,
                                y_true: np.ndarray,
                                y_pred: np.ndarray,
                                name: str = "Classification",
                                average: str = 'weighted') -> Dict[str, float]:
        """
        Evaluate classification predictions (severity, probability).
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            name: Name of the metric set
            average: Averaging method for multi-class
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            f'{name}_Accuracy': accuracy_score(y_true, y_pred),
            f'{name}_Precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            f'{name}_Recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            f'{name}_F1': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
        
        return metrics
    
    def evaluate_all_targets(self,
                            y_true: pd.DataFrame,
                            predictions: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate all target variables.
        
        Args:
            y_true: True target values
            predictions: Predicted values
            
        Returns:
            Comprehensive metrics dictionary
        """
        all_metrics = {}
        
        # Severity (multi-class classification)
        if 'disruption_severity' in y_true.columns and 'predicted_severity' in predictions.columns:
            severity_metrics = self.evaluate_classification(
                y_true['disruption_severity'].values,
                predictions['predicted_severity'].values,
                name='Severity',
                average='weighted'
            )
            all_metrics.update(severity_metrics)
        
        # Duration (regression)
        if 'disruption_duration' in y_true.columns and 'predicted_duration' in predictions.columns:
            duration_metrics = self.evaluate_regression(
                y_true['disruption_duration'].values,
                predictions['predicted_duration'].values,
                name='Duration'
            )
            all_metrics.update(duration_metrics)
        
        # Probability (binary classification)
        if 'impact_probability' in y_true.columns and 'predicted_probability' in predictions.columns:
            # Convert to binary
            y_true_binary = (y_true['impact_probability'] > 0.5).astype(int).values
            y_pred_binary = (predictions['predicted_probability'] > 0.5).astype(int)
            
            prob_metrics = self.evaluate_classification(
                y_true_binary,
                y_pred_binary,
                name='Probability',
                average='binary'
            )
            all_metrics.update(prob_metrics)
        
        return all_metrics
    
    def calculate_business_impact(self,
                                  y_true: pd.DataFrame,
                                  predictions: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate business impact metrics.
        
        Args:
            y_true: True target values
            predictions: Predicted values
            
        Returns:
            Business impact metrics
        """
        n_samples = len(y_true)
        
        # Calculate actual disruption costs
        actual_duration = y_true['disruption_duration'].values
        actual_severity = y_true['disruption_severity'].values
        
        # Cost multiplier based on severity
        severity_multiplier = actual_severity / 3.0  # Scale factor
        
        # Total actual disruption cost
        actual_cost = np.sum(actual_duration * self.delay_cost_per_day * severity_multiplier)
        
        # Calculate predicted disruption costs
        pred_duration = predictions['predicted_duration'].values
        pred_severity = predictions['predicted_severity'].values
        
        # If we predict high risk, we apply prevention
        high_risk_mask = predictions['predicted_probability'] > 0.5
        
        # Cost of prevention for high-risk shipments
        prevention_total = np.sum(high_risk_mask) * self.prevention_cost
        
        # Cost of disruptions we didn't prevent
        # (either we didn't predict them, or prevention failed)
        actual_high_risk = (y_true['impact_probability'] > 0.5).values
        
        # True positives: correctly predicted high risk
        true_positives = np.sum(high_risk_mask & actual_high_risk)
        
        # False negatives: missed high risk disruptions (full cost)
        false_negatives = np.sum(~high_risk_mask & actual_high_risk)
        missed_disruption_cost = np.sum(
            actual_duration[~high_risk_mask & actual_high_risk] * 
            self.delay_cost_per_day * 
            severity_multiplier[~high_risk_mask & actual_high_risk]
        )
        
        # False positives: unnecessary prevention
        false_positives = np.sum(high_risk_mask & ~actual_high_risk)
        
        # Assume 80% prevention effectiveness for true positives
        prevention_effectiveness = 0.8
        prevented_cost_reduction = np.sum(
            actual_duration[high_risk_mask & actual_high_risk] * 
            self.delay_cost_per_day * 
            severity_multiplier[high_risk_mask & actual_high_risk] * 
            prevention_effectiveness
        )
        
        # Total cost with model
        total_cost_with_model = prevention_total + missed_disruption_cost - prevented_cost_reduction
        
        # Cost savings
        cost_savings = actual_cost - total_cost_with_model
        roi = (cost_savings / (prevention_total + 1e-10)) * 100 if prevention_total > 0 else 0
        
        business_metrics = {
            'Actual_Disruption_Cost': actual_cost,
            'Prevention_Cost': prevention_total,
            'Missed_Disruption_Cost': missed_disruption_cost,
            'Prevented_Cost_Reduction': prevented_cost_reduction,
            'Total_Cost_With_Model': total_cost_with_model,
            'Cost_Savings': cost_savings,
            'ROI_Percentage': roi,
            'True_Positives': true_positives,
            'False_Positives': false_positives,
            'False_Negatives': false_negatives,
            'Prevention_Precision': true_positives / (true_positives + false_positives + 1e-10),
            'Prevention_Recall': true_positives / (true_positives + false_negatives + 1e-10)
        }
        
        return business_metrics
    
    def generate_confusion_matrices(self,
                                    y_true: pd.DataFrame,
                                    predictions: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate confusion matrices for classification tasks.
        
        Args:
            y_true: True target values
            predictions: Predicted values
            
        Returns:
            Dictionary of confusion matrices
        """
        matrices = {}
        
        # Severity confusion matrix
        if 'disruption_severity' in y_true.columns and 'predicted_severity' in predictions.columns:
            matrices['severity'] = confusion_matrix(
                y_true['disruption_severity'],
                predictions['predicted_severity']
            )
        
        # Probability confusion matrix (binary)
        if 'impact_probability' in y_true.columns and 'predicted_probability' in predictions.columns:
            y_true_binary = (y_true['impact_probability'] > 0.5).astype(int)
            y_pred_binary = (predictions['predicted_probability'] > 0.5).astype(int)
            matrices['probability'] = confusion_matrix(y_true_binary, y_pred_binary)
        
        return matrices
    
    def create_evaluation_report(self,
                                 y_true: pd.DataFrame,
                                 predictions: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive evaluation report.
        
        Args:
            y_true: True target values
            predictions: Predicted values
            
        Returns:
            Dataframe with all metrics
        """
        logger.info("Generating evaluation report...")
        
        # Technical metrics
        technical_metrics = self.evaluate_all_targets(y_true, predictions)
        
        # Business metrics
        business_metrics = self.calculate_business_impact(y_true, predictions)
        
        # Combine all metrics
        all_metrics = {**technical_metrics, **business_metrics}
        
        # Convert to dataframe
        report = pd.DataFrame({
            'Metric': list(all_metrics.keys()),
            'Value': list(all_metrics.values())
        })
        
        return report
    
    def calculate_error_by_severity(self,
                                     y_true: pd.DataFrame,
                                     predictions: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate prediction errors broken down by severity level.
        
        Args:
            y_true: True target values
            predictions: Predicted values
            
        Returns:
            Error statistics by severity
        """
        results = []
        
        for severity_level in range(1, 6):
            mask = y_true['disruption_severity'] == severity_level
            
            if mask.sum() > 0:
                # Duration error for this severity level
                duration_mae = mean_absolute_error(
                    y_true.loc[mask, 'disruption_duration'],
                    predictions.loc[mask, 'predicted_duration']
                )
                
                # Severity prediction accuracy
                severity_acc = accuracy_score(
                    y_true.loc[mask, 'disruption_severity'],
                    predictions.loc[mask, 'predicted_severity']
                )
                
                results.append({
                    'Severity_Level': severity_level,
                    'Sample_Count': mask.sum(),
                    'Duration_MAE': duration_mae,
                    'Severity_Accuracy': severity_acc
                })
        
        return pd.DataFrame(results)
    
    def print_evaluation_summary(self, 
                                 y_true: pd.DataFrame,
                                 predictions: pd.DataFrame):
        """
        Print formatted evaluation summary.
        
        Args:
            y_true: True target values
            predictions: Predicted values
        """
        print("\n" + "="*80)
        print("SUPPLY CHAIN DISRUPTION PREDICTION - EVALUATION SUMMARY")
        print("="*80)
        
        # Technical metrics
        tech_metrics = self.evaluate_all_targets(y_true, predictions)
        
        print("\n" + "-"*80)
        print("TECHNICAL METRICS")
        print("-"*80)
        
        # Severity metrics
        print("\nDisruption Severity (Classification):")
        for key, value in tech_metrics.items():
            if 'Severity' in key:
                print(f"  {key}: {value:.4f}")
        
        # Duration metrics
        print("\nDisruption Duration (Regression):")
        for key, value in tech_metrics.items():
            if 'Duration' in key:
                print(f"  {key}: {value:.4f}")
        
        # Probability metrics
        print("\nImpact Probability (Classification):")
        for key, value in tech_metrics.items():
            if 'Probability' in key:
                print(f"  {key}: {value:.4f}")
        
        # Business metrics
        business_metrics = self.calculate_business_impact(y_true, predictions)
        
        print("\n" + "-"*80)
        print("BUSINESS IMPACT METRICS")
        print("-"*80)
        
        print(f"\nActual Disruption Cost: ${business_metrics['Actual_Disruption_Cost']:,.2f}")
        print(f"Prevention Cost: ${business_metrics['Prevention_Cost']:,.2f}")
        print(f"Total Cost With Model: ${business_metrics['Total_Cost_With_Model']:,.2f}")
        print(f"Cost Savings: ${business_metrics['Cost_Savings']:,.2f}")
        print(f"ROI: {business_metrics['ROI_Percentage']:.2f}%")
        
        print(f"\nTrue Positives: {int(business_metrics['True_Positives'])}")
        print(f"False Positives: {int(business_metrics['False_Positives'])}")
        print(f"False Negatives: {int(business_metrics['False_Negatives'])}")
        print(f"Prevention Precision: {business_metrics['Prevention_Precision']:.4f}")
        print(f"Prevention Recall: {business_metrics['Prevention_Recall']:.4f}")
        
        # Error by severity
        print("\n" + "-"*80)
        print("ERROR ANALYSIS BY SEVERITY LEVEL")
        print("-"*80)
        error_by_severity = self.calculate_error_by_severity(y_true, predictions)
        print(error_by_severity.to_string(index=False))
        
        print("\n" + "="*80)


if __name__ == "__main__":
    # Example usage
    from data_loader import SupplyChainDataLoader
    from feature_engineer import SupplyChainFeatureEngineer
    from hierarchical_model import HierarchicalSupplyChainModel
    
    # Load data
    loader = SupplyChainDataLoader(data_dir='./data')
    datasets = loader.load_all_datasets()
    
    # Create features
    engineer = SupplyChainFeatureEngineer(random_seed=42)
    features, targets = engineer.create_all_features(datasets)
    
    # Train model
    model = HierarchicalSupplyChainModel(random_seed=42)
    model.train(features, targets)
    
    # Make predictions
    predictions = model.predict(features)
    
    # Evaluate
    evaluator = SupplyChainEvaluator()
    evaluator.print_evaluation_summary(targets, predictions)
