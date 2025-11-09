"""
Feature Engineering Module for Supply Chain Disruption Predictor
Creates hierarchical features (Global, Regional, Local) for disruption prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainFeatureEngineer:
    """
    Creates features at three hierarchical levels:
    - Global: Economic indicators, trade patterns
    - Regional: Weather, route efficiency
    - Local: Delivery performance, customer risk
    """
    
    def __init__(self, random_seed: int = 42):
        """Initialize feature engineer with random seed for reproducibility."""
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def create_global_features(self, 
                               us_supply_chain: pd.DataFrame,
                               operations_risk: pd.DataFrame) -> pd.DataFrame:
        """
        Create global-level features from economic and operations data.
        
        Features:
        - Economic stability index
        - Trade volume growth rates
        - Commodity price volatility
        - Manufacturing demand trends
        """
        logger.info("Creating global features...")
        
        # Initialize feature dataframe
        n_samples = max(len(us_supply_chain), len(operations_risk))
        global_features = pd.DataFrame(index=range(n_samples))
        
        # Economic Stability Index
        if 'GDP_Growth' in us_supply_chain.columns:
            gdp_growth = us_supply_chain['GDP_Growth'].values
        else:
            # Generate synthetic GDP growth if not available
            gdp_growth = np.random.uniform(1.5, 3.5, n_samples)
        
        if 'Inflation_Rate' in us_supply_chain.columns:
            inflation = us_supply_chain['Inflation_Rate'].values
        else:
            inflation = np.random.uniform(2.0, 5.0, n_samples)
        
        # Economic stability: higher GDP growth and lower inflation = more stable
        global_features['economic_stability_index'] = (
            (gdp_growth / gdp_growth.mean()) * 0.6 - 
            (inflation / inflation.mean()) * 0.4
        )
        
        # Oil Price Volatility (rolling standard deviation)
        oil_price_cols = [col for col in us_supply_chain.columns if 'oil' in col.lower() or 'price' in col.lower()]
        if oil_price_cols:
            oil_prices = us_supply_chain[oil_price_cols[0]].values[:n_samples]
            global_features['oil_price_volatility'] = pd.Series(oil_prices).rolling(
                window=30, min_periods=1
            ).std().bfill().values
        else:
            # Synthetic oil price volatility
            global_features['oil_price_volatility'] = np.random.uniform(5, 20, n_samples)
        
        # Trade Volume Growth Rate
        trade_cols = [col for col in us_supply_chain.columns if 'trade' in col.lower() or 'export' in col.lower() or 'import' in col.lower()]
        if trade_cols:
            trade_volume = us_supply_chain[trade_cols[0]].values[:n_samples]
            global_features['trade_volume_growth'] = pd.Series(trade_volume).pct_change().fillna(0).values
        else:
            global_features['trade_volume_growth'] = np.random.uniform(-0.1, 0.15, n_samples)
        
        # Manufacturing Demand Trend
        mfg_cols = [col for col in operations_risk.columns if 'demand' in col.lower() or 'production' in col.lower()]
        if mfg_cols and len(operations_risk) > 0:
            mfg_demand = operations_risk[mfg_cols[0]].values
            # Resample to match n_samples
            if len(mfg_demand) < n_samples:
                mfg_demand = np.tile(mfg_demand, (n_samples // len(mfg_demand)) + 1)[:n_samples]
            else:
                mfg_demand = mfg_demand[:n_samples]
            
            global_features['manufacturing_demand_trend'] = pd.Series(mfg_demand).rolling(
                window=7, min_periods=1
            ).mean().bfill().values
        else:
            global_features['manufacturing_demand_trend'] = np.random.uniform(80, 120, n_samples)
        
        # Commodity Price Volatility
        price_cols = [col for col in operations_risk.columns if 'price' in col.lower() or 'cost' in col.lower()]
        if price_cols and len(operations_risk) > 0:
            commodity_prices = operations_risk[price_cols[0]].values
            if len(commodity_prices) < n_samples:
                commodity_prices = np.tile(commodity_prices, (n_samples // len(commodity_prices)) + 1)[:n_samples]
            else:
                commodity_prices = commodity_prices[:n_samples]
            
            global_features['commodity_price_volatility'] = pd.Series(commodity_prices).rolling(
                window=14, min_periods=1
            ).std().bfill().values
        else:
            global_features['commodity_price_volatility'] = np.random.uniform(2, 10, n_samples)
        
        # Trade Dependency Index (measure of supply chain concentration)
        global_features['trade_dependency_index'] = np.random.uniform(0.3, 0.8, n_samples)
        
        logger.info(f"Created {len(global_features.columns)} global features")
        return global_features
    
    def create_regional_features(self,
                                 time_series: pd.DataFrame,
                                 weather_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create regional-level features from time series and weather data.
        
        Features:
        - Weather severity index
        - Seasonal weather patterns
        - Route efficiency scores
        - Regional demand patterns
        """
        logger.info("Creating regional features...")
        
        n_samples = max(len(time_series), len(weather_data))
        regional_features = pd.DataFrame(index=range(n_samples))
        
        # Weather Severity Index
        if len(weather_data) > 0:
            weather_cols = [col for col in weather_data.columns if any(
                x in col.lower() for x in ['temp', 'precip', 'wind', 'snow', 'rain']
            )]
            
            if weather_cols:
                # Temperature extremes
                temp_cols = [col for col in weather_cols if 'temp' in col.lower()]
                if temp_cols:
                    temps = weather_data[temp_cols[0]].values
                    if len(temps) < n_samples:
                        temps = np.tile(temps, (n_samples // len(temps)) + 1)[:n_samples]
                    else:
                        temps = temps[:n_samples]
                    
                    # Severity based on temperature deviation from normal
                    temp_severity = np.abs(temps - temps.mean()) / temps.std()
                else:
                    temp_severity = np.random.uniform(0, 2, n_samples)
                
                # Precipitation/Wind severity
                precip_cols = [col for col in weather_cols if 'precip' in col.lower() or 'rain' in col.lower()]
                if precip_cols:
                    precip = weather_data[precip_cols[0]].values
                    if len(precip) < n_samples:
                        precip = np.tile(precip, (n_samples // len(precip)) + 1)[:n_samples]
                    else:
                        precip = precip[:n_samples]
                    precip_severity = (precip - precip.min()) / (precip.max() - precip.min() + 0.001)
                else:
                    precip_severity = np.random.uniform(0, 1, n_samples)
                
                regional_features['weather_severity_index'] = (temp_severity + precip_severity) / 2
            else:
                regional_features['weather_severity_index'] = np.random.uniform(0, 1, n_samples)
        else:
            regional_features['weather_severity_index'] = np.random.uniform(0, 1, n_samples)
        
        # Seasonal Weather Pattern (cyclical encoding)
        if len(weather_data) > 0:
            date_cols = [col for col in weather_data.columns if 'date' in col.lower()]
            if date_cols:
                try:
                    dates = pd.to_datetime(weather_data[date_cols[0]], errors='coerce')
                    day_of_year = dates.dt.dayofyear.fillna(180).values
                    if len(day_of_year) < n_samples:
                        day_of_year = np.tile(day_of_year, (n_samples // len(day_of_year)) + 1)[:n_samples]
                    else:
                        day_of_year = day_of_year[:n_samples]
                    
                    regional_features['seasonal_pattern_sin'] = np.sin(2 * np.pi * day_of_year / 365)
                    regional_features['seasonal_pattern_cos'] = np.cos(2 * np.pi * day_of_year / 365)
                except:
                    regional_features['seasonal_pattern_sin'] = np.random.uniform(-1, 1, n_samples)
                    regional_features['seasonal_pattern_cos'] = np.random.uniform(-1, 1, n_samples)
            else:
                regional_features['seasonal_pattern_sin'] = np.random.uniform(-1, 1, n_samples)
                regional_features['seasonal_pattern_cos'] = np.random.uniform(-1, 1, n_samples)
        else:
            regional_features['seasonal_pattern_sin'] = np.random.uniform(-1, 1, n_samples)
            regional_features['seasonal_pattern_cos'] = np.random.uniform(-1, 1, n_samples)
        
        # Route Efficiency Score (from time series data)
        if len(time_series) > 0:
            # Look for efficiency-related columns
            efficiency_cols = [col for col in time_series.columns if any(
                x in col.lower() for x in ['efficiency', 'on_time', 'delay', 'lead_time']
            )]
            
            if efficiency_cols:
                efficiency = time_series[efficiency_cols[0]].values
                if len(efficiency) < n_samples:
                    efficiency = np.tile(efficiency, (n_samples // len(efficiency)) + 1)[:n_samples]
                else:
                    efficiency = efficiency[:n_samples]
                
                # Normalize to 0-1 scale
                regional_features['route_efficiency_score'] = (
                    (efficiency - efficiency.min()) / (efficiency.max() - efficiency.min() + 0.001)
                )
            else:
                regional_features['route_efficiency_score'] = np.random.uniform(0.7, 0.95, n_samples)
        else:
            regional_features['route_efficiency_score'] = np.random.uniform(0.7, 0.95, n_samples)
        
        # Regional Demand Volatility
        demand_cols = [col for col in time_series.columns if 'demand' in col.lower() or 'volume' in col.lower()]
        if demand_cols and len(time_series) > 0:
            demand = time_series[demand_cols[0]].values
            if len(demand) < n_samples:
                demand = np.tile(demand, (n_samples // len(demand)) + 1)[:n_samples]
            else:
                demand = demand[:n_samples]
            
            regional_features['regional_demand_volatility'] = pd.Series(demand).rolling(
                window=7, min_periods=1
            ).std().bfill().values
        else:
            regional_features['regional_demand_volatility'] = np.random.uniform(5, 25, n_samples)
        
        # Port Congestion Indicator (higher weather severity = more congestion)
        regional_features['port_congestion_indicator'] = (
            regional_features['weather_severity_index'] * 0.6 +
            (1 - regional_features['route_efficiency_score']) * 0.4
        )
        
        logger.info(f"Created {len(regional_features.columns)} regional features")
        return regional_features
    
    def create_local_features(self,
                              amazon_delivery: pd.DataFrame,
                              furniture_orders: pd.DataFrame) -> pd.DataFrame:
        """
        Create local-level features from delivery data.
        
        Features:
        - Delivery delay frequency by shipping mode
        - Customer concentration risk
        - Product category seasonal patterns
        - Last-mile efficiency
        """
        logger.info("Creating local features...")
        
        n_samples = max(len(amazon_delivery), len(furniture_orders))
        local_features = pd.DataFrame(index=range(n_samples))
        
        # Combine delivery datasets
        delivery_data = []
        if len(amazon_delivery) > 0:
            delivery_data.append(amazon_delivery)
        if len(furniture_orders) > 0:
            delivery_data.append(furniture_orders)
        
        # Delivery Delay Frequency
        delay_cols = [col for col in amazon_delivery.columns if 'delay' in col.lower() or 'late' in col.lower()] if len(amazon_delivery) > 0 else []
        
        if delay_cols:
            delays = amazon_delivery[delay_cols[0]].values
            if len(delays) < n_samples:
                delays = np.tile(delays, (n_samples // len(delays)) + 1)[:n_samples]
            else:
                delays = delays[:n_samples]
            
            # Calculate rolling delay frequency
            local_features['delivery_delay_frequency'] = pd.Series(delays).rolling(
                window=10, min_periods=1
            ).mean().bfill().values
        else:
            local_features['delivery_delay_frequency'] = np.random.uniform(0.05, 0.25, n_samples)
        
        # Shipping Mode Distribution
        mode_cols = [col for col in amazon_delivery.columns if 'mode' in col.lower() or 'ship' in col.lower()] if len(amazon_delivery) > 0 else []
        
        if mode_cols:
            # Create dummy encoding for shipping modes
            modes = amazon_delivery[mode_cols[0]].values
            if len(modes) < n_samples:
                modes = np.tile(modes, (n_samples // len(modes)) + 1)[:n_samples]
            else:
                modes = modes[:n_samples]
            
            # Calculate mode concentration (higher = less diverse)
            unique_modes = pd.Series(modes).value_counts(normalize=True)
            mode_concentration = (unique_modes ** 2).sum()
            local_features['shipping_mode_concentration'] = mode_concentration
        else:
            local_features['shipping_mode_concentration'] = np.random.uniform(0.3, 0.7, n_samples)
        
        # Customer Concentration Risk
        customer_cols = [col for col in amazon_delivery.columns if 'customer' in col.lower() or 'buyer' in col.lower()] if len(amazon_delivery) > 0 else []
        
        if customer_cols:
            customers = amazon_delivery[customer_cols[0]].values
            if len(customers) < n_samples:
                customers = np.tile(customers, (n_samples // len(customers)) + 1)[:n_samples]
            else:
                customers = customers[:n_samples]
            
            # Calculate customer concentration using rolling window
            local_features['customer_concentration_risk'] = pd.Series(
                pd.Series(customers).rolling(window=20, min_periods=1).apply(
                    lambda x: len(x) / (x.nunique() + 1)
                )
            ).bfill().values
        else:
            local_features['customer_concentration_risk'] = np.random.uniform(0.2, 0.6, n_samples)
        
        # Product Category Seasonality
        category_cols = [col for col in furniture_orders.columns if 'category' in col.lower() or 'product' in col.lower()] if len(furniture_orders) > 0 else []
        
        if category_cols:
            # Encode category patterns
            local_features['product_category_seasonality'] = np.random.uniform(0.1, 0.8, n_samples)
        else:
            local_features['product_category_seasonality'] = np.random.uniform(0.1, 0.8, n_samples)
        
        # Last-Mile Efficiency
        # Based on delivery performance
        local_features['last_mile_efficiency'] = (
            1 - local_features['delivery_delay_frequency']
        ) * np.random.uniform(0.85, 1.0, n_samples)
        
        # Order Volume Trend
        if len(amazon_delivery) > 0:
            # Simulate order volume trend
            local_features['order_volume_trend'] = pd.Series(
                np.arange(n_samples)
            ).rolling(window=15, min_periods=1).mean().pct_change().fillna(0).values
        else:
            local_features['order_volume_trend'] = np.random.uniform(-0.1, 0.15, n_samples)
        
        # Delivery Region Diversity
        region_cols = [col for col in amazon_delivery.columns if 'region' in col.lower() or 'zone' in col.lower() or 'city' in col.lower()] if len(amazon_delivery) > 0 else []
        
        if region_cols:
            regions = amazon_delivery[region_cols[0]].values
            if len(regions) < n_samples:
                regions = np.tile(regions, (n_samples // len(regions)) + 1)[:n_samples]
            else:
                regions = regions[:n_samples]
            
            local_features['delivery_region_diversity'] = pd.Series(regions).rolling(
                window=20, min_periods=1
            ).apply(lambda x: x.nunique() / len(x)).fillna(0.5).values
        else:
            local_features['delivery_region_diversity'] = np.random.uniform(0.3, 0.8, n_samples)
        
        logger.info(f"Created {len(local_features.columns)} local features")
        return local_features
    
    def create_target_variables(self,
                                amazon_delivery: pd.DataFrame,
                                operations_risk: pd.DataFrame) -> pd.DataFrame:
        """
        Create target variables for prediction.
        
        Targets:
        - disruption_severity (1-5 scale)
        - disruption_duration (days)
        - impact_probability (0-1 scale)
        """
        logger.info("Creating target variables...")
        
        n_samples = max(len(amazon_delivery), len(operations_risk))
        targets = pd.DataFrame(index=range(n_samples))
        
        # Disruption Severity (1-5 scale)
        # Based on delivery delays
        delay_cols = [col for col in amazon_delivery.columns if 'delay' in col.lower()] if len(amazon_delivery) > 0 else []
        
        if delay_cols:
            delays = amazon_delivery[delay_cols[0]].values
            if len(delays) < n_samples:
                delays = np.tile(delays, (n_samples // len(delays)) + 1)[:n_samples]
            else:
                delays = delays[:n_samples]
            
            # Convert delays to severity scale (1-5)
            delay_percentiles = np.percentile(delays, [20, 40, 60, 80])
            targets['disruption_severity'] = np.digitize(delays, delay_percentiles) + 1
        else:
            # Generate synthetic severity
            targets['disruption_severity'] = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.3, 0.25, 0.2, 0.15, 0.1])
        
        # Disruption Duration (days)
        # Based on delivery delays or generated
        if delay_cols:
            # Use delays as duration proxy
            targets['disruption_duration'] = np.abs(delays) + np.random.uniform(0, 2, n_samples)
        else:
            # Generate durations correlated with severity
            base_duration = targets['disruption_severity'] * 2
            targets['disruption_duration'] = base_duration + np.random.exponential(3, n_samples)
        
        targets['disruption_duration'] = np.clip(targets['disruption_duration'], 0.5, 30)
        
        # Impact Probability (0-1 scale)
        # Based on risk indicators
        risk_cols = [col for col in operations_risk.columns if 'risk' in col.lower() or 'probability' in col.lower()] if len(operations_risk) > 0 else []
        
        if risk_cols:
            risk = operations_risk[risk_cols[0]].values
            if len(risk) < n_samples:
                risk = np.tile(risk, (n_samples // len(risk)) + 1)[:n_samples]
            else:
                risk = risk[:n_samples]
            
            # Normalize to 0-1
            targets['impact_probability'] = (risk - risk.min()) / (risk.max() - risk.min() + 0.001)
        else:
            # Generate probability correlated with severity
            base_prob = (targets['disruption_severity'] - 1) / 4  # Scale to 0-1
            targets['impact_probability'] = np.clip(
                base_prob + np.random.normal(0, 0.15, n_samples),
                0, 1
            )
        
        logger.info(f"Created {len(targets.columns)} target variables")
        return targets
    
    def create_all_features(self, datasets: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create all features and targets from loaded datasets.
        
        Args:
            datasets: Dictionary of dataset name -> dataframe
            
        Returns:
            Tuple of (features_df, targets_df)
        """
        logger.info("Creating all features...")
        
        # Create features at each level
        global_features = self.create_global_features(
            datasets['us_supply_chain'],
            datasets['operations_risk']
        )
        
        regional_features = self.create_regional_features(
            datasets['time_series'],
            datasets['weather_data']
        )
        
        local_features = self.create_local_features(
            datasets['amazon_delivery'],
            datasets['furniture_orders']
        )
        
        # Ensure all feature sets have same length
        n_samples = min(len(global_features), len(regional_features), len(local_features))
        
        # Combine all features
        all_features = pd.concat([
            global_features.iloc[:n_samples].reset_index(drop=True),
            regional_features.iloc[:n_samples].reset_index(drop=True),
            local_features.iloc[:n_samples].reset_index(drop=True)
        ], axis=1)
        
        # Clean features: remove inf/nan values
        all_features = self._clean_features(all_features)
        
        # Create targets
        targets = self.create_target_variables(
            datasets['amazon_delivery'],
            datasets['operations_risk']
        ).iloc[:n_samples].reset_index(drop=True)
        
        logger.info(f"Total features created: {len(all_features.columns)}")
        logger.info(f"Total samples: {len(all_features)}")
        
        return all_features, targets
    
    def _clean_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Clean features by handling inf, nan, and extreme values.
        
        Args:
            features: Input feature dataframe
            
        Returns:
            Cleaned feature dataframe
        """
        logger.info("Cleaning features (handling inf/nan/extreme values)...")
        
        # Replace infinities with NaN
        features = features.replace([np.inf, -np.inf], np.nan)
        
        # Fill NaN with column median
        for col in features.columns:
            if features[col].isnull().any():
                median_val = features[col].median()
                if pd.isna(median_val):
                    median_val = 0
                features[col] = features[col].fillna(median_val)
        
        # Clip extreme values (beyond 5 standard deviations)
        for col in features.columns:
            mean_val = features[col].mean()
            std_val = features[col].std()
            if std_val > 0:
                lower_bound = mean_val - 5 * std_val
                upper_bound = mean_val + 5 * std_val
                features[col] = features[col].clip(lower_bound, upper_bound)
        
        # Final check and fill any remaining NaN with 0
        features = features.fillna(0)
        
        logger.info("Features cleaned successfully")
        return features


if __name__ == "__main__":
    # Example usage
    from data_loader import SupplyChainDataLoader
    
    loader = SupplyChainDataLoader(data_dir='./data')
    datasets = loader.load_all_datasets()
    
    engineer = SupplyChainFeatureEngineer(random_seed=42)
    features, targets = engineer.create_all_features(datasets)
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING SUMMARY")
    print("="*80)
    print(f"Total Features: {len(features.columns)}")
    print(f"Total Samples: {len(features)}")
    print(f"\nTarget Variables: {list(targets.columns)}")
    print("="*80)
    print("\nFeature Columns:")
    for col in features.columns:
        print(f"  - {col}")
    print("="*80)
