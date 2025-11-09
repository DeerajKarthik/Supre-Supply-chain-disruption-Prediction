"""
Data Loader Module for Supply Chain Disruption Predictor
Downloads and loads datasets from Kaggle API with caching support.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SupplyChainDataLoader:
    """
    Handles downloading and loading supply chain datasets from Kaggle.
    Implements caching to avoid repeated downloads.
    """
    
    # Dataset configurations
    DATASETS = {
        'us_supply_chain': {
            'name': 'yuanchunhong/us-supply-chain-risk-analysis-dataset',
            'level': 'global',
            'category': 'economic'
        },
        'operations_risk': {
            'name': 'zoya77/supply-chain-operations-and-risk-analysis-dataset',
            'level': 'global',
            'category': 'operations'
        },
        'time_series': {
            'name': 'philiphyde1/time-series-supply-chain-dataset',
            'level': 'regional',
            'category': 'time_series'
        },
        'weather_data': {
            'name': 'sushantdahal10/daily-weather-data-for-major-cities-janfeb-2025',
            'level': 'regional',
            'category': 'weather'
        },
        'amazon_delivery': {
            'name': 'sujalsuthar/amazon-delivery-dataset',
            'level': 'local',
            'category': 'delivery'
        },
        'furniture_orders': {
            'name': 'pratyushpuri/online-furniture-orders-delivery-and-assembly-2025',
            'level': 'local',
            'category': 'delivery'
        }
    }
    
    def __init__(self, data_dir: str = './data', use_cache: bool = True):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory to store downloaded datasets
            use_cache: Whether to use cached data if available
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.datasets = {}
        
    def _setup_kaggle_api(self):
        """Configure Kaggle API credentials."""
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            return api
        except Exception as e:
            logger.error(f"Failed to authenticate Kaggle API: {e}")
            logger.info("Please ensure ~/.kaggle/kaggle.json exists with valid credentials")
            raise
    
    def download_dataset(self, dataset_key: str, force: bool = False) -> Path:
        """
        Download a dataset from Kaggle.
        
        Args:
            dataset_key: Key from DATASETS dictionary
            force: Force re-download even if cached
            
        Returns:
            Path to downloaded dataset directory
        """
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}")
        
        dataset_info = self.DATASETS[dataset_key]
        dataset_name = dataset_info['name']
        dataset_path = self.data_dir / dataset_key
        
        # Check cache
        if self.use_cache and not force and dataset_path.exists():
            logger.info(f"Using cached dataset: {dataset_key}")
            return dataset_path
        
        # Download dataset
        logger.info(f"Downloading dataset: {dataset_name}")
        dataset_path.mkdir(parents=True, exist_ok=True)
        
        try:
            api = self._setup_kaggle_api()
            api.dataset_download_files(
                dataset_name,
                path=str(dataset_path),
                unzip=True,
                quiet=False
            )
            logger.info(f"Successfully downloaded: {dataset_key}")
        except Exception as e:
            logger.error(f"Failed to download {dataset_key}: {e}")
            raise
        
        return dataset_path
    
    def download_all_datasets(self, force: bool = False):
        """Download all required datasets."""
        logger.info("Starting download of all datasets...")
        for dataset_key in self.DATASETS.keys():
            self.download_dataset(dataset_key, force=force)
        logger.info("All datasets downloaded successfully!")
    
    def load_us_supply_chain(self) -> pd.DataFrame:
        """Load US supply chain risk analysis dataset."""
        dataset_path = self.data_dir / 'us_supply_chain'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded US supply chain data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        return df
    
    def load_operations_risk(self) -> pd.DataFrame:
        """Load supply chain operations and risk analysis dataset."""
        dataset_path = self.data_dir / 'operations_risk'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded operations risk data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        return df
    
    def load_time_series(self) -> pd.DataFrame:
        """Load time series supply chain dataset."""
        dataset_path = self.data_dir / 'time_series'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded time series data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        
        # Parse dates if present
        date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        for col in date_cols:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except:
                pass
        
        return df
    
    def load_weather_data(self) -> pd.DataFrame:
        """Load daily weather data for major cities."""
        dataset_path = self.data_dir / 'weather_data'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded weather data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        
        # Parse dates
        date_cols = [col for col in df.columns if 'date' in col.lower()]
        for col in date_cols:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except:
                pass
        
        return df
    
    def load_amazon_delivery(self) -> pd.DataFrame:
        """Load Amazon delivery dataset."""
        dataset_path = self.data_dir / 'amazon_delivery'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded Amazon delivery data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        return df
    
    def load_furniture_orders(self) -> pd.DataFrame:
        """Load furniture orders delivery and assembly dataset."""
        dataset_path = self.data_dir / 'furniture_orders'
        csv_files = list(dataset_path.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_path}")
        
        df = pd.read_csv(csv_files[0])
        logger.info(f"Loaded furniture orders data: {df.shape}")
        
        # Minimal preprocessing
        df = self._basic_clean(df)
        return df
    
    def _basic_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply basic cleaning to dataset.
        
        Args:
            df: Input dataframe
            
        Returns:
            Cleaned dataframe
        """
        # Remove duplicate rows
        initial_shape = df.shape
        df = df.drop_duplicates()
        
        if df.shape[0] < initial_shape[0]:
            logger.info(f"Removed {initial_shape[0] - df.shape[0]} duplicate rows")
        
        # Handle missing values (forward fill then median)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].ffill().fillna(df[col].median())
            
            # Replace infinities with NaN, then fill with median
            if np.isinf(df[col]).any():
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                df[col] = df[col].fillna(df[col].median())
            
            # Final safety: if still NaN (e.g., all values were inf), fill with 0
            if df[col].isnull().any():
                df[col] = df[col].fillna(0)
        
        # Fill categorical missing values with mode or 'Unknown'
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val[0])
                else:
                    df[col] = df[col].fillna('Unknown')
        
        return df
    
    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Load all datasets into memory.
        
        Returns:
            Dictionary of dataset name -> dataframe
        """
        logger.info("Loading all datasets...")
        
        self.datasets = {
            'us_supply_chain': self.load_us_supply_chain(),
            'operations_risk': self.load_operations_risk(),
            'time_series': self.load_time_series(),
            'weather_data': self.load_weather_data(),
            'amazon_delivery': self.load_amazon_delivery(),
            'furniture_orders': self.load_furniture_orders()
        }
        
        logger.info("All datasets loaded successfully!")
        return self.datasets
    
    def get_dataset_summary(self) -> pd.DataFrame:
        """Get summary statistics for all loaded datasets."""
        if not self.datasets:
            self.load_all_datasets()
        
        summaries = []
        for name, df in self.datasets.items():
            info = self.DATASETS[name]
            summaries.append({
                'Dataset': name,
                'Level': info['level'],
                'Category': info['category'],
                'Rows': df.shape[0],
                'Columns': df.shape[1],
                'Memory (MB)': df.memory_usage(deep=True).sum() / (1024**2)
            })
        
        return pd.DataFrame(summaries)


if __name__ == "__main__":
    # Example usage
    loader = SupplyChainDataLoader(data_dir='./data')
    
    # Download all datasets (comment out if already downloaded)
    # loader.download_all_datasets()
    
    # Load all datasets
    datasets = loader.load_all_datasets()
    
    # Print summary
    print("\n" + "="*80)
    print("DATASET SUMMARY")
    print("="*80)
    print(loader.get_dataset_summary().to_string(index=False))
    print("="*80)
