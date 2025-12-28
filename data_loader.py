"""
Multi-Asset Risk Dashboard - Data Loader Module
Handles data acquisition, cleaning, and preprocessing with institutional-grade standards
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import Dict, Tuple, Optional, List
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AssetDataLoader:
    """
    Institutional-grade asset data loader with comprehensive error handling
    and data quality validation.
    """
    
    def __init__(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        min_data_points: int = 252,
        max_missing_pct: float = 0.05
    ):
        """
        Initialize the data loader.
        
        Parameters:
        -----------
        tickers : List[str]
            List of ticker symbols to fetch
        start_date : str
            Start date in 'YYYY-MM-DD' format
        end_date : str
            End date in 'YYYY-MM-DD' format
        min_data_points : int
            Minimum number of data points required
        max_missing_pct : float
            Maximum percentage of missing data allowed
        """
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.min_data_points = min_data_points
        self.max_missing_pct = max_missing_pct
        
        self.prices = None
        self.returns = None
        self.log_returns = None
        self.metadata = {}
        
        logger.info(f"Initialized DataLoader for {len(tickers)} assets")
        logger.info(f"Date range: {start_date} to {end_date}")
    
    def fetch_data(self, retry_count: int = 3) -> pd.DataFrame:
        """
        Fetch price data from Yahoo Finance with retry logic.
        
        Parameters:
        -----------
        retry_count : int
            Number of retries for failed downloads
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with adjusted close prices
        """
        logger.info("Fetching data from Yahoo Finance...")
        
        for attempt in range(retry_count):
            try:
                # Download data using yfinance
                data = yf.download(
                    tickers=self.tickers,
                    start=self.start_date,
                    end=self.end_date,
                    progress=False,
                    auto_adjust=True,
                    threads=True
                )
                
                # Extract close prices
                if len(self.tickers) == 1:
                    prices = data[['Close']].copy()
                    prices.columns = self.tickers
                else:
                    prices = data['Close'].copy()
                
                # Validate data
                self._validate_data(prices)
                
                self.prices = prices
                logger.info(f"Successfully fetched {len(prices)} data points")
                
                return prices
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt == retry_count - 1:
                    logger.error("All retry attempts failed")
                    raise
        
        return None
    
    def _validate_data(self, prices: pd.DataFrame) -> None:
        """
        Validate data quality and completeness.
        
        Parameters:
        -----------
        prices : pd.DataFrame
            Price data to validate
        """
        # Check minimum data points
        if len(prices) < self.min_data_points:
            raise ValueError(
                f"Insufficient data: {len(prices)} points, "
                f"minimum {self.min_data_points} required"
            )
        
        # Check for missing data
        for ticker in prices.columns:
            missing_pct = prices[ticker].isna().sum() / len(prices)
            if missing_pct > self.max_missing_pct:
                logger.warning(
                    f"{ticker}: {missing_pct:.2%} missing data "
                    f"(max {self.max_missing_pct:.2%} allowed)"
                )
        
        # Store metadata
        self.metadata['data_start'] = prices.index[0]
        self.metadata['data_end'] = prices.index[-1]
        self.metadata['n_observations'] = len(prices)
        self.metadata['missing_data'] = {
            ticker: prices[ticker].isna().sum() 
            for ticker in prices.columns
        }
        
        logger.info("Data validation completed successfully")
    
    def clean_data(self, method: str = 'forward_fill') -> pd.DataFrame:
        """
        Clean data by handling missing values and outliers.
        
        Parameters:
        -----------
        method : str
            Method for handling missing data: 'forward_fill', 'linear', 'drop'
            
        Returns:
        --------
        pd.DataFrame
            Cleaned price data
        """
        if self.prices is None:
            raise ValueError("No data loaded. Call fetch_data() first.")
        
        logger.info(f"Cleaning data using method: {method}")
        cleaned = self.prices.copy()
        
        # Handle missing values
        if method == 'forward_fill':
            cleaned = cleaned.fillna(method='ffill').fillna(method='bfill')
        elif method == 'linear':
            cleaned = cleaned.interpolate(method='linear')
        elif method == 'drop':
            cleaned = cleaned.dropna()
        else:
            raise ValueError(f"Unknown cleaning method: {method}")
        
        # Remove extreme outliers (>10 standard deviations in daily returns)
        returns = cleaned.pct_change()
        for ticker in cleaned.columns:
            std = returns[ticker].std()
            mean = returns[ticker].mean()
            outliers = np.abs(returns[ticker] - mean) > 10 * std
            
            if outliers.sum() > 0:
                logger.warning(f"{ticker}: Detected {outliers.sum()} extreme outliers")
                # Replace outliers with forward-filled values
                cleaned.loc[outliers, ticker] = np.nan
                cleaned[ticker] = cleaned[ticker].fillna(method='ffill')
        
        self.prices = cleaned
        logger.info("Data cleaning completed")
        
        return cleaned
    
    def calculate_returns(
        self,
        method: str = 'simple',
        remove_first: bool = True
    ) -> pd.DataFrame:
        """
        Calculate returns from price data.
        
        Parameters:
        -----------
        method : str
            'simple' for arithmetic returns, 'log' for logarithmic returns
        remove_first : bool
            Remove first row (NaN) from returns
            
        Returns:
        --------
        pd.DataFrame
            Returns data
        """
        if self.prices is None:
            raise ValueError("No price data available. Call fetch_data() first.")
        
        logger.info(f"Calculating {method} returns")
        
        if method == 'simple':
            returns = self.prices.pct_change()
            self.returns = returns[1:] if remove_first else returns
        elif method == 'log':
            returns = np.log(self.prices / self.prices.shift(1))
            self.log_returns = returns[1:] if remove_first else returns
        else:
            raise ValueError(f"Unknown return method: {method}")
        
        # Calculate both if only one requested
        if method == 'simple' and self.log_returns is None:
            self.log_returns = np.log(self.prices / self.prices.shift(1))
            if remove_first:
                self.log_returns = self.log_returns[1:]
        elif method == 'log' and self.returns is None:
            self.returns = self.prices.pct_change()
            if remove_first:
                self.returns = self.returns[1:]
        
        logger.info(f"Returns calculated: {len(self.returns)} observations")
        
        return self.returns if method == 'simple' else self.log_returns
    
    def get_descriptive_statistics(self) -> pd.DataFrame:
        """
        Calculate comprehensive descriptive statistics.
        
        Returns:
        --------
        pd.DataFrame
            Descriptive statistics for all assets
        """
        if self.returns is None:
            self.calculate_returns()
        
        stats_dict = {}
        
        for ticker in self.returns.columns:
            ret = self.returns[ticker].dropna()
            
            stats_dict[ticker] = {
                'Mean': ret.mean() * 252,  # Annualized
                'Std': ret.std() * np.sqrt(252),  # Annualized
                'Skewness': ret.skew(),
                'Kurtosis': ret.kurtosis(),
                'Min': ret.min(),
                'Max': ret.max(),
                'Median': ret.median(),
                'VaR_95': np.percentile(ret, 5),
                'VaR_99': np.percentile(ret, 1),
                'CVaR_95': ret[ret <= np.percentile(ret, 5)].mean(),
                'CVaR_99': ret[ret <= np.percentile(ret, 1)].mean(),
            }
        
        stats_df = pd.DataFrame(stats_dict).T
        
        logger.info("Descriptive statistics calculated")
        
        return stats_df
    
    def calculate_correlation_matrix(
        self,
        window: Optional[int] = None,
        method: str = 'pearson'
    ) -> pd.DataFrame:
        """
        Calculate correlation matrix.
        
        Parameters:
        -----------
        window : Optional[int]
            Rolling window size. If None, use entire period
        method : str
            Correlation method: 'pearson', 'spearman', 'kendall'
            
        Returns:
        --------
        pd.DataFrame
            Correlation matrix or rolling correlations
        """
        if self.returns is None:
            self.calculate_returns()
        
        if window is None:
            corr = self.returns.corr(method=method)
            logger.info(f"Calculated {method} correlation matrix")
        else:
            corr = self.returns.rolling(window=window).corr(method=method)
            logger.info(f"Calculated rolling {method} correlation (window={window})")
        
        return corr
    
    def calculate_covariance_matrix(
        self,
        window: Optional[int] = None,
        shrinkage: bool = False
    ) -> pd.DataFrame:
        """
        Calculate covariance matrix with optional shrinkage.
        
        Parameters:
        -----------
        window : Optional[int]
            Rolling window size. If None, use entire period
        shrinkage : bool
            Apply Ledoit-Wolf shrinkage to improve estimation
            
        Returns:
        --------
        pd.DataFrame
            Covariance matrix
        """
        if self.returns is None:
            self.calculate_returns()
        
        if window is None:
            if shrinkage:
                from sklearn.covariance import LedoitWolf
                lw = LedoitWolf()
                cov = lw.fit(self.returns.dropna()).covariance_
                cov = pd.DataFrame(
                    cov,
                    index=self.returns.columns,
                    columns=self.returns.columns
                )
                logger.info("Calculated covariance matrix with Ledoit-Wolf shrinkage")
            else:
                cov = self.returns.cov()
                logger.info("Calculated sample covariance matrix")
        else:
            cov = self.returns.rolling(window=window).cov()
            logger.info(f"Calculated rolling covariance (window={window})")
        
        return cov
    
    def get_data_quality_report(self) -> Dict:
        """
        Generate comprehensive data quality report.
        
        Returns:
        --------
        Dict
            Data quality metrics and diagnostics
        """
        if self.prices is None or self.returns is None:
            raise ValueError("Data not loaded. Call fetch_data() and calculate_returns() first.")
        
        report = {
            'metadata': self.metadata.copy(),
            'price_statistics': {},
            'return_statistics': {},
            'data_quality': {}
        }
        
        # Price statistics
        for ticker in self.prices.columns:
            report['price_statistics'][ticker] = {
                'first_price': self.prices[ticker].iloc[0],
                'last_price': self.prices[ticker].iloc[-1],
                'min_price': self.prices[ticker].min(),
                'max_price': self.prices[ticker].max(),
                'mean_price': self.prices[ticker].mean(),
            }
        
        # Return statistics
        for ticker in self.returns.columns:
            ret = self.returns[ticker].dropna()
            report['return_statistics'][ticker] = {
                'mean_daily': ret.mean(),
                'std_daily': ret.std(),
                'annualized_return': ret.mean() * 252,
                'annualized_vol': ret.std() * np.sqrt(252),
                'sharpe_ratio': (ret.mean() * 252) / (ret.std() * np.sqrt(252)),
                'skewness': ret.skew(),
                'kurtosis': ret.kurtosis(),
            }
        
        # Data quality metrics
        for ticker in self.prices.columns:
            report['data_quality'][ticker] = {
                'missing_values': self.prices[ticker].isna().sum(),
                'missing_pct': self.prices[ticker].isna().sum() / len(self.prices),
                'zero_returns': (self.returns[ticker] == 0).sum(),
                'consecutive_zeros': self._max_consecutive_zeros(self.returns[ticker]),
            }
        
        logger.info("Data quality report generated")
        
        return report
    
    def _max_consecutive_zeros(self, series: pd.Series) -> int:
        """Calculate maximum consecutive zero returns."""
        zero_mask = (series == 0)
        consecutive = zero_mask.groupby((zero_mask != zero_mask.shift()).cumsum()).sum()
        return consecutive.max() if len(consecutive) > 0 else 0
    
    def export_data(
        self,
        filename: str,
        include_returns: bool = True,
        include_stats: bool = True
    ) -> None:
        """
        Export data to Excel file.
        
        Parameters:
        -----------
        filename : str
            Output filename
        include_returns : bool
            Include returns in export
        include_stats : bool
            Include descriptive statistics
        """
        logger.info(f"Exporting data to {filename}")
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Export prices
            self.prices.to_excel(writer, sheet_name='Prices')
            
            # Export returns
            if include_returns and self.returns is not None:
                self.returns.to_excel(writer, sheet_name='Returns')
            
            # Export statistics
            if include_stats:
                stats = self.get_descriptive_statistics()
                stats.to_excel(writer, sheet_name='Statistics')
                
                corr = self.calculate_correlation_matrix()
                corr.to_excel(writer, sheet_name='Correlation')
                
                cov = self.calculate_covariance_matrix()
                cov.to_excel(writer, sheet_name='Covariance')
        
        logger.info("Data export completed")


def load_portfolio_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    clean: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, AssetDataLoader]:
    """
    Convenience function to load and prepare portfolio data.
    
    Parameters:
    -----------
    tickers : List[str]
        List of ticker symbols
    start_date : str
        Start date
    end_date : str
        End date
    clean : bool
        Whether to clean data
        
    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame, AssetDataLoader]
        Prices, returns, and loader object
    """
    logger.info("Loading portfolio data...")
    
    # Initialize loader
    loader = AssetDataLoader(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date
    )
    
    # Fetch data
    prices = loader.fetch_data()
    
    # Clean data if requested
    if clean:
        prices = loader.clean_data(method='forward_fill')
    
    # Calculate returns
    returns = loader.calculate_returns(method='simple')
    
    logger.info("Portfolio data loaded successfully")
    
    return prices, returns, loader


if __name__ == "__main__":
    # Example usage
    from config import ALL_TICKERS, DATA_START_DATE, DATA_END_DATE
    
    # Load data
    prices, returns, loader = load_portfolio_data(
        tickers=ALL_TICKERS,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE
    )
    
    # Get statistics
    stats = loader.get_descriptive_statistics()
    print("\nDescriptive Statistics:")
    print(stats)
    
    # Get data quality report
    quality_report = loader.get_data_quality_report()
    print("\nData Quality Report:")
    for key, value in quality_report['metadata'].items():
        print(f"{key}: {value}")
