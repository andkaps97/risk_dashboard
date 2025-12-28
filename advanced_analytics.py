"""
Multi-Asset Risk Dashboard - Advanced Analytics Module
VaR Backtesting, Regime Detection, and Advanced Risk Measures
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Optional, List
import logging
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class AdvancedRiskAnalytics:
    """
    Advanced risk analytics including VaR backtesting, regime detection,
    and sophisticated risk measures.
    """
    
    def __init__(
        self,
        returns: pd.DataFrame,
        portfolio_returns: pd.Series
    ):
        """
        Initialize advanced analytics.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Asset returns
        portfolio_returns : pd.Series
            Portfolio returns
        """
        self.returns = returns
        self.portfolio_returns = portfolio_returns
        
        logger.info("AdvancedRiskAnalytics initialized")
    
    # ========================================================================
    # VAR BACKTESTING
    # ========================================================================
    
    def kupiec_test(
        self,
        var_forecasts: pd.Series,
        actual_returns: pd.Series,
        confidence_level: float = 0.95
    ) -> Dict:
        """
        Perform Kupiec's Proportion of Failures (POF) test.
        Tests if VaR violations occur at expected frequency.
        
        Parameters:
        -----------
        var_forecasts : pd.Series
            VaR forecasts
        actual_returns : pd.Series
            Actual returns
        confidence_level : float
            VaR confidence level
            
        Returns:
        --------
        Dict
            Test results and statistics
        """
        # Align series
        var_forecasts, actual_returns = var_forecasts.align(actual_returns, join='inner')
        
        # Count violations
        violations = (actual_returns < var_forecasts).sum()
        n = len(actual_returns)
        
        # Expected violations
        expected_violations = n * (1 - confidence_level)
        violation_rate = violations / n
        
        # Kupiec LR test statistic
        p = 1 - confidence_level
        if violations == 0 or violations == n:
            lr_stat = np.inf if violations != expected_violations else 0
            p_value = 1.0 if violations == expected_violations else 0.0
        else:
            lr_stat = -2 * (
                np.log((1 - p) ** (n - violations) * p ** violations) -
                np.log((1 - violation_rate) ** (n - violations) * violation_rate ** violations)
            )
            # Chi-square distribution with 1 degree of freedom
            p_value = 1 - stats.chi2.cdf(lr_stat, df=1)
        
        # Decision (reject if p-value < 0.05)
        reject = p_value < 0.05
        
        results = {
            'test_name': 'Kupiec POF Test',
            'violations': int(violations),
            'expected_violations': expected_violations,
            'violation_rate': violation_rate,
            'expected_rate': 1 - confidence_level,
            'lr_statistic': lr_stat,
            'p_value': p_value,
            'reject_null': reject,
            'conclusion': 'VaR model is ADEQUATE' if not reject else 'VaR model is INADEQUATE'
        }
        
        logger.info(f"Kupiec test: {results['conclusion']} (p-value: {p_value:.4f})")
        
        return results
    
    def christoffersen_test(
        self,
        var_forecasts: pd.Series,
        actual_returns: pd.Series
    ) -> Dict:
        """
        Perform Christoffersen's Conditional Coverage test.
        Tests both frequency and independence of VaR violations.
        
        Parameters:
        -----------
        var_forecasts : pd.Series
            VaR forecasts
        actual_returns : pd.Series
            Actual returns
            
        Returns:
        --------
        Dict
            Test results
        """
        # Align series
        var_forecasts, actual_returns = var_forecasts.align(actual_returns, join='inner')
        
        # Create violations indicator
        violations = (actual_returns < var_forecasts).astype(int)
        
        # Count violation patterns
        n00 = ((violations == 0) & (violations.shift(1) == 0)).sum()
        n01 = ((violations == 1) & (violations.shift(1) == 0)).sum()
        n10 = ((violations == 0) & (violations.shift(1) == 1)).sum()
        n11 = ((violations == 1) & (violations.shift(1) == 1)).sum()
        
        # Transition probabilities
        pi_01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
        pi_11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        
        # LR test for independence
        if pi_01 == 0 or pi_11 == 0 or pi_01 == 1 or pi_11 == 1:
            lr_ind = 0
        else:
            lr_ind = -2 * (
                (n00 + n01) * np.log(1 - pi) + (n01 + n11) * np.log(pi) -
                n00 * np.log(1 - pi_01) - n01 * np.log(pi_01) -
                n10 * np.log(1 - pi_11) - n11 * np.log(pi_11)
            )
        
        p_value_ind = 1 - stats.chi2.cdf(lr_ind, df=1)
        reject_ind = p_value_ind < 0.05
        
        results = {
            'test_name': 'Christoffersen Independence Test',
            'n00': int(n00),
            'n01': int(n01),
            'n10': int(n10),
            'n11': int(n11),
            'pi_01': pi_01,
            'pi_11': pi_11,
            'lr_statistic': lr_ind,
            'p_value': p_value_ind,
            'reject_null': reject_ind,
            'conclusion': 'Violations are INDEPENDENT' if not reject_ind else 'Violations are CLUSTERED'
        }
        
        logger.info(f"Christoffersen test: {results['conclusion']} (p-value: {p_value_ind:.4f})")
        
        return results
    
    def backtest_var_model(
        self,
        var_forecasts: pd.Series,
        actual_returns: pd.Series,
        confidence_level: float = 0.95
    ) -> Dict:
        """
        Comprehensive VaR model backtesting.
        
        Parameters:
        -----------
        var_forecasts : pd.Series
            VaR forecasts
        actual_returns : pd.Series
            Actual returns
        confidence_level : float
            VaR confidence level
            
        Returns:
        --------
        Dict
            Complete backtest results
        """
        logger.info("Running comprehensive VaR backtesting...")
        
        # Align series
        var_forecasts, actual_returns = var_forecasts.align(actual_returns, join='inner')
        
        # Kupiec test
        kupiec_results = self.kupiec_test(var_forecasts, actual_returns, confidence_level)
        
        # Christoffersen test
        christoffersen_results = self.christoffersen_test(var_forecasts, actual_returns)
        
        # Additional statistics
        violations = actual_returns < var_forecasts
        violation_returns = actual_returns[violations]
        
        results = {
            'kupiec_test': kupiec_results,
            'christoffersen_test': christoffersen_results,
            'summary_statistics': {
                'total_observations': len(actual_returns),
                'total_violations': int(violations.sum()),
                'violation_rate': violations.mean(),
                'expected_rate': 1 - confidence_level,
                'average_violation': violation_returns.mean() if len(violation_returns) > 0 else 0,
                'max_violation': violation_returns.min() if len(violation_returns) > 0 else 0,
                'violation_dates': violation_returns.index.tolist() if len(violation_returns) > 0 else []
            }
        }
        
        logger.info("VaR backtesting completed")
        
        return results
    
    # ========================================================================
    # REGIME DETECTION
    # ========================================================================
    
    def detect_correlation_regimes(
        self,
        window: int = 126,
        n_regimes: int = 3
    ) -> Tuple[pd.Series, Dict]:
        """
        Detect correlation regimes using rolling correlation.
        
        Parameters:
        -----------
        window : int
            Rolling window size
        n_regimes : int
            Number of regimes to identify
            
        Returns:
        --------
        Tuple[pd.Series, Dict]
            Regime labels and statistics
        """
        logger.info("Detecting correlation regimes...")
        
        # Calculate average rolling correlation
        rolling_corr = self.returns.rolling(window=window).corr()
        
        # Extract average correlation for each date
        avg_corr_series = []
        dates = []
        
        for date in self.returns.index[window:]:
            try:
                corr_matrix = self.returns.loc[:date].tail(window).corr()
                # Get upper triangle (excluding diagonal)
                upper_triangle = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
                avg_corr = np.mean(upper_triangle)
                avg_corr_series.append(avg_corr)
                dates.append(date)
            except:
                continue
        
        avg_corr = pd.Series(avg_corr_series, index=dates)
        
        # Classify into regimes based on quantiles
        quantiles = [avg_corr.quantile(i / n_regimes) for i in range(n_regimes + 1)]
        
        regimes = pd.Series(index=avg_corr.index, dtype=int)
        regime_names = ['Low', 'Medium', 'High'] if n_regimes == 3 else [f'Regime_{i}' for i in range(n_regimes)]
        
        for i in range(n_regimes):
            mask = (avg_corr >= quantiles[i]) & (avg_corr < quantiles[i + 1])
            regimes[mask] = i
        
        # Statistics
        regime_stats = {}
        for i in range(n_regimes):
            mask = regimes == i
            regime_stats[regime_names[i]] = {
                'count': mask.sum(),
                'percentage': mask.mean() * 100,
                'avg_correlation': avg_corr[mask].mean(),
                'correlation_range': (avg_corr[mask].min(), avg_corr[mask].max())
            }
        
        logger.info("Correlation regimes detected")
        
        return regimes, regime_stats
    
    def detect_volatility_regimes(
        self,
        window: int = 60,
        threshold_std: float = 1.5
    ) -> Tuple[pd.Series, Dict]:
        """
        Detect volatility regimes (low/high volatility periods).
        
        Parameters:
        -----------
        window : int
            Rolling window for volatility calculation
        threshold_std : float
            Standard deviations above mean for high volatility
            
        Returns:
        --------
        Tuple[pd.Series, Dict]
            Regime labels and statistics
        """
        logger.info("Detecting volatility regimes...")
        
        # Calculate rolling volatility
        rolling_vol = self.portfolio_returns.rolling(window=window).std() * np.sqrt(252)
        
        # Determine thresholds
        mean_vol = rolling_vol.mean()
        std_vol = rolling_vol.std()
        high_vol_threshold = mean_vol + threshold_std * std_vol
        
        # Classify regimes
        regimes = pd.Series('Normal', index=rolling_vol.index)
        regimes[rolling_vol < mean_vol] = 'Low Volatility'
        regimes[rolling_vol > high_vol_threshold] = 'High Volatility'
        
        # Statistics
        regime_stats = {
            'Low Volatility': {
                'count': (regimes == 'Low Volatility').sum(),
                'percentage': (regimes == 'Low Volatility').mean() * 100,
                'avg_volatility': rolling_vol[regimes == 'Low Volatility'].mean()
            },
            'Normal': {
                'count': (regimes == 'Normal').sum(),
                'percentage': (regimes == 'Normal').mean() * 100,
                'avg_volatility': rolling_vol[regimes == 'Normal'].mean()
            },
            'High Volatility': {
                'count': (regimes == 'High Volatility').sum(),
                'percentage': (regimes == 'High Volatility').mean() * 100,
                'avg_volatility': rolling_vol[regimes == 'High Volatility'].mean()
            }
        }
        
        logger.info("Volatility regimes detected")
        
        return regimes, regime_stats
    
    # ========================================================================
    # PRINCIPAL COMPONENT ANALYSIS
    # ========================================================================
    
    def pca_risk_decomposition(
        self,
        n_components: Optional[int] = None
    ) -> Dict:
        """
        Perform PCA risk decomposition to identify principal risk factors.
        
        Parameters:
        -----------
        n_components : Optional[int]
            Number of components to extract. If None, use all.
            
        Returns:
        --------
        Dict
            PCA results and factor loadings
        """
        logger.info("Performing PCA risk decomposition...")
        
        # Standardize returns
        scaler = StandardScaler()
        returns_scaled = scaler.fit_transform(self.returns.dropna())
        
        # Fit PCA
        pca = PCA(n_components=n_components)
        pca.fit(returns_scaled)
        
        # Transform returns
        factors = pca.transform(returns_scaled)
        factors_df = pd.DataFrame(
            factors,
            index=self.returns.dropna().index,
            columns=[f'Factor_{i+1}' for i in range(pca.n_components_)]
        )
        
        # Component loadings
        loadings = pd.DataFrame(
            pca.components_.T,
            index=self.returns.columns,
            columns=[f'Factor_{i+1}' for i in range(pca.n_components_)]
        )
        
        # Explained variance
        explained_var = pd.Series(
            pca.explained_variance_ratio_,
            index=[f'Factor_{i+1}' for i in range(pca.n_components_)]
        )
        
        results = {
            'n_components': pca.n_components_,
            'factors': factors_df,
            'loadings': loadings,
            'explained_variance_ratio': explained_var,
            'cumulative_variance_ratio': explained_var.cumsum(),
            'singular_values': pca.singular_values_
        }
        
        logger.info(f"PCA completed: {pca.n_components_} factors extracted")
        logger.info(f"First 3 factors explain {explained_var.head(3).sum():.2%} of variance")
        
        return results
    
    # ========================================================================
    # TAIL RISK MEASURES
    # ========================================================================
    
    def calculate_tail_risk_metrics(
        self,
        threshold_quantile: float = 0.05
    ) -> Dict:
        """
        Calculate comprehensive tail risk metrics.
        
        Parameters:
        -----------
        threshold_quantile : float
            Quantile for tail definition (e.g., 0.05 for bottom 5%)
            
        Returns:
        --------
        Dict
            Tail risk metrics
        """
        logger.info("Calculating tail risk metrics...")
        
        returns = self.portfolio_returns.dropna()
        threshold = np.percentile(returns, threshold_quantile * 100)
        tail_returns = returns[returns <= threshold]
        
        # Tail statistics
        metrics = {
            'threshold': threshold,
            'threshold_quantile': threshold_quantile,
            'tail_observations': len(tail_returns),
            'tail_percentage': len(tail_returns) / len(returns) * 100,
            'tail_mean': tail_returns.mean(),
            'tail_std': tail_returns.std(),
            'tail_min': tail_returns.min(),
            'tail_max': tail_returns.max(),
            'tail_median': tail_returns.median(),
        }
        
        # Tail index (Hill estimator for power law tail)
        if len(tail_returns) > 10:
            sorted_tail = np.sort(np.abs(tail_returns.values))[::-1]
            k = min(int(len(sorted_tail) * 0.5), 100)
            hill_estimator = np.mean(np.log(sorted_tail[:k])) - np.log(sorted_tail[k])
            metrics['hill_estimator'] = hill_estimator
            metrics['tail_index'] = 1 / hill_estimator if hill_estimator > 0 else np.inf
        else:
            metrics['hill_estimator'] = None
            metrics['tail_index'] = None
        
        logger.info("Tail risk metrics calculated")
        
        return metrics
    
    # ========================================================================
    # LIQUIDITY-ADJUSTED VAR
    # ========================================================================
    
    def liquidity_adjusted_var(
        self,
        var: float,
        bid_ask_spreads: Dict[str, float],
        portfolio_weights: Dict[str, float],
        liquidation_horizon: int = 10
    ) -> float:
        """
        Calculate liquidity-adjusted VaR accounting for bid-ask spreads.
        
        Parameters:
        -----------
        var : float
            Standard VaR estimate
        bid_ask_spreads : Dict[str, float]
            Bid-ask spreads for each asset (as percentage)
        portfolio_weights : Dict[str, float]
            Portfolio weights
        liquidation_horizon : int
            Days to liquidate position
            
        Returns:
        --------
        float
            Liquidity-adjusted VaR
        """
        # Calculate weighted average spread
        weighted_spread = sum(
            portfolio_weights[ticker] * bid_ask_spreads.get(ticker, 0)
            for ticker in portfolio_weights.keys()
        )
        
        # Liquidity cost adjustment
        liquidity_cost = weighted_spread / 2 * np.sqrt(liquidation_horizon)
        
        # Adjusted VaR
        lvar = var + liquidity_cost
        
        logger.info(f"Liquidity adjustment: +{liquidity_cost*100:.2f}%")
        
        return lvar


if __name__ == "__main__":
    # Example usage
    from config import ALL_TICKERS, PORTFOLIO_WEIGHTS, DATA_START_DATE, DATA_END_DATE
    from data_loader import load_portfolio_data
    from risk_metrics import RiskMetricsCalculator
    
    # Load data
    _, returns, _ = load_portfolio_data(
        tickers=ALL_TICKERS,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE
    )
    
    # Initialize calculator
    calc = RiskMetricsCalculator(
        returns=returns,
        portfolio_weights=PORTFOLIO_WEIGHTS
    )
    
    # Initialize advanced analytics
    advanced = AdvancedRiskAnalytics(
        returns=returns,
        portfolio_returns=calc.portfolio_returns
    )
    
    # Detect correlation regimes
    regimes, stats = advanced.detect_correlation_regimes()
    print("\nCorrelation Regimes:")
    for regime, regime_stats in stats.items():
        print(f"{regime}: {regime_stats['percentage']:.1f}% of time, "
              f"avg correlation: {regime_stats['avg_correlation']:.3f}")
    
    # PCA decomposition
    pca_results = advanced.pca_risk_decomposition(n_components=5)
    print("\nPCA Explained Variance:")
    print(pca_results['explained_variance_ratio'])
    
    # Tail risk metrics
    tail_metrics = advanced.calculate_tail_risk_metrics()
    print("\nTail Risk Metrics:")
    for key, value in tail_metrics.items():
        if value is not None:
            print(f"{key}: {value}")
