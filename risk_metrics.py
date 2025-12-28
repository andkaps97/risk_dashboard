"""
Multi-Asset Risk Dashboard - Risk Metrics Module
Institutional-grade risk calculations including multiple VaR methodologies
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, Tuple, Optional, List
import logging
from arch import arch_model
from sklearn.covariance import LedoitWolf
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class RiskMetricsCalculator:
    """
    Comprehensive risk metrics calculator implementing multiple VaR methodologies
    and portfolio risk decomposition techniques used at top-tier firms.
    """
    
    def __init__(
        self,
        returns: pd.DataFrame,
        portfolio_weights: Dict[str, float],
        confidence_levels: List[float] = [0.95, 0.99],
        risk_free_rate: float = 0.04
    ):
        """
        Initialize risk metrics calculator.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Historical returns for all assets
        portfolio_weights : Dict[str, float]
            Portfolio weights for each asset
        confidence_levels : List[float]
            Confidence levels for VaR/CVaR calculations
        risk_free_rate : float
            Annual risk-free rate
        """
        self.returns = returns.copy()
        self.weights = pd.Series(portfolio_weights)
        self.confidence_levels = confidence_levels
        self.risk_free_rate = risk_free_rate / 252  # Daily risk-free rate
        
        # Calculate portfolio returns
        self.portfolio_returns = (returns * self.weights).sum(axis=1)
        
        # Store covariance matrix
        self.cov_matrix = returns.cov()
        
        logger.info("RiskMetricsCalculator initialized")
    
    # ========================================================================
    # VALUE AT RISK (VAR) METHODS
    # ========================================================================
    
    def historical_var(
        self,
        confidence_level: float = 0.95,
        window: Optional[int] = None
    ) -> float:
        """
        Calculate Historical Simulation VaR.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95% VaR)
        window : Optional[int]
            Rolling window size. If None, use entire history
            
        Returns:
        --------
        float
            VaR estimate (negative number representing loss)
        """
        if window is not None:
            returns = self.portfolio_returns.tail(window)
        else:
            returns = self.portfolio_returns
        
        var = np.percentile(returns, (1 - confidence_level) * 100)
        
        logger.debug(f"Historical VaR ({confidence_level:.0%}): {var:.4f}")
        
        return var
    
    def parametric_var(
        self,
        confidence_level: float = 0.95,
        window: Optional[int] = None
    ) -> float:
        """
        Calculate Parametric VaR (Variance-Covariance method) assuming normal distribution.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        window : Optional[int]
            Rolling window size
            
        Returns:
        --------
        float
            VaR estimate
        """
        if window is not None:
            returns = self.portfolio_returns.tail(window)
        else:
            returns = self.portfolio_returns
        
        mean = returns.mean()
        std = returns.std()
        
        z_score = stats.norm.ppf(1 - confidence_level)
        var = mean + z_score * std
        
        logger.debug(f"Parametric VaR ({confidence_level:.0%}): {var:.4f}")
        
        return var
    
    def cornish_fisher_var(
        self,
        confidence_level: float = 0.95,
        window: Optional[int] = None
    ) -> float:
        """
        Calculate Modified VaR using Cornish-Fisher expansion.
        Accounts for skewness and kurtosis in return distribution.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        window : Optional[int]
            Rolling window size
            
        Returns:
        --------
        float
            Modified VaR estimate
        """
        if window is not None:
            returns = self.portfolio_returns.tail(window)
        else:
            returns = self.portfolio_returns
        
        mean = returns.mean()
        std = returns.std()
        skew = returns.skew()
        kurt = returns.kurtosis()
        
        # Standard normal quantile
        z = stats.norm.ppf(1 - confidence_level)
        
        # Cornish-Fisher expansion
        z_cf = (z +
                (z**2 - 1) * skew / 6 +
                (z**3 - 3*z) * kurt / 24 -
                (2*z**3 - 5*z) * skew**2 / 36)
        
        var = mean + z_cf * std
        
        logger.debug(f"Cornish-Fisher VaR ({confidence_level:.0%}): {var:.4f}")
        
        return var
    
    def garch_var(
        self,
        confidence_level: float = 0.95,
        p: int = 1,
        q: int = 1
    ) -> float:
        """
        Calculate VaR using GARCH(p,q) model for conditional volatility.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        p : int
            GARCH lag order
        q : int
            ARCH lag order
            
        Returns:
        --------
        float
            GARCH VaR estimate
        """
        try:
            # Ensure we have enough data
            if len(self.portfolio_returns) < 100:
                logger.warning("Insufficient data for GARCH. Using parametric VaR.")
                return self.parametric_var(confidence_level)

            # Fit GARCH model
            model = arch_model(
                self.portfolio_returns.dropna() * 100,  # Scale for numerical stability
                vol='GARCH',
                p=p,
                q=q,
                rescale=False
            )

            res = model.fit(disp='off', show_warning=False, options={'maxiter': 1000})

            # Get conditional volatility forecast
            forecast = res.forecast(horizon=1)
            cond_vol = np.sqrt(forecast.variance.values[-1, 0]) / 100

            # Calculate VaR using forecasted volatility
            z_score = stats.norm.ppf(1 - confidence_level)
            mean_return = self.portfolio_returns.mean()
            var = mean_return + z_score * cond_vol

            logger.debug(f"GARCH({p},{q}) VaR ({confidence_level:.0%}): {var:.4f}")

            return var

        except Exception as e:
            logger.warning(f"GARCH VaR calculation failed: {e}. Using parametric VaR.")
            return self.parametric_var(confidence_level)

    def evt_var(
        self,
        confidence_level: float = 0.95,
        threshold_quantile: float = 0.90
    ) -> float:
        """
        Calculate VaR using Extreme Value Theory (EVT) with Generalized Pareto Distribution.
        Better for estimating tail risk.

        Parameters:
        -----------
        confidence_level : float
            Confidence level
        threshold_quantile : float
            Quantile for threshold selection (e.g., 0.90 uses bottom 10%)

        Returns:
        --------
        float
            EVT VaR estimate
        """
        returns = self.portfolio_returns.dropna()

        # Determine threshold
        threshold = np.percentile(returns, (1 - threshold_quantile) * 100)

        # Extract exceedances
        exceedances = returns[returns < threshold] - threshold

        if len(exceedances) < 10:
            logger.warning("Insufficient tail observations for EVT. Using historical VaR.")
            return self.historical_var(confidence_level)

        try:
            # Fit GPD to exceedances
            shape, loc, scale = stats.genpareto.fit(-exceedances)

            # Calculate VaR
            n = len(returns)
            n_u = len(exceedances)
            prob = (1 - confidence_level)

            var = threshold - scale/shape * ((n/n_u * prob)**(-shape) - 1)

            logger.debug(f"EVT VaR ({confidence_level:.0%}): {var:.4f}")

            return var

        except Exception as e:
            logger.warning(f"EVT VaR calculation failed: {e}. Using historical VaR.")
            return self.historical_var(confidence_level)

    def copula_var(
        self,
        confidence_level: float = 0.95,
        copula_type: str = 'gaussian',
        n_simulations: int = 10000
    ) -> float:
        """
        Calculate VaR using copula-based Monte Carlo simulation.

        Parameters:
        -----------
        confidence_level : float
            Confidence level
        copula_type : str
            'gaussian' or 't' for Student-t copula
        n_simulations : int
            Number of Monte Carlo paths

        Returns:
        --------
        float
            Copula VaR estimate
        """
        returns = self.returns.dropna()

        # Check if we have enough data
        if len(returns) < 50:
            logger.warning("Insufficient data for copula VaR. Using parametric VaR.")
            return self.parametric_var(confidence_level)

        try:
            # Set random seed for reproducibility
            np.random.seed(42)

            # Fit marginal distributions (empirical)
            marginal_cdfs = {}
            for col in returns.columns:
                sorted_returns = np.sort(returns[col].values)
                marginal_cdfs[col] = sorted_returns

            # Estimate correlation matrix for copula
            if copula_type == 'gaussian':
                # Use Spearman correlation for rank correlation
                corr_matrix = returns.corr(method='spearman')

                # Ensure positive definite
                eigenvalues = np.linalg.eigvals(corr_matrix.values)
                if np.any(eigenvalues <= 0):
                    logger.warning("Correlation matrix not positive definite. Using Pearson correlation.")
                    corr_matrix = returns.corr(method='pearson')

                # Generate multivariate normal samples
                mean = np.zeros(len(returns.columns))
                mvn_samples = np.random.multivariate_normal(
                    mean,
                    corr_matrix.values,
                    size=n_simulations
                )

                # Convert to uniform [0,1]
                uniform_samples = stats.norm.cdf(mvn_samples)

            elif copula_type == 't':
                # Student-t copula with estimated degrees of freedom
                df = 5  # Can be estimated from data
                corr_matrix = returns.corr(method='spearman')

                # Ensure positive definite
                eigenvalues = np.linalg.eigvals(corr_matrix.values)
                if np.any(eigenvalues <= 0):
                    logger.warning("Correlation matrix not positive definite. Using Pearson correlation.")
                    corr_matrix = returns.corr(method='pearson')

                # Generate multivariate t samples
                mvt_samples = np.random.multivariate_normal(
                    mean=np.zeros(len(returns.columns)),
                    cov=corr_matrix.values,
                    size=n_simulations
                )
                chi2_samples = np.random.chisquare(df, n_simulations)
                t_samples = mvt_samples / np.sqrt(chi2_samples / df)[:, np.newaxis]

                # Convert to uniform [0,1]
                uniform_samples = stats.t.cdf(t_samples, df)
            else:
                raise ValueError(f"Unknown copula type: {copula_type}")

            # Map uniform samples to marginal distributions
            simulated_returns = np.zeros_like(uniform_samples)
            for i, col in enumerate(returns.columns):
                quantiles = uniform_samples[:, i]
                # Clip quantiles to valid range
                quantiles = np.clip(quantiles, 1e-10, 1 - 1e-10)
                indices = (quantiles * (len(marginal_cdfs[col]) - 1)).astype(int)
                indices = np.clip(indices, 0, len(marginal_cdfs[col]) - 1)
                simulated_returns[:, i] = marginal_cdfs[col][indices]

            # Calculate portfolio returns
            weights_array = np.array([self.weights[col] for col in returns.columns])
            portfolio_simulations = simulated_returns @ weights_array

            # Calculate VaR
            var = np.percentile(portfolio_simulations, (1 - confidence_level) * 100)

            logger.debug(f"{copula_type.capitalize()} Copula VaR ({confidence_level:.0%}): {var:.4f}")

            return var

        except Exception as e:
            logger.warning(f"Copula VaR calculation failed: {e}. Using historical VaR.")
            return self.historical_var(confidence_level)

    # ========================================================================
    # CONDITIONAL VALUE AT RISK (CVAR/EXPECTED SHORTFALL)
    # ========================================================================

    def calculate_cvar(
        self,
        confidence_level: float = 0.95,
        method: str = 'historical'
    ) -> float:
        """
        Calculate Conditional Value at Risk (Expected Shortfall).

        Parameters:
        -----------
        confidence_level : float
            Confidence level
        method : str
            'historical' or 'parametric'

        Returns:
        --------
        float
            CVaR estimate
        """
        if method == 'historical':
            var_threshold = np.percentile(
                self.portfolio_returns,
                (1 - confidence_level) * 100
            )
            cvar = self.portfolio_returns[
                self.portfolio_returns <= var_threshold
            ].mean()

        elif method == 'parametric':
            mean = self.portfolio_returns.mean()
            std = self.portfolio_returns.std()
            z = stats.norm.ppf(1 - confidence_level)

            # CVaR for normal distribution
            cvar = mean - std * stats.norm.pdf(z) / (1 - confidence_level)
        else:
            raise ValueError(f"Unknown method: {method}")

        logger.debug(f"{method.capitalize()} CVaR ({confidence_level:.0%}): {cvar:.4f}")

        return cvar

    # ========================================================================
    # PORTFOLIO RISK DECOMPOSITION
    # ========================================================================

    def marginal_var(
        self,
        confidence_level: float = 0.95,
        method: str = 'parametric'
    ) -> pd.Series:
        """
        Calculate Marginal VaR for each asset.
        Shows impact of small change in asset weight on portfolio VaR.

        Parameters:
        -----------
        confidence_level : float
            Confidence level
        method : str
            VaR calculation method

        Returns:
        --------
        pd.Series
            Marginal VaR for each asset
        """
        if method != 'parametric':
            logger.warning("Only parametric method supported for marginal VaR")
            method = 'parametric'

        # Portfolio statistics
        portfolio_std = np.sqrt(
            self.weights.values @ self.cov_matrix.values @ self.weights.values
        )
        z_score = stats.norm.ppf(1 - confidence_level)

        # Marginal VaR = z * (Covariance with portfolio) / Portfolio std
        cov_with_portfolio = self.cov_matrix @ self.weights
        marginal_var = z_score * cov_with_portfolio / portfolio_std

        return marginal_var

    def component_var(
        self,
        confidence_level: float = 0.95
    ) -> pd.Series:
        """
        Calculate Component VaR (contribution of each asset to portfolio VaR).

        Parameters:
        -----------
        confidence_level : float
            Confidence level

        Returns:
        --------
        pd.Series
            Component VaR for each asset
        """
        marginal = self.marginal_var(confidence_level)
        component = self.weights * marginal

        logger.debug("Component VaR calculated")

        return component

    def percentage_contribution_var(
        self,
        confidence_level: float = 0.95
    ) -> pd.Series:
        """
        Calculate percentage contribution of each asset to portfolio VaR.

        Returns:
        --------
        pd.Series
            Percentage contributions (sum to 100%)
        """
        component = self.component_var(confidence_level)
        portfolio_var = self.parametric_var(confidence_level)

        # Percentage contribution
        pct_contrib = (component / portfolio_var) * 100

        return pct_contrib

    # ========================================================================
    # PERFORMANCE METRICS
    # ========================================================================

    def sharpe_ratio(
        self,
        window: Optional[int] = None,
        annualize: bool = True
    ) -> float:
        """
        Calculate Sharpe ratio.

        Parameters:
        -----------
        window : Optional[int]
            Rolling window. If None, use entire period
        annualize : bool
            Whether to annualize the ratio

        Returns:
        --------
        float or pd.Series
            Sharpe ratio
        """
        if window is not None:
            excess_returns = self.portfolio_returns - self.risk_free_rate
            sharpe = excess_returns.rolling(window=window).mean() / \
                    self.portfolio_returns.rolling(window=window).std()
            if annualize:
                sharpe = sharpe * np.sqrt(252)
        else:
            excess_return = self.portfolio_returns.mean() - self.risk_free_rate
            std = self.portfolio_returns.std()
            sharpe = excess_return / std
            if annualize:
                sharpe = sharpe * np.sqrt(252)

        return sharpe

    def sortino_ratio(
        self,
        target_return: float = 0.0,
        annualize: bool = True
    ) -> float:
        """
        Calculate Sortino ratio (focuses on downside deviation).

        Parameters:
        -----------
        target_return : float
            Minimum acceptable return (MAR)
        annualize : bool
            Whether to annualize

        Returns:
        --------
        float
            Sortino ratio
        """
        excess_return = self.portfolio_returns.mean() - target_return
        downside_returns = self.portfolio_returns[self.portfolio_returns < target_return]
        downside_std = downside_returns.std()

        if downside_std == 0:
            return np.inf if excess_return > 0 else -np.inf

        sortino = excess_return / downside_std

        if annualize:
            sortino = sortino * np.sqrt(252)

        return sortino

    def maximum_drawdown(self) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
        """
        Calculate maximum drawdown and its timing.

        Returns:
        --------
        Tuple[float, pd.Timestamp, pd.Timestamp]
            (max_drawdown, peak_date, trough_date)
        """
        cumulative = (1 + self.portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        max_dd = drawdown.min()
        trough_date = drawdown.idxmin()

        # Find peak before trough
        peak_date = cumulative.loc[:trough_date].idxmax()

        logger.debug(f"Maximum Drawdown: {max_dd:.2%}")

        return max_dd, peak_date, trough_date

    def calmar_ratio(self, annualize: bool = True) -> float:
        """
        Calculate Calmar ratio (return / max drawdown).

        Returns:
        --------
        float
            Calmar ratio
        """
        annual_return = self.portfolio_returns.mean() * 252 if annualize else self.portfolio_returns.mean()
        max_dd, _, _ = self.maximum_drawdown()

        if max_dd == 0:
            return np.inf if annual_return > 0 else -np.inf

        calmar = annual_return / abs(max_dd)

        return calmar

    # ========================================================================
    # COMPREHENSIVE RISK REPORT
    # ========================================================================

    def generate_risk_report(self) -> Dict:
        """
        Generate comprehensive risk report with all metrics.

        Returns:
        --------
        Dict
            Complete risk metrics
        """
        logger.info("Generating comprehensive risk report...")

        report = {
            'var_metrics': {},
            'performance_metrics': {},
            'risk_decomposition': {},
            'portfolio_stats': {}
        }

        # Calculate VaR using all methods
        for confidence in self.confidence_levels:
            conf_str = f"{int(confidence*100)}%"

            report['var_metrics'][conf_str] = {
                'Historical': self.historical_var(confidence),
                'Parametric': self.parametric_var(confidence),
                'Cornish-Fisher': self.cornish_fisher_var(confidence),
                'GARCH': self.garch_var(confidence),
                'EVT': self.evt_var(confidence),
                'Copula-Gaussian': self.copula_var(confidence, 'gaussian'),
                'Copula-t': self.copula_var(confidence, 't'),
                'CVaR-Historical': self.calculate_cvar(confidence, 'historical'),
                'CVaR-Parametric': self.calculate_cvar(confidence, 'parametric'),
            }

        # Performance metrics
        report['performance_metrics'] = {
            'Sharpe Ratio': self.sharpe_ratio(),
            'Sortino Ratio': self.sortino_ratio(),
            'Calmar Ratio': self.calmar_ratio(),
            'Max Drawdown': self.maximum_drawdown()[0],
            'Annualized Return': self.portfolio_returns.mean() * 252,
            'Annualized Volatility': self.portfolio_returns.std() * np.sqrt(252),
        }

        # Risk decomposition
        report['risk_decomposition'] = {
            'Marginal VaR': self.marginal_var().to_dict(),
            'Component VaR': self.component_var().to_dict(),
            'Percentage Contribution': self.percentage_contribution_var().to_dict(),
        }

        # Portfolio statistics
        report['portfolio_stats'] = {
            'Mean Return': self.portfolio_returns.mean(),
            'Std Dev': self.portfolio_returns.std(),
            'Skewness': self.portfolio_returns.skew(),
            'Kurtosis': self.portfolio_returns.kurtosis(),
            'Min Return': self.portfolio_returns.min(),
            'Max Return': self.portfolio_returns.max(),
        }

        logger.info("Risk report generated successfully")

        return report


if __name__ == "__main__":
    # Example usage
    from config import ALL_TICKERS, PORTFOLIO_WEIGHTS, DATA_START_DATE, DATA_END_DATE
    from data_loader import load_portfolio_data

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

    # Generate report
    report = calc.generate_risk_report()

    print("\n=== RISK REPORT ===")
    print("\nVaR Metrics (95%):")
    for method, value in report['var_metrics']['95%'].items():
        print(f"{method:20s}: {value:8.4f} ({value*100:6.2f}%)")

    print("\nPerformance Metrics:")
    for metric, value in report['performance_metrics'].items():
        print(f"{metric:25s}: {value:8.4f}")