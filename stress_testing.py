"""
Multi-Asset Risk Dashboard - Stress Testing Module
Implements multiple stress scenarios and historical stress period analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class StressTester:
    """
    Comprehensive stress testing framework for portfolio risk analysis.
    Implements scenario analysis and historical stress testing.
    """

    def __init__(
            self,
            returns: pd.DataFrame,
            prices: pd.DataFrame,
            portfolio_weights: Dict[str, float]
    ):
        """
        Initialize stress tester.

        Parameters:
        -----------
        returns : pd.DataFrame
            Historical returns
        prices : pd.DataFrame
            Historical prices
        portfolio_weights : Dict[str, float]
            Portfolio weights
        """
        self.returns = returns
        self.prices = prices
        self.weights = pd.Series(portfolio_weights)

        # Calculate current portfolio value (normalized to 100)
        self.current_portfolio_value = 100.0

        logger.info("StressTester initialized")

    def apply_scenario(
            self,
            scenario_name: str,
            shocks: Dict[str, float]
    ) -> Dict:
        """
        Apply a stress scenario and calculate impact.

        Parameters:
        -----------
        scenario_name : str
            Name of the scenario
        shocks : Dict[str, float]
            Price shocks for each asset (as decimal, e.g., -0.20 for -20%)

        Returns:
        --------
        Dict
            Stress test results
        """
        logger.info(f"Applying stress scenario: {scenario_name}")

        results = {
            'scenario_name': scenario_name,
            'shocks': shocks,
            'asset_impacts': {},
            'portfolio_impact': {}
        }

        # Calculate impact on each asset
        total_portfolio_pnl = 0.0

        for ticker in self.weights.index:
            shock = shocks.get(ticker, 0.0)
            asset_weight = self.weights[ticker]

            # Current position value
            position_value = self.current_portfolio_value * asset_weight

            # P&L from shock
            pnl = position_value * shock
            pnl_pct = shock

            # Stressed value
            stressed_value = position_value * (1 + shock)

            results['asset_impacts'][ticker] = {
                'shock': shock,
                'position_value': position_value,
                'pnl': pnl,
                'pnl_pct': pnl_pct,
                'stressed_value': stressed_value
            }

            total_portfolio_pnl += pnl

        # Portfolio level results
        total_portfolio_pnl_pct = total_portfolio_pnl / self.current_portfolio_value
        stressed_portfolio_value = self.current_portfolio_value + total_portfolio_pnl

        results['portfolio_impact'] = {
            'initial_value': self.current_portfolio_value,
            'pnl': total_portfolio_pnl,
            'pnl_pct': total_portfolio_pnl_pct,
            'stressed_value': stressed_portfolio_value,
            'return_pct': total_portfolio_pnl_pct * 100
        }

        logger.info(f"Scenario '{scenario_name}' impact: {total_portfolio_pnl_pct:.2%}")

        return results

    def multiple_scenarios(
            self,
            scenarios: Dict[str, Dict]
    ) -> pd.DataFrame:
        """
        Run multiple stress scenarios.

        Parameters:
        -----------
        scenarios : Dict[str, Dict]
            Dictionary of scenarios with shocks

        Returns:
        --------
        pd.DataFrame
            Summary of all scenario results
        """
        logger.info(f"Running {len(scenarios)} stress scenarios...")

        results_list = []

        for scenario_name, scenario_data in scenarios.items():
            shocks = scenario_data.get('shocks', {})
            result = self.apply_scenario(scenario_name, shocks)

            results_list.append({
                'Scenario': scenario_name,
                'Description': scenario_data.get('description', ''),
                'Portfolio P&L': result['portfolio_impact']['pnl'],
                'Portfolio P&L %': result['portfolio_impact']['pnl_pct'],
                'Stressed Value': result['portfolio_impact']['stressed_value']
            })

        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('Portfolio P&L')

        logger.info("Multiple scenarios completed")

        return results_df

    def historical_stress_test(
            self,
            start_date: str,
            end_date: str,
            period_name: str = "Stress Period"
    ) -> Dict:
        """
        Test portfolio performance during historical stress periods.

        Parameters:
        -----------
        start_date : str
            Start date of stress period
        end_date : str
            End date of stress period
        period_name : str
            Name of the stress period

        Returns:
        --------
        Dict
            Historical stress test results
        """
        logger.info(f"Running historical stress test: {period_name}")

        # Filter returns for the stress period
        mask = (self.returns.index >= start_date) & (self.returns.index <= end_date)
        period_returns = self.returns[mask]

        if len(period_returns) == 0:
            logger.warning(f"No data available for period {start_date} to {end_date}")
            return None

        # Calculate cumulative returns for each asset
        asset_cumulative_returns = (1 + period_returns).prod() - 1

        # Calculate portfolio return
        portfolio_return = (asset_cumulative_returns * self.weights).sum()

        # Calculate statistics
        portfolio_period_returns = (period_returns * self.weights).sum(axis=1)

        results = {
            'period_name': period_name,
            'start_date': start_date,
            'end_date': end_date,
            'duration_days': len(period_returns),
            'portfolio_return': portfolio_return,
            'portfolio_volatility': portfolio_period_returns.std() * np.sqrt(252),
            'max_drawdown': self._calculate_drawdown(portfolio_period_returns),
            'worst_day': portfolio_period_returns.min(),
            'best_day': portfolio_period_returns.max(),
            'negative_days': (portfolio_period_returns < 0).sum(),
            'positive_days': (portfolio_period_returns > 0).sum(),
            'asset_returns': asset_cumulative_returns.to_dict()
        }

        logger.info(f"Historical stress test completed: {portfolio_return:.2%} return")

        return results

    def _calculate_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown for a return series."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    def multiple_historical_periods(
            self,
            periods: Dict[str, Tuple[str, str]]
    ) -> pd.DataFrame:
        """
        Test portfolio against multiple historical stress periods.

        Parameters:
        -----------
        periods : Dict[str, Tuple[str, str]]
            Dictionary mapping period names to (start_date, end_date) tuples

        Returns:
        --------
        pd.DataFrame
            Summary of historical stress tests
        """
        logger.info(f"Running historical stress tests for {len(periods)} periods...")

        results_list = []

        for period_name, (start_date, end_date) in periods.items():
            result = self.historical_stress_test(start_date, end_date, period_name)

            if result is not None:
                results_list.append({
                    'Period': period_name,
                    'Start': start_date,
                    'End': end_date,
                    'Duration (days)': result['duration_days'],
                    'Portfolio Return': result['portfolio_return'],
                    'Volatility': result['portfolio_volatility'],
                    'Max Drawdown': result['max_drawdown'],
                    'Worst Day': result['worst_day'],
                    'Negative Days': result['negative_days']
                })

        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('Portfolio Return')

        logger.info("Historical stress tests completed")

        return results_df

    def sensitivity_analysis(
            self,
            ticker: str,
            shock_range: np.ndarray = np.linspace(-0.30, 0.30, 61)
    ) -> pd.DataFrame:
        """
        Perform sensitivity analysis for a single asset.

        Parameters:
        -----------
        ticker : str
            Asset ticker
        shock_range : np.ndarray
            Range of shocks to test

        Returns:
        --------
        pd.DataFrame
            Sensitivity analysis results
        """
        logger.info(f"Running sensitivity analysis for {ticker}")

        results = []

        for shock in shock_range:
            # Create scenario with single asset shock
            shocks = {t: 0.0 for t in self.weights.index}
            shocks[ticker] = shock

            result = self.apply_scenario(f"{ticker}_shock_{shock:.2f}", shocks)

            results.append({
                'Shock': shock,
                'Shock %': shock * 100,
                'Portfolio P&L': result['portfolio_impact']['pnl'],
                'Portfolio P&L %': result['portfolio_impact']['pnl_pct'] * 100
            })

        results_df = pd.DataFrame(results)

        logger.info(f"Sensitivity analysis completed for {ticker}")

        return results_df

    def correlation_stress_test(
            self,
            correlation_shock: float = 0.5
    ) -> Dict:
        """
        Test impact of correlation shock (all assets become more correlated).

        Parameters:
        -----------
        correlation_shock : float
            New correlation level (e.g., 0.5 means all correlations become 0.5)

        Returns:
        --------
        Dict
            Results of correlation stress test
        """
        logger.info(f"Running correlation stress test (target correlation: {correlation_shock})")

        # Calculate current correlation matrix
        current_corr = self.returns.corr()

        # Create stressed correlation matrix
        stressed_corr = current_corr.copy()

        # Replace off-diagonal elements
        for i in range(len(stressed_corr)):
            for j in range(len(stressed_corr)):
                if i != j:
                    stressed_corr.iloc[i, j] = correlation_shock

        # Calculate current and stressed portfolio variance
        std_devs = self.returns.std()
        current_cov = np.diag(std_devs) @ current_corr @ np.diag(std_devs)
        stressed_cov = np.diag(std_devs) @ stressed_corr @ np.diag(std_devs)

        current_portfolio_var = self.weights.values @ current_cov @ self.weights.values
        stressed_portfolio_var = self.weights.values @ stressed_cov @ self.weights.values

        current_portfolio_vol = np.sqrt(current_portfolio_var) * np.sqrt(252)
        stressed_portfolio_vol = np.sqrt(stressed_portfolio_var) * np.sqrt(252)

        vol_change = stressed_portfolio_vol - current_portfolio_vol
        vol_change_pct = (vol_change / current_portfolio_vol) * 100

        results = {
            'target_correlation': correlation_shock,
            'current_portfolio_volatility': current_portfolio_vol,
            'stressed_portfolio_volatility': stressed_portfolio_vol,
            'volatility_change': vol_change,
            'volatility_change_pct': vol_change_pct,
            'current_avg_correlation': current_corr.values[np.triu_indices_from(current_corr.values, k=1)].mean(),
            'stressed_avg_correlation': correlation_shock
        }

        logger.info(f"Correlation stress test completed: {vol_change_pct:+.2f}% vol change")

        return results

    def monte_carlo_stress_test(
            self,
            n_scenarios: int = 1000,
            shock_std: float = 0.15,
            seed: Optional[int] = 42
    ) -> pd.DataFrame:
        """
        Generate random stress scenarios using Monte Carlo simulation.

        Parameters:
        -----------
        n_scenarios : int
            Number of random scenarios to generate
        shock_std : float
            Standard deviation of random shocks
        seed : Optional[int]
            Random seed for reproducibility

        Returns:
        --------
        pd.DataFrame
            Distribution of portfolio outcomes
        """
        logger.info(f"Running Monte Carlo stress test ({n_scenarios} scenarios)...")

        if seed is not None:
            np.random.seed(seed)

        results = []

        # Get current correlation structure
        corr_matrix = self.returns.corr()

        for i in range(n_scenarios):
            # Generate correlated random shocks
            normal_shocks = np.random.multivariate_normal(
                mean=np.zeros(len(self.weights)),
                cov=corr_matrix.values,
                size=1
            )[0]

            # Scale by shock_std
            shocks_dict = {
                ticker: normal_shocks[j] * shock_std
                for j, ticker in enumerate(self.weights.index)
            }

            # Apply scenario
            result = self.apply_scenario(f"MC_Scenario_{i + 1}", shocks_dict)

            results.append({
                'Scenario': i + 1,
                'Portfolio P&L %': result['portfolio_impact']['pnl_pct'] * 100
            })

        results_df = pd.DataFrame(results)

        # Calculate statistics
        pnl_values = results_df['Portfolio P&L %'].values

        stats = {
            'mean': np.mean(pnl_values),
            'median': np.median(pnl_values),
            'std': np.std(pnl_values),
            'min': np.min(pnl_values),
            'max': np.max(pnl_values),
            'var_95': np.percentile(pnl_values, 5),
            'var_99': np.percentile(pnl_values, 1),
            'cvar_95': pnl_values[pnl_values <= np.percentile(pnl_values, 5)].mean(),
            'cvar_99': pnl_values[pnl_values <= np.percentile(pnl_values, 1)].mean()
        }

        logger.info(f"Monte Carlo stress test completed")
        logger.info(f"VaR (95%): {stats['var_95']:.2f}%, CVaR (95%): {stats['cvar_95']:.2f}%")

        return results_df, stats

    def reverse_stress_test(
            self,
            target_loss_pct: float = -0.15
    ) -> List[Dict]:
        """
        Identify scenarios that would lead to a specific loss level.

        Parameters:
        -----------
        target_loss_pct : float
            Target loss level (e.g., -0.15 for -15% loss)

        Returns:
        --------
        List[Dict]
            Possible scenarios leading to target loss
        """
        logger.info(f"Running reverse stress test (target loss: {target_loss_pct:.1%})...")

        scenarios = []

        # Scenario 1: Proportional shocks
        for ticker in self.weights.index:
            required_shock = target_loss_pct / self.weights[ticker]

            if abs(required_shock) <= 1.0:  # Realistic shock
                shocks = {t: 0.0 for t in self.weights.index}
                shocks[ticker] = required_shock

                scenarios.append({
                    'description': f'100% loss from {ticker}',
                    'shocks': shocks,
                    'feasibility': 'Low' if abs(required_shock) > 0.5 else 'Medium'
                })

        # Scenario 2: All assets down equally
        equal_shock = target_loss_pct
        scenarios.append({
            'description': 'All assets down equally',
            'shocks': {ticker: equal_shock for ticker in self.weights.index},
            'feasibility': 'Medium' if abs(equal_shock) < 0.30 else 'Low'
        })

        # Scenario 3: Risk assets down, safe assets stable
        risk_tickers = []
        safe_tickers = []

        for ticker in self.weights.index:
            vol = self.returns[ticker].std() * np.sqrt(252)
            if vol > 0.15:  # High volatility
                risk_tickers.append(ticker)
            else:
                safe_tickers.append(ticker)

        if risk_tickers:
            risk_weight = sum(self.weights[t] for t in risk_tickers)
            risk_shock = target_loss_pct / risk_weight if risk_weight > 0 else 0

            shocks = {ticker: risk_shock if ticker in risk_tickers else 0.0
                      for ticker in self.weights.index}

            scenarios.append({
                'description': 'Risk assets down, safe assets stable',
                'shocks': shocks,
                'feasibility': 'High' if abs(risk_shock) < 0.25 else 'Medium'
            })

        logger.info(f"Identified {len(scenarios)} reverse stress scenarios")

        return scenarios

    def generate_stress_test_report(
            self,
            scenario_shocks: Dict[str, Dict],
            historical_periods: Dict[str, Tuple[str, str]]
    ) -> Dict:
        """
        Generate comprehensive stress test report.

        Parameters:
        -----------
        scenario_shocks : Dict[str, Dict]
            Dictionary of stress scenarios
        historical_periods : Dict[str, Tuple[str, str]]
            Historical stress periods

        Returns:
        --------
        Dict
            Complete stress test report
        """
        logger.info("Generating comprehensive stress test report...")

        report = {
            'scenario_analysis': {},
            'historical_analysis': {},
            'sensitivity_analysis': {},
            'monte_carlo_analysis': {}
        }

        # Scenario analysis
        report['scenario_analysis']['summary'] = self.multiple_scenarios(scenario_shocks)
        report['scenario_analysis']['details'] = {
            name: self.apply_scenario(name, data['shocks'])
            for name, data in scenario_shocks.items()
        }

        # Historical analysis
        report['historical_analysis']['summary'] = self.multiple_historical_periods(historical_periods)

        # Sensitivity analysis for each asset
        report['sensitivity_analysis'] = {}
        for ticker in list(self.weights.index)[:3]:  # Top 3 assets by weight
            report['sensitivity_analysis'][ticker] = self.sensitivity_analysis(ticker)

        # Monte Carlo analysis
        mc_results, mc_stats = self.monte_carlo_stress_test(n_scenarios=1000)
        report['monte_carlo_analysis']['distribution'] = mc_results
        report['monte_carlo_analysis']['statistics'] = mc_stats

        logger.info("Stress test report generated successfully")

        return report


if __name__ == "__main__":
    # Example usage
    from config import (
        ALL_TICKERS, PORTFOLIO_WEIGHTS, DATA_START_DATE, DATA_END_DATE,
        STRESS_SCENARIOS, HISTORICAL_STRESS_PERIODS
    )
    from data_loader import load_portfolio_data

    # Load data
    prices, returns, _ = load_portfolio_data(
        tickers=ALL_TICKERS,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE
    )

    # Initialize stress tester
    tester = StressTester(
        returns=returns,
        prices=prices,
        portfolio_weights=PORTFOLIO_WEIGHTS
    )

    # Run scenario analysis
    scenario_results = tester.multiple_scenarios(STRESS_SCENARIOS)
    print("\n=== STRESS TEST SCENARIOS ===")
    print(scenario_results.to_string(index=False))

    # Run Monte Carlo stress test
    mc_results, mc_stats = tester.monte_carlo_stress_test(n_scenarios=1000)
    print("\n=== MONTE CARLO STRESS TEST ===")
    for key, value in mc_stats.items():
        print(f"{key:15s}: {value:8.2f}%")