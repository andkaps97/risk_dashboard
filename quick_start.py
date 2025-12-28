#!/usr/bin/env python3
"""
Quick Start Script for Multi-Asset Risk Dashboard
Demonstrates basic usage and generates sample reports
"""

import pandas as pd
import numpy as np
from datetime import datetime

# Import modules
from config import ALL_TICKERS, PORTFOLIO_WEIGHTS, DATA_START_DATE, DATA_END_DATE, STRESS_SCENARIOS
from data_loader import load_portfolio_data
from risk_metrics import RiskMetricsCalculator
from stress_testing import StressTester
from visualizations import RiskVisualizer

print("=" * 80)
print("MULTI-ASSET RISK DASHBOARD - QUICK START")
print("=" * 80)
print()

# ============================================================================
# STEP 1: Load Data
# ============================================================================
print("Step 1: Loading portfolio data...")
print(f"  Tickers: {', '.join(ALL_TICKERS)}")
print(f"  Date range: {DATA_START_DATE} to {DATA_END_DATE}")
print()

try:
    prices, returns, loader = load_portfolio_data(
        tickers=ALL_TICKERS,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE
    )
    print(f"✓ Data loaded successfully: {len(prices)} observations")
    print()
except Exception as e:
    print(f"✗ Error loading data: {e}")
    print("  Please check your internet connection and try again.")
    exit(1)

# ============================================================================
# STEP 2: Calculate Risk Metrics
# ============================================================================
print("Step 2: Calculating risk metrics...")
print()

calculator = RiskMetricsCalculator(
    returns=returns,
    portfolio_weights=PORTFOLIO_WEIGHTS,
    confidence_levels=[0.95, 0.99]
)

# Portfolio statistics
print("Portfolio Statistics:")
print("-" * 40)
print(f"  Mean Daily Return:     {calculator.portfolio_returns.mean():.4f}")
print(f"  Daily Volatility:      {calculator.portfolio_returns.std():.4f}")
print(f"  Annualized Return:     {calculator.portfolio_returns.mean() * 252 * 100:.2f}%")
print(f"  Annualized Volatility: {calculator.portfolio_returns.std() * np.sqrt(252) * 100:.2f}%")
print(f"  Sharpe Ratio:          {calculator.sharpe_ratio():.3f}")
print(f"  Sortino Ratio:         {calculator.sortino_ratio():.3f}")
print(f"  Calmar Ratio:          {calculator.calmar_ratio():.3f}")
print()

# VaR estimates
print("Value at Risk (95% Confidence):")
print("-" * 40)
var_methods = {
    'Historical':       calculator.historical_var(0.95),
    'Parametric':       calculator.parametric_var(0.95),
    'Cornish-Fisher':   calculator.cornish_fisher_var(0.95),
    'GARCH':            calculator.garch_var(0.95),
    'EVT':              calculator.evt_var(0.95),
    'Copula-Gaussian':  calculator.copula_var(0.95, 'gaussian'),
}

for method, var in var_methods.items():
    print(f"  {method:18s}: {var*100:6.2f}%  (${var*100:.2f} per $100)")

print()
print(f"  Expected Shortfall:   {calculator.calculate_cvar(0.95)*100:6.2f}%")
print()

# Maximum Drawdown
max_dd, peak_date, trough_date = calculator.maximum_drawdown()
print("Maximum Drawdown:")
print("-" * 40)
print(f"  Max Drawdown:          {max_dd*100:.2f}%")
print(f"  Peak Date:             {peak_date.date()}")
print(f"  Trough Date:           {trough_date.date()}")
print(f"  Duration:              {(trough_date - peak_date).days} days")
print()

# Risk Decomposition
print("Risk Decomposition (Component VaR):")
print("-" * 40)
component_var = calculator.component_var(0.95)
pct_contrib = calculator.percentage_contribution_var(0.95)

for ticker in component_var.index:
    print(f"  {ticker:6s}: {pct_contrib[ticker]:6.1f}% contribution  "
          f"(weight: {PORTFOLIO_WEIGHTS[ticker]*100:.1f}%)")
print()

# ============================================================================
# STEP 3: Stress Testing
# ============================================================================
print("Step 3: Running stress tests...")
print()

tester = StressTester(
    returns=returns,
    prices=prices,
    portfolio_weights=PORTFOLIO_WEIGHTS
)

# Scenario stress tests
print("Stress Test Scenarios:")
print("-" * 60)
scenario_results = tester.multiple_scenarios(STRESS_SCENARIOS)

for _, row in scenario_results.iterrows():
    print(f"  {row['Scenario']:25s}: {row['Portfolio P&L %']:6.2f}%")
print()

# Monte Carlo stress test
print("Monte Carlo Stress Test (1,000 scenarios):")
print("-" * 40)
mc_results, mc_stats = tester.monte_carlo_stress_test(n_scenarios=1000)

print(f"  Mean P&L:              {mc_stats['mean']:6.2f}%")
print(f"  Std Dev:               {mc_stats['std']:6.2f}%")
print(f"  VaR 95%:               {mc_stats['var_95']:6.2f}%")
print(f"  CVaR 95%:              {mc_stats['cvar_95']:6.2f}%")
print(f"  Worst Case:            {mc_stats['min']:6.2f}%")
print(f"  Best Case:             {mc_stats['max']:6.2f}%")
print()

# ============================================================================
# STEP 4: Generate Visualizations
# ============================================================================
print("Step 4: Generating visualizations...")
print()

visualizer = RiskVisualizer()

# Create and save key charts
print("  Creating correlation heatmap...")
corr = returns.corr()
fig = visualizer.plot_correlation_heatmap(corr)
# fig.write_html("correlation_heatmap.html")

print("  Creating drawdown chart...")
fig = visualizer.plot_drawdown(calculator.portfolio_returns)
# fig.write_html("portfolio_drawdown.html")

print("  Creating VaR comparison...")
fig = visualizer.plot_var_comparison(var_methods)
# fig.write_html("var_comparison.html")

print("  Creating stress test visualization...")
fig = visualizer.plot_stress_test_scenarios(scenario_results)
# fig.write_html("stress_test_scenarios.html")

print()
print("✓ Visualizations created (available in dashboard)")
print()

# ============================================================================
# STEP 5: Export Results
# ============================================================================
print("Step 5: Exporting results...")
print()

# Generate comprehensive risk report
risk_report = calculator.generate_risk_report()

# Save risk metrics
var_df = []
for conf in [0.95, 0.99]:
    conf_str = f"{int(conf*100)}%"
    for method, value in risk_report['var_metrics'][conf_str].items():
        var_df.append({
            'Confidence': conf_str,
            'Method': method,
            'Value (%)': value * 100
        })

var_results = pd.DataFrame(var_df)

# Save to CSV
try:
    var_results.to_csv('risk_metrics_summary.csv', index=False)
    scenario_results.to_csv('stress_test_summary.csv', index=False)
    returns.to_csv('portfolio_returns.csv')
    
    print("✓ Results exported:")
    print("    - risk_metrics_summary.csv")
    print("    - stress_test_summary.csv")
    print("    - portfolio_returns.csv")
except Exception as e:
    print(f"  Note: Could not save CSV files: {e}")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 80)
print("QUICK START COMPLETE!")
print("=" * 80)
print()
print("Next Steps:")
print("  1. Review the results above")
print("  2. Launch the interactive dashboard:")
print("     $ streamlit run dashboard.py")
print()
print("  3. Explore the five main tabs:")
print("     - Overview: Portfolio composition and performance")
print("     - Risk Metrics: Comprehensive VaR analysis")
print("     - Stress Testing: Scenario and historical analysis")
print("     - Performance: Rolling metrics and attribution")
print("     - Analysis: Detailed correlation and data quality")
print()
print("For detailed documentation, see README.md")
print("=" * 80)
