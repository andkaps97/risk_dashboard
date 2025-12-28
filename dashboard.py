"""
Multi-Asset Risk Dashboard - Main Streamlit Application
Interactive web-based risk monitoring and analysis platform
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Import custom modules
from config import *
from data_loader import load_portfolio_data
from risk_metrics import RiskMetricsCalculator
from stress_testing import StressTester
from visualizations import RiskVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Multi-Asset Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    h1 {
        color: #1f77b4;
    }
    h2 {
        color: #2ca02c;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_data():
    """Load and cache portfolio data."""
    logger.info("Loading portfolio data...")
    prices, returns, loader = load_portfolio_data(
        tickers=ALL_TICKERS,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE
    )
    return prices, returns, loader


@st.cache_resource
def initialize_calculator(returns, weights):
    """Initialize risk calculator."""
    return RiskMetricsCalculator(
        returns=returns,
        portfolio_weights=weights,
        confidence_levels=VAR_CONFIDENCE_LEVELS,
        risk_free_rate=RISK_FREE_RATE
    )


@st.cache_resource
def initialize_visualizer():
    """Initialize visualizer."""
    return RiskVisualizer(
        figure_width=FIGURE_WIDTH,
        figure_height=FIGURE_HEIGHT,
        color_scheme=COLOR_SCHEME
    )


def main():
    """Main dashboard application."""
    
    # Title and description
    st.title("📊 Multi-Asset Risk Dashboard")
    st.markdown("""
    **Institutional-Grade Portfolio Risk Monitoring System**  
    Real-time risk analytics with advanced VaR methodologies, stress testing, and performance attribution.
    """)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Dashboard Controls")
        
        # Refresh button
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        
        # Date range selector
        st.subheader("📅 Analysis Period")
        
        use_custom_dates = st.checkbox("Custom Date Range", value=False)
        
        if use_custom_dates:
            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input(
                    "Start Date",
                    value=datetime.strptime(DATA_START_DATE, '%Y-%m-%d')
                )
            with col2:
                end_date = st.date_input(
                    "End Date",
                    value=datetime.now()
                )
        else:
            start_date = DATA_START_DATE
            end_date = DATA_END_DATE
        
        st.divider()
        
        # Confidence level selector
        st.subheader("🎯 Risk Parameters")
        confidence_level = st.select_slider(
            "VaR Confidence Level",
            options=[0.90, 0.95, 0.99],
            value=0.95,
            format_func=lambda x: f"{x:.0%}"
        )
        
        # VaR lookback window
        var_window = st.slider(
            "VaR Lookback (days)",
            min_value=60,
            max_value=500,
            value=252,
            step=30
        )
        
        st.divider()
        
        # Display options
        st.subheader("🎨 Display Options")
        show_advanced = st.checkbox("Show Advanced Metrics", value=True)
        show_decomposition = st.checkbox("Show Risk Decomposition", value=True)
        
        st.divider()
        
        st.markdown("---")
        st.caption("Data Source: Yahoo Finance")
        st.caption(f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load data
    try:
        with st.spinner("Loading portfolio data..."):
            prices, returns, loader = load_data()
            calculator = initialize_calculator(returns, PORTFOLIO_WEIGHTS)
            visualizer = initialize_visualizer()
            tester = StressTester(returns, prices, PORTFOLIO_WEIGHTS)
        
        st.success("✅ Data loaded successfully!")
        
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        logger.error(f"Data loading error: {e}")
        return
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview",
        "🎲 Risk Metrics",
        "⚠️ Stress Testing",
        "📊 Performance",
        "🔍 Analysis"
    ])
    
    # ========================================================================
    # TAB 1: OVERVIEW
    # ========================================================================
    with tab1:
        st.header("Portfolio Overview")
        
        # Key metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            portfolio_value = 100  # Normalized
            st.metric(
                "Portfolio Value",
                f"${portfolio_value:,.0f}",
                f"{calculator.portfolio_returns.iloc[-1]*100:.2f}%"
            )
        
        with col2:
            annual_return = calculator.portfolio_returns.mean() * 252 * 100
            st.metric(
                "Annual Return",
                f"{annual_return:.2f}%"
            )
        
        with col3:
            annual_vol = calculator.portfolio_returns.std() * np.sqrt(252) * 100
            st.metric(
                "Annual Volatility",
                f"{annual_vol:.2f}%"
            )
        
        with col4:
            sharpe = calculator.sharpe_ratio()
            st.metric(
                "Sharpe Ratio",
                f"{sharpe:.2f}"
            )
        
        with col5:
            max_dd, _, _ = calculator.maximum_drawdown()
            st.metric(
                "Max Drawdown",
                f"{max_dd*100:.2f}%"
            )
        
        st.divider()
        
        # Portfolio composition and cumulative returns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Portfolio Composition")
            fig = visualizer.plot_portfolio_composition(PORTFOLIO_WEIGHTS)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Cumulative Returns")
            fig = visualizer.plot_cumulative_returns(calculator.portfolio_returns)
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Drawdown and correlation
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Portfolio Drawdown")
            fig = visualizer.plot_drawdown(calculator.portfolio_returns)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Asset Correlation Matrix")
            corr = returns.corr()
            fig = visualizer.plot_correlation_heatmap(corr)
            st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # TAB 2: RISK METRICS
    # ========================================================================
    with tab2:
        st.header("Risk Metrics Analysis")
        
        # Calculate VaR using all methods
        var_methods = {
            'Historical': calculator.historical_var(confidence_level, var_window),
            'Parametric': calculator.parametric_var(confidence_level, var_window),
            'Cornish-Fisher': calculator.cornish_fisher_var(confidence_level, var_window),
            'GARCH': calculator.garch_var(confidence_level),
            'EVT': calculator.evt_var(confidence_level),
            'Copula-Gaussian': calculator.copula_var(confidence_level, 'gaussian'),
            'Copula-t': calculator.copula_var(confidence_level, 't'),
        }
        
        # Display VaR metrics
        st.subheader(f"Value at Risk ({confidence_level:.0%} Confidence)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Historical VaR",
                f"{var_methods['Historical']*100:.2f}%",
                help="Non-parametric VaR from historical distribution"
            )
        
        with col2:
            st.metric(
                "Parametric VaR",
                f"{var_methods['Parametric']*100:.2f}%",
                help="VaR assuming normal distribution"
            )
        
        with col3:
            st.metric(
                "GARCH VaR",
                f"{var_methods['GARCH']*100:.2f}%",
                help="VaR with GARCH volatility modeling"
            )
        
        with col4:
            cvar = calculator.calculate_cvar(confidence_level)
            st.metric(
                "CVaR / ES",
                f"{cvar*100:.2f}%",
                help="Expected Shortfall (tail risk)"
            )
        
        st.divider()
        
        # VaR comparison chart
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("VaR Method Comparison")
            fig = visualizer.plot_var_comparison(var_methods, confidence_level)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Performance Metrics")
            perf_metrics = {
                'Sharpe Ratio': calculator.sharpe_ratio(),
                'Sortino Ratio': calculator.sortino_ratio(),
                'Calmar Ratio': calculator.calmar_ratio(),
            }
            
            metrics_df = pd.DataFrame({
                'Metric': list(perf_metrics.keys()),
                'Value': [f"{v:.3f}" for v in perf_metrics.values()]
            })
            st.dataframe(metrics_df, hide_index=True, use_container_width=True)
        
        if show_decomposition:
            st.divider()
            st.subheader("Risk Decomposition")
            
            component_var = calculator.component_var(confidence_level)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = visualizer.plot_risk_contribution(component_var)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                pct_contrib = calculator.percentage_contribution_var(confidence_level)
                contrib_df = pd.DataFrame({
                    'Asset': pct_contrib.index,
                    'Weight (%)': [PORTFOLIO_WEIGHTS[a]*100 for a in pct_contrib.index],
                    'Risk Contrib (%)': pct_contrib.values
                })
                st.dataframe(contrib_df, hide_index=True, use_container_width=True)
        
        if show_advanced:
            st.divider()
            st.subheader("Advanced Risk Metrics")
            
            stats = {
                'Mean Daily Return': f"{calculator.portfolio_returns.mean():.4f}",
                'Daily Volatility': f"{calculator.portfolio_returns.std():.4f}",
                'Skewness': f"{calculator.portfolio_returns.skew():.4f}",
                'Excess Kurtosis': f"{calculator.portfolio_returns.kurtosis():.4f}",
                'Best Day': f"{calculator.portfolio_returns.max()*100:.2f}%",
                'Worst Day': f"{calculator.portfolio_returns.min()*100:.2f}%",
            }
            
            cols = st.columns(3)
            for i, (key, value) in enumerate(stats.items()):
                cols[i % 3].metric(key, value)
    
    # ========================================================================
    # TAB 3: STRESS TESTING
    # ========================================================================
    with tab3:
        st.header("Stress Testing Analysis")
        
        # Scenario stress tests
        st.subheader("Scenario Analysis")
        
        scenario_results = tester.multiple_scenarios(STRESS_SCENARIOS)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = visualizer.plot_stress_test_scenarios(scenario_results)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(
                scenario_results[['Scenario', 'Portfolio P&L %']],
                hide_index=True,
                use_container_width=True
            )
        
        st.divider()
        
        # Historical stress tests
        st.subheader("Historical Stress Periods")
        
        historical_results = tester.multiple_historical_periods(HISTORICAL_STRESS_PERIODS)
        
        if len(historical_results) > 0:
            st.dataframe(historical_results, hide_index=True, use_container_width=True)
        else:
            st.info("Historical stress period data not available for selected date range")
        
        st.divider()
        
        # Monte Carlo stress test
        st.subheader("Monte Carlo Stress Test")
        
        with st.spinner("Running Monte Carlo simulation..."):
            mc_results, mc_stats = tester.monte_carlo_stress_test(n_scenarios=1000)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = visualizer.plot_monte_carlo_distribution(mc_results, [0.95, 0.99])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Monte Carlo Statistics**")
            mc_stats_df = pd.DataFrame({
                'Metric': ['Mean', 'Median', 'Std Dev', 'VaR 95%', 'VaR 99%', 'CVaR 95%', 'CVaR 99%'],
                'Value (%)': [
                    f"{mc_stats['mean']:.2f}",
                    f"{mc_stats['median']:.2f}",
                    f"{mc_stats['std']:.2f}",
                    f"{mc_stats['var_95']:.2f}",
                    f"{mc_stats['var_99']:.2f}",
                    f"{mc_stats['cvar_95']:.2f}",
                    f"{mc_stats['cvar_99']:.2f}"
                ]
            })
            st.dataframe(mc_stats_df, hide_index=True, use_container_width=True)
        
        st.divider()
        
        # Sensitivity analysis
        st.subheader("Sensitivity Analysis")
        
        selected_asset = st.selectbox(
            "Select Asset for Sensitivity Analysis",
            options=ALL_TICKERS
        )
        
        if selected_asset:
            sens_df = tester.sensitivity_analysis(selected_asset)
            fig = visualizer.plot_sensitivity_analysis(sens_df, selected_asset)
            st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # TAB 4: PERFORMANCE
    # ========================================================================
    with tab4:
        st.header("Performance Analysis")
        
        # Rolling metrics
        st.subheader("Rolling Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Rolling Sharpe Ratio**")
            fig = visualizer.plot_rolling_sharpe(
                calculator.portfolio_returns,
                window=252,
                risk_free_rate=RISK_FREE_RATE
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Rolling Volatility (Annualized)**")
            rolling_vol = calculator.portfolio_returns.rolling(60).std() * np.sqrt(252) * 100
            
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol.values,
                mode='lines',
                name='60-Day Vol',
                line=dict(color='#e74c3c', width=2)
            ))
            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Volatility (%)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Asset-level performance
        st.subheader("Asset-Level Performance")
        
        asset_stats = []
        for ticker in ALL_TICKERS:
            ret = returns[ticker]
            asset_stats.append({
                'Asset': ticker,
                'Weight': f"{PORTFOLIO_WEIGHTS[ticker]*100:.1f}%",
                'Ann. Return': f"{ret.mean()*252*100:.2f}%",
                'Ann. Vol': f"{ret.std()*np.sqrt(252)*100:.2f}%",
                'Sharpe': f"{(ret.mean()*252)/(ret.std()*np.sqrt(252)):.2f}",
                'Max DD': f"{((1+ret).cumprod() / (1+ret).cumprod().expanding().max() - 1).min()*100:.2f}%"
            })
        
        asset_stats_df = pd.DataFrame(asset_stats)
        st.dataframe(asset_stats_df, hide_index=True, use_container_width=True)
        
        st.divider()
        
        # Individual asset cumulative returns
        st.subheader("Individual Asset Cumulative Returns")
        fig = visualizer.plot_cumulative_returns(returns)
        st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # TAB 5: ANALYSIS
    # ========================================================================
    with tab5:
        st.header("Detailed Analysis")
        
        # Correlation analysis
        st.subheader("Correlation Analysis")
        
        col1, col2 = st.columns(2)
        
        asset1 = col1.selectbox("Select First Asset", ALL_TICKERS, index=0)
        asset2 = col2.selectbox("Select Second Asset", ALL_TICKERS, index=1)
        
        if asset1 != asset2:
            fig = visualizer.plot_rolling_correlation(returns, asset1, asset2, window=126)
            st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Data quality report
        st.subheader("Data Quality Report")
        
        quality_report = loader.get_data_quality_report()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Data Summary**")
            summary_df = pd.DataFrame({
                'Metric': ['Start Date', 'End Date', 'Observations', 'Assets'],
                'Value': [
                    str(quality_report['metadata']['data_start'].date()),
                    str(quality_report['metadata']['data_end'].date()),
                    quality_report['metadata']['n_observations'],
                    len(ALL_TICKERS)
                ]
            })
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
        
        with col2:
            st.markdown("**Data Quality**")
            quality_df = pd.DataFrame({
                'Asset': list(quality_report['data_quality'].keys()),
                'Missing (%)': [
                    f"{v['missing_pct']*100:.2f}%" 
                    for v in quality_report['data_quality'].values()
                ],
                'Zero Returns': [
                    v['zero_returns'] 
                    for v in quality_report['data_quality'].values()
                ]
            })
            st.dataframe(quality_df, hide_index=True, use_container_width=True)
        
        st.divider()
        
        # Export functionality
        st.subheader("Export Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📥 Download Returns (CSV)"):
                csv = returns.to_csv()
                st.download_button(
                    "Download",
                    csv,
                    "portfolio_returns.csv",
                    "text/csv"
                )
        
        with col2:
            if st.button("📥 Download Risk Report (CSV)"):
                risk_report = calculator.generate_risk_report()
                # Create summary DataFrame
                summary_data = []
                for conf in VAR_CONFIDENCE_LEVELS:
                    conf_str = f"{int(conf*100)}%"
                    for method, value in risk_report['var_metrics'][conf_str].items():
                        summary_data.append({
                            'Confidence': conf_str,
                            'Method': method,
                            'Value': value
                        })
                summary_df = pd.DataFrame(summary_data)
                csv = summary_df.to_csv(index=False)
                st.download_button(
                    "Download",
                    csv,
                    "risk_report.csv",
                    "text/csv"
                )
        
        with col3:
            if st.button("📥 Download Stress Test (CSV)"):
                csv = scenario_results.to_csv(index=False)
                st.download_button(
                    "Download",
                    csv,
                    "stress_test_results.csv",
                    "text/csv"
                )


if __name__ == "__main__":
    main()
