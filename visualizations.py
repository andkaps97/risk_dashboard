"""
Multi-Asset Risk Dashboard - Visualization Module
Interactive and publication-quality visualizations for risk analysis
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class RiskVisualizer:
    """
    Comprehensive visualization suite for risk analysis with institutional-grade charts.
    """
    
    def __init__(
        self,
        figure_width: int = 1200,
        figure_height: int = 600,
        color_scheme: Optional[Dict[str, str]] = None
    ):
        """
        Initialize visualizer.
        
        Parameters:
        -----------
        figure_width : int
            Default figure width
        figure_height : int
            Default figure height
        color_scheme : Optional[Dict[str, str]]
            Color scheme for plots
        """
        self.width = figure_width
        self.height = figure_height
        
        self.colors = color_scheme or {
            'positive': '#2ecc71',
            'negative': '#e74c3c',
            'neutral': '#3498db',
            'warning': '#f39c12',
            'background': '#ecf0f1'
        }
        
        logger.info("RiskVisualizer initialized")
    
    def plot_correlation_heatmap(
        self,
        correlation_matrix: pd.DataFrame,
        title: str = "Asset Correlation Matrix"
    ) -> go.Figure:
        """
        Create interactive correlation heatmap.
        
        Parameters:
        -----------
        correlation_matrix : pd.DataFrame
            Correlation matrix
        title : str
            Plot title
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale='RdBu',
            zmid=0,
            text=correlation_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title=title,
            width=self.width,
            height=self.height,
            xaxis_title="",
            yaxis_title="",
            font=dict(size=12)
        )
        
        return fig
    
    def plot_rolling_correlation(
        self,
        returns: pd.DataFrame,
        asset1: str,
        asset2: str,
        window: int = 126
    ) -> go.Figure:
        """
        Plot rolling correlation between two assets.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Returns data
        asset1, asset2 : str
            Asset tickers
        window : int
            Rolling window size
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        rolling_corr = returns[asset1].rolling(window=window).corr(returns[asset2])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=rolling_corr.index,
            y=rolling_corr.values,
            mode='lines',
            name=f'{asset1} vs {asset2}',
            line=dict(color=self.colors['neutral'], width=2)
        ))
        
        # Add mean line
        fig.add_hline(
            y=rolling_corr.mean(),
            line_dash="dash",
            line_color=self.colors['warning'],
            annotation_text=f"Mean: {rolling_corr.mean():.2f}"
        )
        
        fig.update_layout(
            title=f"Rolling {window}-Day Correlation: {asset1} vs {asset2}",
            xaxis_title="Date",
            yaxis_title="Correlation",
            width=self.width,
            height=self.height,
            hovermode='x unified'
        )
        
        return fig
    
    def plot_drawdown(
        self,
        returns: pd.Series,
        title: str = "Portfolio Drawdown"
    ) -> go.Figure:
        """
        Plot drawdown chart.
        
        Parameters:
        -----------
        returns : pd.Series
            Portfolio returns
        title : str
            Plot title
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        fig = go.Figure()
        
        # Drawdown area
        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100,
            mode='lines',
            name='Drawdown',
            fill='tozeroy',
            line=dict(color=self.colors['negative'], width=1),
            fillcolor='rgba(231, 76, 60, 0.3)'
        ))
        
        # Mark maximum drawdown
        max_dd_idx = drawdown.idxmin()
        max_dd_val = drawdown.min()
        
        fig.add_trace(go.Scatter(
            x=[max_dd_idx],
            y=[max_dd_val * 100],
            mode='markers+text',
            name='Max Drawdown',
            marker=dict(color=self.colors['negative'], size=12, symbol='x'),
            text=[f'Max DD: {max_dd_val:.2%}'],
            textposition='bottom center'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            width=self.width,
            height=self.height,
            hovermode='x unified',
            showlegend=True
        )
        
        return fig
    
    def plot_var_comparison(
        self,
        var_estimates: Dict[str, float],
        confidence_level: float = 0.95
    ) -> go.Figure:
        """
        Compare VaR estimates from different methods.
        
        Parameters:
        -----------
        var_estimates : Dict[str, float]
            Dictionary of VaR estimates by method
        confidence_level : float
            Confidence level
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        methods = list(var_estimates.keys())
        values = [var_estimates[m] * 100 for m in methods]
        
        # Color bars based on magnitude
        colors = [self.colors['negative'] if v < 0 else self.colors['positive'] for v in values]
        
        fig = go.Figure(data=[
            go.Bar(
                x=methods,
                y=values,
                marker_color=colors,
                text=[f'{v:.2f}%' for v in values],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f"VaR Comparison ({confidence_level:.0%} Confidence Level)",
            xaxis_title="Method",
            yaxis_title="VaR (%)",
            width=self.width,
            height=self.height,
            showlegend=False
        )
        
        return fig
    
    def plot_portfolio_composition(
        self,
        weights: Dict[str, float]
    ) -> go.Figure:
        """
        Plot portfolio composition pie chart.
        
        Parameters:
        -----------
        weights : Dict[str, float]
            Portfolio weights
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        labels = list(weights.keys())
        values = [weights[k] * 100 for k in labels]
        
        fig = go.Figure(data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                textposition='auto',
                textinfo='label+percent',
                marker=dict(line=dict(color='white', width=2))
            )
        ])
        
        fig.update_layout(
            title="Portfolio Composition",
            width=self.width,
            height=self.height,
            showlegend=True
        )
        
        return fig
    
    def plot_risk_contribution(
        self,
        component_var: pd.Series,
        title: str = "Risk Contribution by Asset"
    ) -> go.Figure:
        """
        Plot risk contribution (Component VaR).
        
        Parameters:
        -----------
        component_var : pd.Series
            Component VaR for each asset
        title : str
            Plot title
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        # Calculate percentage contribution
        total_var = component_var.sum()
        pct_contrib = (component_var / total_var * 100).sort_values()
        
        colors = [self.colors['negative'] if v < 0 else self.colors['neutral'] for v in pct_contrib.values]
        
        fig = go.Figure(data=[
            go.Bar(
                x=pct_contrib.values,
                y=pct_contrib.index,
                orientation='h',
                marker_color=colors,
                text=[f'{v:.1f}%' for v in pct_contrib.values],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title="Risk Contribution (%)",
            yaxis_title="Asset",
            width=self.width,
            height=self.height,
            showlegend=False
        )
        
        return fig
    
    def plot_rolling_sharpe(
        self,
        returns: pd.Series,
        window: int = 252,
        risk_free_rate: float = 0.04
    ) -> go.Figure:
        """
        Plot rolling Sharpe ratio.
        
        Parameters:
        -----------
        returns : pd.Series
            Portfolio returns
        window : int
            Rolling window size
        risk_free_rate : float
            Annual risk-free rate
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        rf_daily = risk_free_rate / 252
        excess_returns = returns - rf_daily
        
        rolling_sharpe = (
            excess_returns.rolling(window=window).mean() /
            returns.rolling(window=window).std() *
            np.sqrt(252)
        )
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe.values,
            mode='lines',
            name='Rolling Sharpe',
            line=dict(color=self.colors['neutral'], width=2)
        ))
        
        # Add threshold lines
        fig.add_hline(y=1.0, line_dash="dash", line_color='green', annotation_text="Good (>1.0)")
        fig.add_hline(y=0.0, line_dash="dash", line_color='red', annotation_text="Threshold (0.0)")
        
        fig.update_layout(
            title=f"Rolling {window}-Day Sharpe Ratio",
            xaxis_title="Date",
            yaxis_title="Sharpe Ratio",
            width=self.width,
            height=self.height,
            hovermode='x unified'
        )
        
        return fig
    
    def plot_cumulative_returns(
        self,
        returns: pd.DataFrame,
        benchmark_returns: Optional[pd.Series] = None
    ) -> go.Figure:
        """
        Plot cumulative returns for portfolio and benchmark.
        
        Parameters:
        -----------
        returns : pd.DataFrame or pd.Series
            Asset or portfolio returns
        benchmark_returns : Optional[pd.Series]
            Benchmark returns
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        fig = go.Figure()
        
        # Portfolio returns
        if isinstance(returns, pd.DataFrame):
            for col in returns.columns:
                cumulative = (1 + returns[col]).cumprod()
                fig.add_trace(go.Scatter(
                    x=cumulative.index,
                    y=(cumulative - 1) * 100,
                    mode='lines',
                    name=col,
                    line=dict(width=2)
                ))
        else:
            cumulative = (1 + returns).cumprod()
            fig.add_trace(go.Scatter(
                x=cumulative.index,
                y=(cumulative - 1) * 100,
                mode='lines',
                name='Portfolio',
                line=dict(color=self.colors['neutral'], width=3)
            ))
        
        # Benchmark
        if benchmark_returns is not None:
            bench_cumulative = (1 + benchmark_returns).cumprod()
            fig.add_trace(go.Scatter(
                x=bench_cumulative.index,
                y=(bench_cumulative - 1) * 100,
                mode='lines',
                name='Benchmark',
                line=dict(color=self.colors['warning'], width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="Cumulative Returns",
            xaxis_title="Date",
            yaxis_title="Cumulative Return (%)",
            width=self.width,
            height=self.height,
            hovermode='x unified',
            showlegend=True
        )
        
        return fig
    
    def plot_stress_test_scenarios(
        self,
        scenario_results: pd.DataFrame
    ) -> go.Figure:
        """
        Plot stress test scenario results.
        
        Parameters:
        -----------
        scenario_results : pd.DataFrame
            Stress test results
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        scenario_results = scenario_results.sort_values('Portfolio P&L %')
        
        colors = [
            self.colors['negative'] if v < 0 else self.colors['positive']
            for v in scenario_results['Portfolio P&L %'].values
        ]
        
        fig = go.Figure(data=[
            go.Bar(
                x=scenario_results['Portfolio P&L %'].values,
                y=scenario_results['Scenario'].values,
                orientation='h',
                marker_color=colors,
                text=[f'{v:.2f}%' for v in scenario_results['Portfolio P&L %'].values],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Stress Test Scenario Results",
            xaxis_title="Portfolio P&L (%)",
            yaxis_title="Scenario",
            width=self.width,
            height=int(self.height * 1.2),
            showlegend=False
        )
        
        return fig
    
    def plot_monte_carlo_distribution(
        self,
        mc_results: pd.DataFrame,
        var_levels: Optional[List[float]] = None
    ) -> go.Figure:
        """
        Plot Monte Carlo simulation distribution.
        
        Parameters:
        -----------
        mc_results : pd.DataFrame
            Monte Carlo results
        var_levels : Optional[List[float]]
            VaR levels to highlight
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        pnl_values = mc_results['Portfolio P&L %'].values
        
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=pnl_values,
            nbinsx=50,
            name='Distribution',
            marker_color=self.colors['neutral'],
            opacity=0.7
        ))
        
        # Add VaR lines
        if var_levels:
            for var_level in var_levels:
                var_value = np.percentile(pnl_values, (1 - var_level) * 100)
                fig.add_vline(
                    x=var_value,
                    line_dash="dash",
                    line_color=self.colors['negative'],
                    annotation_text=f'VaR {var_level:.0%}: {var_value:.2f}%',
                    annotation_position="top"
                )
        
        fig.update_layout(
            title="Monte Carlo Stress Test Distribution",
            xaxis_title="Portfolio P&L (%)",
            yaxis_title="Frequency",
            width=self.width,
            height=self.height,
            showlegend=True
        )
        
        return fig
    
    def plot_sensitivity_analysis(
        self,
        sensitivity_df: pd.DataFrame,
        asset_name: str
    ) -> go.Figure:
        """
        Plot sensitivity analysis results.
        
        Parameters:
        -----------
        sensitivity_df : pd.DataFrame
            Sensitivity analysis results
        asset_name : str
            Asset name
            
        Returns:
        --------
        go.Figure
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=sensitivity_df['Shock %'].values,
            y=sensitivity_df['Portfolio P&L %'].values,
            mode='lines+markers',
            name=f'{asset_name} Sensitivity',
            line=dict(color=self.colors['neutral'], width=3),
            marker=dict(size=5)
        ))
        
        # Add zero lines
        fig.add_hline(y=0, line_dash="dash", line_color='gray')
        fig.add_vline(x=0, line_dash="dash", line_color='gray')
        
        fig.update_layout(
            title=f"Sensitivity Analysis: {asset_name}",
            xaxis_title=f"{asset_name} Price Shock (%)",
            yaxis_title="Portfolio P&L (%)",
            width=self.width,
            height=self.height,
            hovermode='x unified'
        )
        
        return fig
    
    def create_risk_dashboard(
        self,
        returns: pd.DataFrame,
        portfolio_returns: pd.Series,
        correlation_matrix: pd.DataFrame,
        var_estimates: Dict[str, float],
        component_var: pd.Series
    ) -> go.Figure:
        """
        Create comprehensive risk dashboard with multiple subplots.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Asset returns
        portfolio_returns : pd.Series
            Portfolio returns
        correlation_matrix : pd.DataFrame
            Correlation matrix
        var_estimates : Dict[str, float]
            VaR estimates
        component_var : pd.Series
            Component VaR
            
        Returns:
        --------
        go.Figure
            Multi-panel dashboard
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Cumulative Returns',
                'Correlation Heatmap',
                'VaR Comparison',
                'Risk Contribution'
            ),
            specs=[
                [{"type": "scatter"}, {"type": "heatmap"}],
                [{"type": "bar"}, {"type": "bar"}]
            ]
        )
        
        # 1. Cumulative returns
        cumulative = (1 + portfolio_returns).cumprod()
        fig.add_trace(
            go.Scatter(
                x=cumulative.index,
                y=(cumulative - 1) * 100,
                mode='lines',
                name='Portfolio',
                line=dict(color=self.colors['neutral'])
            ),
            row=1, col=1
        )
        
        # 2. Correlation heatmap
        fig.add_trace(
            go.Heatmap(
                z=correlation_matrix.values,
                x=correlation_matrix.columns,
                y=correlation_matrix.index,
                colorscale='RdBu',
                zmid=0,
                showscale=False
            ),
            row=1, col=2
        )
        
        # 3. VaR comparison
        methods = list(var_estimates.keys())
        values = [var_estimates[m] * 100 for m in methods]
        fig.add_trace(
            go.Bar(
                x=methods,
                y=values,
                marker_color=self.colors['negative'],
                showlegend=False
            ),
            row=2, col=1
        )
        
        # 4. Risk contribution
        pct_contrib = (component_var / component_var.sum() * 100).sort_values()
        fig.add_trace(
            go.Bar(
                x=pct_contrib.values,
                y=pct_contrib.index,
                orientation='h',
                marker_color=self.colors['neutral'],
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=1000,
            width=1400,
            title_text="Risk Dashboard Overview",
            showlegend=False
        )
        
        return fig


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
    
    # Initialize visualizer
    viz = RiskVisualizer()
    
    # Create correlation heatmap
    corr = returns.corr()
    fig = viz.plot_correlation_heatmap(corr)
    fig.show()
    
    # Initialize risk calculator
    calc = RiskMetricsCalculator(
        returns=returns,
        portfolio_weights=PORTFOLIO_WEIGHTS
    )
    
    # Plot drawdown
    fig = viz.plot_drawdown(calc.portfolio_returns)
    fig.show()
