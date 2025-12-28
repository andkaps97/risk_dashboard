"""
Multi-Asset Risk Dashboard Configuration
Author: Senior Quantitative Investment Researcher
Institution-Grade Risk Management System
"""

from typing import Dict, List, Tuple
from datetime import datetime
import numpy as np

# ============================================================================
# ASSET UNIVERSE CONFIGURATION
# ============================================================================

ASSET_UNIVERSE = {
    # Equities (40% allocation)
    'equities': {
        'SPY': {'name': 'S&P 500 ETF', 'weight': 0.20, 'asset_class': 'US Equity'},
        'QQQ': {'name': 'Nasdaq-100 ETF', 'weight': 0.10, 'asset_class': 'US Tech Equity'},
        'EFA': {'name': 'MSCI EAFE ETF', 'weight': 0.10, 'asset_class': 'Intl Equity'},
    },
    
    # Fixed Income (30% allocation)
    'fixed_income': {
        'TLT': {'name': '20+ Year Treasury', 'weight': 0.15, 'asset_class': 'US Treasury'},
        'LQD': {'name': 'Investment Grade Corp', 'weight': 0.10, 'asset_class': 'IG Credit'},
        'EMB': {'name': 'Emerging Market Bonds', 'weight': 0.05, 'asset_class': 'EM Debt'},
    },
    
    # Commodities (20% allocation)
    'commodities': {
        'GLD': {'name': 'Gold', 'weight': 0.10, 'asset_class': 'Precious Metals'},
        'USO': {'name': 'Crude Oil', 'weight': 0.05, 'asset_class': 'Energy'},
        'DBA': {'name': 'Agriculture', 'weight': 0.05, 'asset_class': 'Agriculture'},
    },
    
    # Foreign Exchange (10% allocation)
    'forex': {
        'FXE': {'name': 'Euro Currency', 'weight': 0.05, 'asset_class': 'FX'},
        'FXY': {'name': 'Japanese Yen', 'weight': 0.05, 'asset_class': 'FX'},
    }
}

# Flatten asset universe for easy access
ALL_TICKERS = []
PORTFOLIO_WEIGHTS = {}
for category in ASSET_UNIVERSE.values():
    for ticker, info in category.items():
        ALL_TICKERS.append(ticker)
        PORTFOLIO_WEIGHTS[ticker] = info['weight']

# Validate weights sum to 1.0
assert abs(sum(PORTFOLIO_WEIGHTS.values()) - 1.0) < 1e-6, "Portfolio weights must sum to 1.0"

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

# Historical data parameters
DATA_START_DATE = '2010-01-01'
DATA_END_DATE = datetime.now().strftime('%Y-%m-%d')
BENCHMARK_TICKER = 'SPY'

# Data quality parameters
MIN_DATA_POINTS = 252  # Minimum trading days required
MAX_MISSING_PCT = 0.05  # Maximum 5% missing data allowed

# ============================================================================
# RISK CALCULATION PARAMETERS
# ============================================================================

# VaR and CVaR parameters
VAR_CONFIDENCE_LEVELS = [0.95, 0.99]  # 5% and 1% VaR
VAR_HORIZON_DAYS = 1  # 1-day VaR
VAR_LOOKBACK_WINDOW = 252  # 1 year of data for historical VaR

# VaR calculation methods
VAR_METHODS = [
    'historical',          # Historical simulation
    'parametric',          # Variance-covariance (normal)
    'cornish_fisher',      # Modified VaR with skewness and kurtosis
    'garch',              # GARCH(1,1) conditional volatility
    'evt',                # Extreme Value Theory (GPD)
    'copula_gaussian',    # Gaussian copula
    'copula_t',           # Student-t copula
]

# GARCH model parameters
GARCH_P = 1  # GARCH lag order
GARCH_Q = 1  # ARCH lag order

# EVT parameters
EVT_THRESHOLD_QUANTILE = 0.90  # Use top 10% for tail estimation

# Copula parameters
COPULA_SIMULATION_PATHS = 10000

# ============================================================================
# PERFORMANCE METRICS PARAMETERS
# ============================================================================

# Rolling window sizes (trading days)
ROLLING_WINDOWS = {
    'sharpe': 252,        # 1 year rolling Sharpe
    'volatility': 60,     # 3 months rolling vol
    'correlation': 126,   # 6 months rolling correlation
}

# Risk-free rate (annual)
RISK_FREE_RATE = 0.04  # 4% annual

# Sharpe ratio calculation
TRADING_DAYS_PER_YEAR = 252

# ============================================================================
# STRESS TESTING PARAMETERS
# ============================================================================

STRESS_SCENARIOS = {
    'equity_crash': {
        'name': 'Equity Market Crash',
        'description': '2008-style equity crash with flight to quality',
        'shocks': {
            'SPY': -0.20, 'QQQ': -0.25, 'EFA': -0.22,  # Equities down
            'TLT': 0.10, 'LQD': -0.05, 'EMB': -0.15,   # Flight to quality
            'GLD': 0.05, 'USO': -0.30, 'DBA': -0.15,   # Commodities mixed
            'FXE': -0.05, 'FXY': 0.08,                  # Dollar strength
        }
    },
    
    'inflation_shock': {
        'name': 'Inflation Spike',
        'description': 'Rising inflation with commodity surge',
        'shocks': {
            'SPY': -0.08, 'QQQ': -0.12, 'EFA': -0.10,  # Growth stocks hurt
            'TLT': -0.15, 'LQD': -0.10, 'EMB': -0.12,  # Bonds down
            'GLD': 0.15, 'USO': 0.25, 'DBA': 0.20,     # Commodities up
            'FXE': 0.05, 'FXY': -0.03,                  # Mixed FX
        }
    },
    
    'yield_curve_shock': {
        'name': 'Yield Curve Steepening',
        'description': 'Long-term rates surge, short rates stable',
        'shocks': {
            'SPY': -0.05, 'QQQ': -0.08, 'EFA': -0.06,  # Equities moderately down
            'TLT': -0.20, 'LQD': -0.12, 'EMB': -0.15,  # Long bonds crushed
            'GLD': 0.02, 'USO': -0.05, 'DBA': -0.03,   # Commodities mixed
            'FXE': -0.03, 'FXY': 0.02,                  # Dollar strength
        }
    },
    
    'dollar_strength': {
        'name': 'Dollar Surge',
        'description': 'Aggressive dollar appreciation',
        'shocks': {
            'SPY': -0.03, 'QQQ': -0.05, 'EFA': -0.10,  # Intl equities hurt
            'TLT': 0.03, 'LQD': 0.01, 'EMB': -0.12,    # EM debt hurt
            'GLD': -0.08, 'USO': -0.10, 'DBA': -0.12,  # Commodities down
            'FXE': -0.15, 'FXY': -0.10,                 # FX down
        }
    },
    
    'risk_off': {
        'name': 'Risk-Off Event',
        'description': 'Generalized risk aversion',
        'shocks': {
            'SPY': -0.12, 'QQQ': -0.15, 'EFA': -0.14,  # Equities down
            'TLT': 0.08, 'LQD': -0.02, 'EMB': -0.18,   # Quality bid
            'GLD': 0.08, 'USO': -0.15, 'DBA': -0.10,   # Safe haven
            'FXE': -0.05, 'FXY': 0.10,                  # Yen strength
        }
    },
}

# Historical stress periods for back-testing
HISTORICAL_STRESS_PERIODS = {
    'financial_crisis': ('2008-09-01', '2009-03-31'),
    'covid_crash': ('2020-02-01', '2020-04-30'),
    'taper_tantrum': ('2013-05-01', '2013-09-30'),
    'volmageddon': ('2018-01-01', '2018-03-31'),
}

# ============================================================================
# REGIME DETECTION PARAMETERS
# ============================================================================

# Hidden Markov Model for correlation regimes
HMM_N_REGIMES = 3  # Low, medium, high correlation regimes
HMM_COVARIANCE_TYPE = 'full'
HMM_N_ITER = 100

# ============================================================================
# VAR BACKTESTING PARAMETERS
# ============================================================================

# Backtesting window
BACKTEST_START_DATE = '2015-01-01'

# Test parameters
KUPIEC_SIGNIFICANCE_LEVEL = 0.05  # 5% significance for Kupiec test
CHRISTOFFERSEN_SIGNIFICANCE_LEVEL = 0.05

# ============================================================================
# VISUALIZATION PARAMETERS
# ============================================================================

# Color schemes
COLOR_SCHEME = {
    'positive': '#2ecc71',
    'negative': '#e74c3c',
    'neutral': '#3498db',
    'warning': '#f39c12',
}

# Plot parameters
FIGURE_WIDTH = 1200
FIGURE_HEIGHT = 600
HEATMAP_COLORSCALE = 'RdBu'

# ============================================================================
# COMPUTATIONAL PARAMETERS
# ============================================================================

# Parallel processing
N_JOBS = -1  # Use all available cores

# Monte Carlo parameters
MC_RANDOM_SEED = 42
MC_N_SIMULATIONS = 10000

# Optimization tolerances
OPTIMIZATION_TOL = 1e-8

# ============================================================================
# REPORTING PARAMETERS
# ============================================================================

# Dashboard refresh frequency
REFRESH_INTERVAL_SECONDS = 300  # 5 minutes

# Alert thresholds
ALERT_THRESHOLDS = {
    'var_breach_pct': 0.10,      # Alert if VaR breach > 10% of capital
    'correlation_spike': 0.80,    # Alert if avg correlation > 80%
    'max_drawdown_pct': 0.15,    # Alert if drawdown > 15%
    'volatility_spike_std': 2.0,  # Alert if vol > 2 std above mean
}

# Export parameters
EXPORT_FORMAT = 'xlsx'
EXPORT_DECIMAL_PLACES = 4

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = 'risk_dashboard.log'

# ============================================================================
# DATABASE CONFIGURATION (Optional)
# ============================================================================

USE_DATABASE = False  # Set to True to store results in database
DATABASE_CONFIG = {
    'host': 'localhost',
    'port': 5432,
    'database': 'risk_management',
    'user': 'risk_user',
    'password': 'risk_password',
}
