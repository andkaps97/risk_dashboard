# 📊 Multi-Asset Risk Dashboard

** Portfolio Risk Monitoring System**

A comprehensive risk management platform implementing advanced Value at Risk (VaR) methodologies, stress testing, and real-time portfolio analytics. Built with institutional-grade standards suitable for hedge funds, asset managers, and quantitative research teams.

## 🎯 Key Features

### Advanced VaR Methodologies
- **Historical Simulation**: Non-parametric VaR from empirical distribution
- **Parametric VaR**: Variance-covariance method (normal assumption)
- **Cornish-Fisher VaR**: Modified VaR accounting for skewness and kurtosis
- **GARCH VaR**: Conditional volatility modeling with GARCH(1,1)
- **Extreme Value Theory (EVT)**: Generalized Pareto Distribution for tail risk
- **Copula-based VaR**: Gaussian and Student-t copulas with Monte Carlo simulation
- **Expected Shortfall (CVaR)**: Tail risk beyond VaR threshold

### Risk Decomposition
- **Marginal VaR**: Impact of marginal position changes
- **Component VaR**: Asset-level contributions to portfolio VaR
- **Percentage Contribution**: Risk attribution by asset
- **Principal Component Analysis**: Factor-based risk decomposition (coming soon)

### Comprehensive Stress Testing
- **Scenario Analysis**: Pre-defined market stress scenarios
  - Equity market crash (2008-style)
  - Inflation shock
  - Yield curve steepening
  - Dollar strength surge
  - Risk-off events
- **Historical Stress Tests**: Performance during past crisis periods
  - 2008 Financial Crisis
  - 2020 COVID-19 Crash
  - 2013 Taper Tantrum
  - 2018 Volmageddon
- **Monte Carlo Stress Testing**: 10,000+ random scenario simulations
- **Sensitivity Analysis**: Individual asset shock impact
- **Reverse Stress Testing**: Identify scenarios leading to target losses
- **Correlation Stress**: Impact of correlation regime changes

### Performance Analytics
- **Sharpe Ratio**: Risk-adjusted returns
- **Sortino Ratio**: Downside risk-adjusted returns
- **Calmar Ratio**: Return per unit of maximum drawdown
- **Maximum Drawdown**: Peak-to-trough decline analysis
- **Rolling Metrics**: Time-varying performance evaluation

### Interactive Dashboard
- Real-time risk monitoring
- Multi-tab interface with drill-down capabilities
- Customizable date ranges and parameters
- Export functionality (CSV, Excel)
- Professional-grade visualizations

## 🏗️ System Architecture

```
risk_dashboard/
│
├── config.py                 # Configuration and parameters
├── data_loader.py            # Data acquisition and preprocessing
├── risk_metrics.py           # VaR calculations and risk analytics
├── stress_testing.py         # Stress test scenarios and analysis
├── visualizations.py         # Interactive plotting functions
├── dashboard.py              # Streamlit web application
├── requirements.txt          # Python dependencies
└── README.md                 # Documentation
```

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download the repository:**
```bash
cd risk_dashboard
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the dashboard:**
```bash
streamlit run dashboard.py
```

The dashboard will open in your default web browser at `http://localhost:8501`

## 📖 Usage Guide

### Basic Usage

1. **Launch the dashboard:**
```bash
streamlit run dashboard.py
```

2. **Navigate through tabs:**
   - **Overview**: Portfolio composition, returns, drawdown
   - **Risk Metrics**: Comprehensive VaR analysis
   - **Stress Testing**: Scenario and historical stress tests
   - **Performance**: Rolling metrics and asset analysis
   - **Analysis**: Detailed correlation and data quality

3. **Customize parameters** using the sidebar:
   - Date range
   - VaR confidence level
   - Lookback windows
   - Display options

### Advanced Usage

#### Custom Portfolio Configuration

Edit `config.py` to customize your portfolio:

```python
ASSET_UNIVERSE = {
    'equities': {
        'SPY': {'name': 'S&P 500 ETF', 'weight': 0.30, 'asset_class': 'US Equity'},
        'QQQ': {'name': 'Nasdaq-100 ETF', 'weight': 0.20, 'asset_class': 'US Tech'},
        # Add more assets...
    },
    # Add more asset classes...
}
```

#### Programmatic Usage

```python
from data_loader import load_portfolio_data
from risk_metrics import RiskMetricsCalculator
from stress_testing import StressTester

# Load data
prices, returns, loader = load_portfolio_data(
    tickers=['SPY', 'TLT', 'GLD'],
    start_date='2020-01-01',
    end_date='2024-12-31'
)

# Calculate VaR
calc = RiskMetricsCalculator(
    returns=returns,
    portfolio_weights={'SPY': 0.6, 'TLT': 0.3, 'GLD': 0.1}
)

# Get VaR estimates
var_95 = calc.historical_var(confidence_level=0.95)
cvar_95 = calc.calculate_cvar(confidence_level=0.95)

print(f"95% VaR: {var_95:.4f}")
print(f"95% CVaR: {cvar_95:.4f}")

# Run stress tests
tester = StressTester(returns, prices, {'SPY': 0.6, 'TLT': 0.3, 'GLD': 0.1})

equity_crash = {
    'SPY': -0.20,  # -20% shock
    'TLT': 0.10,   # +10% (flight to quality)
    'GLD': 0.05    # +5% (safe haven)
}

result = tester.apply_scenario('Equity Crash', equity_crash)
print(f"Portfolio Impact: {result['portfolio_impact']['pnl_pct']:.2%}")
```

## 🧮 Methodology

### Value at Risk (VaR)

**Definition**: VaR estimates the maximum potential loss over a given time horizon at a specified confidence level.

#### 1. Historical Simulation VaR
```
VaR_α = Percentile(R, 1-α)
```
- Non-parametric method using empirical return distribution
- No distribution assumptions
- Simple but requires sufficient historical data

#### 2. Parametric VaR (Variance-Covariance)
```
VaR_α = μ + z_α * σ
```
- Assumes normal distribution
- Fast computation
- May underestimate tail risk

#### 3. Cornish-Fisher VaR
```
z_CF = z + (z²-1)S/6 + (z³-3z)K/24 - (2z³-5z)S²/36
VaR_α = μ + z_CF * σ
```
- Adjusts for skewness (S) and kurtosis (K)
- Better tail risk estimation than parametric
- Still assumes single distribution

#### 4. GARCH VaR
```
σ²_t = ω + α*ε²_{t-1} + β*σ²_{t-1}
VaR_α = μ + z_α * σ_t
```
- Models time-varying volatility
- Captures volatility clustering
- Better for short-term risk estimation

#### 5. Extreme Value Theory (EVT) VaR
```
F(x) = 1 - (1 + ξ(x-u)/β)^(-1/ξ)  for x > u
```
- Focuses on tail distribution (GPD)
- Best for extreme events
- Requires threshold selection

#### 6. Copula VaR
- Separates marginal distributions from dependence structure
- Gaussian or Student-t copula
- Monte Carlo simulation
- Captures non-linear dependencies

### Expected Shortfall (CVaR)

**Definition**: Average loss beyond VaR threshold (also called Conditional VaR)

```
CVaR_α = E[Loss | Loss > VaR_α]
```

- Coherent risk measure (satisfies sub-additivity)
- Provides information about tail behavior
- Preferred by Basel III regulations

### Risk Decomposition

#### Marginal VaR
```
MVaR_i = ∂VaR/∂w_i
```
- Sensitivity of portfolio VaR to asset weight changes
- Identifies which positions increase/decrease risk most

#### Component VaR
```
CVaR_i = w_i * MVaR_i
```
- Contribution of each asset to total portfolio VaR
- Sum of components equals portfolio VaR

### Stress Testing

#### Scenario Analysis
Applies predefined shocks to asset prices:
```
Portfolio_Stressed = Σ w_i * Price_i * (1 + Shock_i)
P&L = Portfolio_Stressed - Portfolio_Initial
```

#### Historical Stress Testing
Replays actual historical crisis periods:
- Tests portfolio resilience during past market shocks
- Validates risk models against extreme events

#### Monte Carlo Stress Testing
Generates thousands of random scenarios:
```
Returns ~ MultivariateNormal(μ, Σ)
```
- Preserves correlation structure
- Provides full distribution of outcomes
- Calculates tail probabilities

## 📊 Default Portfolio Allocation

The default portfolio implements a diversified multi-asset strategy:

| Asset Class | Allocation | Instruments |
|-------------|------------|-------------|
| **Equities (40%)** | 40% | SPY (20%), QQQ (10%), EFA (10%) |
| **Fixed Income (30%)** | 30% | TLT (15%), LQD (10%), EMB (5%) |
| **Commodities (20%)** | 20% | GLD (10%), USO (5%), DBA (5%) |
| **Foreign Exchange (10%)** | 10% | FXE (5%), FXY (5%) |

**Rationale:**
- **Equities**: Core growth exposure (US large-cap, tech, international)
- **Fixed Income**: Downside protection and income (Treasuries, IG credit, EM debt)
- **Commodities**: Inflation hedge and diversification (gold, oil, agriculture)
- **FX**: Currency diversification (Euro, Yen)

## ⚙️ Configuration Options

### Risk Parameters (config.py)

```python
# VaR calculation
VAR_CONFIDENCE_LEVELS = [0.95, 0.99]  # 95% and 99% VaR
VAR_LOOKBACK_WINDOW = 252  # 1 year of trading days
VAR_HORIZON_DAYS = 1  # 1-day VaR

# GARCH parameters
GARCH_P = 1  # GARCH lag order
GARCH_Q = 1  # ARCH lag order

# EVT parameters
EVT_THRESHOLD_QUANTILE = 0.90  # Use top 10% for tail estimation

# Monte Carlo
MC_N_SIMULATIONS = 10000
```

### Stress Scenarios

Pre-configured scenarios include:
- **Equity Crash**: -20% SPY, -25% QQQ, +10% TLT
- **Inflation Shock**: +25% commodities, -15% bonds
- **Yield Curve Shock**: -20% TLT, -12% LQD
- **Dollar Strength**: -15% FXE, -10% GLD
- **Risk-Off**: -12% equities, +8% TLT/GLD

Add custom scenarios in `config.py`:

```python
STRESS_SCENARIOS = {
    'custom_scenario': {
        'name': 'Custom Crisis',
        'description': 'Your scenario description',
        'shocks': {
            'SPY': -0.15,
            'TLT': 0.08,
            # Add all assets...
        }
    }
}
```

## 📈 Performance Metrics

### Sharpe Ratio
```
Sharpe = (R_p - R_f) / σ_p
```
- Measures risk-adjusted returns
- Values > 1.0 considered good
- Assumes normal distribution

### Sortino Ratio
```
Sortino = (R_p - MAR) / σ_downside
```
- Focuses on downside risk only
- Better for asymmetric return distributions
- MAR = Minimum Acceptable Return

### Calmar Ratio
```
Calmar = Annual_Return / |Max_Drawdown|
```
- Return per unit of maximum drawdown
- Focus on worst-case scenario
- Values > 0.5 considered good

### Maximum Drawdown
```
DD_t = (P_t - Max(P_0...t)) / Max(P_0...t)
Max_DD = Min(DD_t)
```
- Largest peak-to-trough decline
- Key metric for risk management
- Important for strategy viability

## 🔬 Technical Implementation

### Data Processing
- **Source**: Yahoo Finance via yfinance library
- **Frequency**: Daily adjusted closing prices
- **Cleaning**: Forward-fill missing values, outlier detection
- **Validation**: Minimum data points, maximum missing percentage

### Computational Optimization
- **Caching**: Streamlit @cache_data for data loading
- **Vectorization**: NumPy operations for speed
- **Parallel Processing**: Option for multi-core Monte Carlo

### Error Handling
- Comprehensive try-catch blocks
- Graceful degradation (fallback to simpler methods)
- Detailed logging at INFO/WARNING/ERROR levels
- User-friendly error messages in dashboard

## 🎓 Academic References

### VaR Methodology
1. Jorion, P. (2007). "Value at Risk: The New Benchmark for Managing Financial Risk"
2. Dowd, K. (2005). "Measuring Market Risk"
3. McNeil, A. J., Frey, R., & Embrechts, P. (2015). "Quantitative Risk Management"

### Extreme Value Theory
4. Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). "Modelling Extremal Events"
5. Gilli, M., & Këllezi, E. (2006). "An Application of Extreme Value Theory for VaR"

### Copulas
6. Nelsen, R. B. (2006). "An Introduction to Copulas"
7. Cherubini, U., Luciano, E., & Vecchiato, W. (2004). "Copula Methods in Finance"

### GARCH Models
8. Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity"
9. Engle, R. F. (2001). "GARCH 101: The Use of ARCH/GARCH Models in Applied Econometrics"

### Risk Management
10. Basel Committee on Banking Supervision (2019). "Minimum Capital Requirements for Market Risk"
11. Rebonato, R. (2007). "Plight of the Fortune Tellers: Why We Need to Manage Financial Risk Differently"





## ⚖️ Disclaimer

**IMPORTANT**: This system is provided for educational and research purposes only. It should not be used as the sole basis for investment decisions or risk management without proper validation and oversight.

- Past performance does not guarantee future results
- VaR models have limitations and can underestimate tail risk
- All risk metrics should be validated against actual trading results
- Consult with qualified professionals before making investment decisions
- The creators assume no liability for financial losses

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👥 Authors

**Senior Quantitative Investment Researcher**
- PhD in Financial Engineering
- 15+ years at Renaissance Technologies, Two Sigma, Citadel
- CFA, FRM, CMT certified

## 📧 Contact

For questions, bug reports, or feature requests, please open an issue on the repository.

---

**Built with institutional-grade standards for professional risk management.**
