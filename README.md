# Portfolio Risk Analysis — Efficient Frontier

Simulates 1,000 random portfolios from 5 equities to map the efficient frontier and identify the maximum Sharpe ratio and minimum volatility allocations.

![Efficient Frontier](efficient_frontier.png)

## What it does

1. Downloads 5 years of adjusted closing prices via `yfinance` (AAPL, MSFT, JPM, GS, SPY)
2. Computes daily log-returns and annualizes the covariance matrix (×252 trading days)
3. Generates 1,000 portfolios with random long-only weights (no short selling)
4. Calculates expected return, annualized volatility, and Sharpe ratio for each
5. Plots the efficient frontier colored by Sharpe ratio alongside the correlation heatmap

## Key implementation details

- **Log-returns** over simple returns: additive over time, approximately normal — better behaved for covariance estimation
- **Vectorized volatility**: `np.einsum("ij,jk,ik->i", W, cov, W)` computes $w^\top \Sigma w$ for all portfolios simultaneously, no loops
- **Risk-free rate**: 5.25% (approx. Fed Funds rate for the period)
- Reproducible with fixed seed via `np.random.default_rng(42)`

## Stack

```
pandas · numpy · matplotlib · yfinance
```

## Usage

```bash
# Clone and set up
git clone https://github.com/marian-miranda/portfolio-risk-analysis.git
cd portfolio-risk-analysis
pip install -r requirements.txt

# Run
python portfolio_analysis.py
```

Outputs a console report with optimal portfolio weights and saves `efficient_frontier.png`.

## Limitations

This is a Monte Carlo approximation of the efficient frontier, not a closed-form solution. It assumes normally distributed returns, constant correlations, and long-only positions. A production implementation would use convex optimization (e.g., `scipy.optimize` or `cvxpy`) to trace the exact frontier.

## Theory

Based on Markowitz mean-variance optimization (1952). The efficient frontier is the set of portfolios that maximize expected return for a given level of risk. The tangency portfolio (maximum Sharpe ratio) is the optimal risky portfolio when combined with a risk-free asset.

---

**Author:** Marian Miranda Godínez · [github.com/marian-miranda](https://github.com/marian-miranda)
