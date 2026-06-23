"""
Portfolio Risk Analysis: Efficient Frontier Simulation
=======================================================
Descarga precios históricos de 5 activos, calcula la matriz de correlaciones,
simula 1,000 portafolios aleatorios y grafica la frontera eficiente.

Autor: Marian Miranda Godínez
Stack: pandas · numpy · matplotlib · yfinance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import yfinance as yf
from datetime import datetime

# ── Configuración ────────────────────────────────────────────────────────────

TICKERS   = ["AAPL", "MSFT", "JPM", "GS", "SPY"]
START     = "2020-01-01"
END       = "2024-12-31"
N_PORT    = 1_000
RISK_FREE = 0.0525          # tasa libre de riesgo aprox (Fed Funds 2024)
SEED      = 42


# ── 1. Descarga de precios ───────────────────────────────────────────────────

def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Descarga precios de cierre ajustados desde Yahoo Finance."""
    print(f"Descargando precios: {', '.join(tickers)}  [{start} → {end}]")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna()
    print(f"  {len(prices)} días de trading descargados\n")
    return prices


# ── 2. Retornos y estadísticas ───────────────────────────────────────────────

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log-returns diarios (más estables estadísticamente que retornos simples)."""
    return np.log(prices / prices.shift(1)).dropna()


def annualise(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Retornos esperados anuales y matriz de covarianza anualizada."""
    mu  = returns.mean().values * 252          # 252 días de trading al año
    cov = returns.cov().values  * 252
    return mu, cov


# ── 3. Simulación de portafolios ─────────────────────────────────────────────

def simulate_portfolios(
    mu: np.ndarray,
    cov: np.ndarray,
    n: int = N_PORT,
    rf: float = RISK_FREE,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Genera `n` portafolios con pesos aleatorios (suma = 1, sin posiciones cortas).
    Retorna DataFrame con retorno, volatilidad y Sharpe ratio de cada uno.
    """
    rng = np.random.default_rng(seed)
    n_assets = len(mu)

    weights_matrix = rng.random((n, n_assets))
    weights_matrix /= weights_matrix.sum(axis=1, keepdims=True)   # normalizar

    port_returns = weights_matrix @ mu
    port_vols    = np.sqrt(
        np.einsum("ij,jk,ik->i", weights_matrix, cov, weights_matrix)
    )
    sharpe = (port_returns - rf) / port_vols

    results = pd.DataFrame({
        "return":     port_returns,
        "volatility": port_vols,
        "sharpe":     sharpe,
    })
    results["weights"] = list(weights_matrix)
    return results


# ── 4. Portafolios especiales ────────────────────────────────────────────────

def max_sharpe(portfolios: pd.DataFrame) -> pd.Series:
    return portfolios.loc[portfolios["sharpe"].idxmax()]


def min_volatility(portfolios: pd.DataFrame) -> pd.Series:
    return portfolios.loc[portfolios["volatility"].idxmin()]


# ── 5. Visualización ─────────────────────────────────────────────────────────

def plot_efficient_frontier(
    portfolios: pd.DataFrame,
    returns_df: pd.DataFrame,
    tickers: list[str],
) -> None:
    """
    Scatter de volatilidad vs retorno esperado, coloreado por Sharpe ratio.
    Marca el portafolio de máximo Sharpe y mínima volatilidad.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    TEXT  = "#e6edf3"
    GRID  = "#21262d"
    GOLD  = "#f0b429"
    GREEN = "#3fb950"

    # ── Panel izquierdo: frontera eficiente ──────────────────────────────────
    ax = axes[0]

    scatter = ax.scatter(
        portfolios["volatility"],
        portfolios["return"],
        c=portfolios["sharpe"],
        cmap="plasma",
        alpha=0.6,
        s=8,
        linewidths=0,
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Sharpe Ratio", color=TEXT, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)

    best  = max_sharpe(portfolios)
    worst = min_volatility(portfolios)

    ax.scatter(best["volatility"],  best["return"],
               color=GOLD,  marker="*", s=300, zorder=5, label="Máx. Sharpe")
    ax.scatter(worst["volatility"], worst["return"],
               color=GREEN, marker="D", s=120, zorder=5, label="Mín. Volatilidad")

    ax.set_xlabel("Volatilidad anualizada", color=TEXT, fontsize=11)
    ax.set_ylabel("Retorno esperado anual", color=TEXT, fontsize=11)
    ax.set_title("Frontera Eficiente — Simulación de Portafolios",
                 color=TEXT, fontsize=13, pad=14)
    ax.tick_params(colors=TEXT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(framealpha=0.3, labelcolor=TEXT, fontsize=10)

    # Anotaciones de los portafolios especiales
    for port, label, color in [
        (best,  f"Sharpe: {best['sharpe']:.2f}", GOLD),
        (worst, f"Vol: {worst['volatility']:.1%}", GREEN),
    ]:
        ax.annotate(
            label,
            xy=(port["volatility"], port["return"]),
            xytext=(port["volatility"] + 0.005, port["return"] + 0.005),
            color=color, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
        )

    # ── Panel derecho: matriz de correlaciones ───────────────────────────────
    ax2 = axes[1]
    corr = returns_df.corr()

    im = ax2.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    cbar2 = plt.colorbar(im, ax=ax2)
    cbar2.set_label("Correlación", color=TEXT, fontsize=10)
    cbar2.ax.yaxis.set_tick_params(color=TEXT)
    plt.setp(cbar2.ax.yaxis.get_ticklabels(), color=TEXT)

    ax2.set_xticks(range(len(tickers)))
    ax2.set_yticks(range(len(tickers)))
    ax2.set_xticklabels(tickers, color=TEXT, fontsize=11)
    ax2.set_yticklabels(tickers, color=TEXT, fontsize=11)
    ax2.set_title("Matriz de Correlaciones (log-returns diarios)",
                  color=TEXT, fontsize=13, pad=14)

    for i in range(len(tickers)):
        for j in range(len(tickers)):
            val = corr.values[i, j]
            ax2.text(j, i, f"{val:.2f}",
                     ha="center", va="center",
                     color="black" if abs(val) > 0.5 else TEXT,
                     fontsize=10, fontweight="bold")

    plt.tight_layout(pad=2.5)
    plt.savefig("efficient_frontier.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print("Gráfica guardada → efficient_frontier.png")


# ── 6. Reporte en consola ────────────────────────────────────────────────────

def print_report(
    portfolios: pd.DataFrame,
    returns_df: pd.DataFrame,
    tickers: list[str],
) -> None:
    sep = "─" * 52

    print(f"\n{sep}")
    print("  MATRIZ DE CORRELACIONES")
    print(sep)
    print(returns_df.corr().round(3).to_string())

    print(f"\n{sep}")
    print("  PORTAFOLIO DE MÁXIMO SHARPE RATIO")
    print(sep)
    best = max_sharpe(portfolios)
    for ticker, w in zip(tickers, best["weights"]):
        print(f"  {ticker:<6}  {w:>6.1%}")
    print(f"\n  Retorno esperado : {best['return']:>7.2%}")
    print(f"  Volatilidad      : {best['volatility']:>7.2%}")
    print(f"  Sharpe ratio     : {best['sharpe']:>7.3f}")

    print(f"\n{sep}")
    print("  PORTAFOLIO DE MÍNIMA VOLATILIDAD")
    print(sep)
    minv = min_volatility(portfolios)
    for ticker, w in zip(tickers, minv["weights"]):
        print(f"  {ticker:<6}  {w:>6.1%}")
    print(f"\n  Retorno esperado : {minv['return']:>7.2%}")
    print(f"  Volatilidad      : {minv['volatility']:>7.2%}")
    print(f"  Sharpe ratio     : {minv['sharpe']:>7.3f}")
    print(sep)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    prices     = download_prices(TICKERS, START, END)
    returns    = compute_returns(prices)
    mu, cov    = annualise(returns)
    portfolios = simulate_portfolios(mu, cov)

    print_report(portfolios, returns, TICKERS)
    plot_efficient_frontier(portfolios, returns, TICKERS)


if __name__ == "__main__":
    main()
