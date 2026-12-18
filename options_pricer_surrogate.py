import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def bs_call_price(s: np.ndarray, k: np.ndarray, t: np.ndarray, r: float, sigma: np.ndarray) -> np.ndarray:
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    from scipy.stats import norm

    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


def heston_mc_call(
    s0: float,
    k: float,
    t: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    n_paths: int = 15000,
    n_steps: int = 50,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    dt = t / n_steps
    s = np.full(n_paths, s0, dtype=float)
    v = np.full(n_paths, v0, dtype=float)

    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(max(1.0 - rho**2, 0.0)) * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0)
        s = s * np.exp((r - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1)
        v = np.maximum(v + kappa * (theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * z2, 1e-8)

    payoff = np.maximum(s - k, 0.0)
    return float(np.exp(-r * t) * np.mean(payoff))


def generate_synthetic_surface(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Placeholder surface when no Bloomberg export is provided."""
    rng = np.random.default_rng(seed)
    moneyness = rng.uniform(0.75, 1.25, n_samples)
    maturity = rng.uniform(0.08, 1.5, n_samples)
    v0 = rng.uniform(0.02, 0.12, n_samples)
    kappa = rng.uniform(1.0, 4.0, n_samples)
    theta = rng.uniform(0.02, 0.12, n_samples)
    xi = rng.uniform(0.15, 0.6, n_samples)
    rho = rng.uniform(-0.85, -0.2, n_samples)

    # Smooth parametric proxy for implied vol surface (replace with Bloomberg IV)
    iv = (
        np.sqrt(theta)
        + 0.08 * (1.0 - moneyness) ** 2
        + 0.04 * np.abs(rho) * (moneyness - 1.0)
        + 0.02 / np.sqrt(maturity + 0.1)
        + rng.normal(0.0, 0.005, n_samples)
    )
    iv = np.clip(iv, 0.05, 1.2)

    return pd.DataFrame(
        {
            "moneyness": moneyness,
            "maturity": maturity,
            "v0": v0,
            "kappa": kappa,
            "theta": theta,
            "xi": xi,
            "rho": rho,
            "iv": iv,
        }
    )


def fit_surrogate(df: pd.DataFrame) -> tuple[XGBRegressor, dict[str, float]]:
    features = ["moneyness", "maturity", "v0", "kappa", "theta", "xi", "rho"]
    X = df[features]
    y = df["iv"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)

    metrics = {
        "r2": float(r2_score(y_te, preds)),
        "rmse_vol": float(np.sqrt(mean_squared_error(y_te, preds))),
    }
    return model, metrics


def calibrate_lbfgsb(model: XGBRegressor, market_grid: pd.DataFrame) -> np.ndarray:
    """Fast surrogate-based L-BFGS-B calibration on (moneyness, maturity, target_iv)."""
    x0 = np.array([0.04, 2.0, 0.05, 0.3, -0.6], dtype=float)
    bounds = [(0.005, 0.5), (0.1, 10.0), (0.005, 0.5), (0.05, 1.5), (-0.95, -0.05)]

    def loss(params: np.ndarray) -> float:
        v0, kappa, theta, xi, rho = params
        X_q = pd.DataFrame(
            {
                "moneyness": market_grid["moneyness"].to_numpy(),
                "maturity": market_grid["maturity"].to_numpy(),
                "v0": v0,
                "kappa": kappa,
                "theta": theta,
                "xi": xi,
                "rho": rho,
            }
        )
        pred_iv = model.predict(X_q)
        return float(np.mean((pred_iv - market_grid["iv"].to_numpy()) ** 2))

    res = minimize(loss, x0=x0, method="L-BFGS-B", bounds=bounds)
    return res.x


def main() -> None:
    parser = argparse.ArgumentParser(description="NTU ML Options Pricer & Surrogate Calibration")
    parser.add_argument("--data", type=Path, default=None, help="Optional CSV with Bloomberg IV surface")
    args = parser.parse_args()

    if args.data and args.data.exists():
        df = pd.read_csv(args.data)
    else:
        df = generate_synthetic_surface()

    model, metrics = fit_surrogate(df)
    print(f"Surrogate OOS R2: {metrics['r2']:.4f} | RMSE (vol): {metrics['rmse_vol']:.4f}")

    # Demo calibration on a subset
    sample_grid = df[["moneyness", "maturity", "iv"]].head(50)
    params_hat = calibrate_lbfgsb(model, sample_grid)
    names = ["v0", "kappa", "theta", "xi", "rho"]
    print("Calibrated parameters (L-BFGS-B):", dict(zip(names, np.round(params_hat, 4))))

    # Demo MC Heston call
    mc_price = heston_mc_call(
        s0=100.0, k=105.0, t=0.5, r=0.02, v0=params_hat[0],
        kappa=params_hat[1], theta=params_hat[2], xi=params_hat[3], rho=params_hat[4],
    )
    print(f"Sample Heston MC call price: {mc_price:.4f}")


if __name__ == "__main__":
    main()