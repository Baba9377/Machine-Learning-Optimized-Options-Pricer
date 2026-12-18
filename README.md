# ML-Optimized Options Pricer (NTU Project)

Prototype pipeline for European/Heston option pricing and **XGBoost surrogate calibration** using **L-BFGS-B**[cite: 5].

## Overview
- **Pricing baselines:** Black–Scholes analytical helper and Monte Carlo Heston European call simulator.
- **Surrogate modeling:** XGBoost regressor trained to approximate implied volatility surfaces across strikes/maturities and model parameters.
- **Calibration:** Bounded `L-BFGS-B` optimization against a target volatility grid.

## Usage
```bash
pip install -r requirements.txt
python options_pricer_surrogate.py
# Or with your own exported surface CSV:
python options_pricer_surrogate.py --data bloomberg_iv_surface.csv