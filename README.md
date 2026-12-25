# PINN for Black-Scholes Option Pricing

Physics-Informed Neural Network (PINN) for solving the Black-Scholes PDE and pricing European call options.

Demonstrates transferable skills from scientific ML (PINNs, numerical PDEs, inverse problems) to quantitative finance: option pricing, model validation, and PDE solvers.

## Skills Demonstrated
- Physics-Informed Neural Networks (PINNs)
- Solving PDEs with deep learning
- Option pricing under Black-Scholes
- Comparison against closed-form solution
- PyTorch, NumPy, Matplotlib

## Quick Start
```bash
pip install -r requirements.txt
python pinn_black_scholes.py
```

The script generates collocation points, trains the PINN, compares to the analytical formula, and saves plots + model weights.

## Output
- `data/results.png` — loss curve, price comparison, error heatmap
- `models/pinn_bs.pth` — trained model
- Console metrics (mean/max absolute error)
