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

## Sample Results

After training (2,500 epochs on CPU):

| Metric | Value |
|--------|-------|
| Mean Absolute Error | ~1.07 |
| Max Absolute Error | ~10.65 |

Running the script produces `data/results.png` with three panels:
- Training loss curve
- Call price at t=0 (PINN vs analytical Black-Scholes)
- Absolute error heatmap

## Output Files
- `data/results.png` — loss curve, price comparison, error heatmap
- `models/pinn_bs.pth` — trained model
- `data/loss_history.npy` — loss values

## Notes
Suitable as a portfolio project for quantitative analyst / model risk roles. Easily extensible to American options, local volatility, or inverse problems (calibrating volatility from market prices).
