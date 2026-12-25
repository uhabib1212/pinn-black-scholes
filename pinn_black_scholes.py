"""
PINN for Black-Scholes European Call Option Pricing
Solves the Black-Scholes PDE with a Physics-Informed Neural Network
and validates against the analytical solution.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import norm

# Parameters
S_max = 200.0
T = 1.0
K = 100.0
r = 0.05
sigma = 0.2

n_collocation = 4000
n_boundary = 400
epochs = 2500
lr = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

def black_scholes_call(S, t, K, r, sigma, T):
    S = np.asarray(S, dtype=float)
    t = np.asarray(t, dtype=float)
    tau = np.maximum(T - t, 1e-8)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    price = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    price = np.where(tau < 1e-6, np.maximum(S - K, 0.0), price)
    return price

class PINN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1)
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

def generate_data():
    S_int = np.random.uniform(1, S_max, n_collocation)
    t_int = np.random.uniform(0, T, n_collocation)
    S_b0 = np.zeros(n_boundary // 2)
    t_b0 = np.random.uniform(0, T, n_boundary // 2)
    S_bmax = np.full(n_boundary // 2, S_max)
    t_bmax = np.random.uniform(0, T, n_boundary // 2)
    S_term = np.random.uniform(1, S_max, n_boundary)
    t_term = np.full(n_boundary, T)
    data = {
        "interior": (S_int, t_int),
        "boundary_0": (S_b0, t_b0),
        "boundary_max": (S_bmax, t_bmax),
        "terminal": (S_term, t_term),
    }
    np.savez("data/training_points.npz",
             interior=np.column_stack([S_int, t_int]),
             boundary_0=np.column_stack([S_b0, t_b0]),
             boundary_max=np.column_stack([S_bmax, t_bmax]),
             terminal=np.column_stack([S_term, t_term]))
    return data

def pde_residual(model, S, t):
    S = S.requires_grad_(True)
    t = t.requires_grad_(True)
    x = torch.cat([S, t], dim=1)
    V = model(x)
    dV_dt = torch.autograd.grad(V, t, grad_outputs=torch.ones_like(V), create_graph=True)[0]
    dV_dS = torch.autograd.grad(V, S, grad_outputs=torch.ones_like(V), create_graph=True)[0]
    d2V_dS2 = torch.autograd.grad(dV_dS, S, grad_outputs=torch.ones_like(dV_dS), create_graph=True)[0]
    residual = dV_dt + 0.5 * sigma**2 * S**2 * d2V_dS2 + r * S * dV_dS - r * V
    return residual

def train():
    model = PINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    data = generate_data()
    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        S_i = torch.tensor(data["interior"][0], dtype=torch.float32, device=device).view(-1, 1)
        t_i = torch.tensor(data["interior"][1], dtype=torch.float32, device=device).view(-1, 1)
        loss_pde = torch.mean(pde_residual(model, S_i, t_i)**2)

        S_0 = torch.tensor(data["boundary_0"][0], dtype=torch.float32, device=device).view(-1, 1)
        t_0 = torch.tensor(data["boundary_0"][1], dtype=torch.float32, device=device).view(-1, 1)
        loss_b0 = torch.mean(model(torch.cat([S_0, t_0], 1))**2)

        S_m = torch.tensor(data["boundary_max"][0], dtype=torch.float32, device=device).view(-1, 1)
        t_m = torch.tensor(data["boundary_max"][1], dtype=torch.float32, device=device).view(-1, 1)
        V_m = model(torch.cat([S_m, t_m], 1))
        target_m = S_m - K * torch.exp(-r * (T - t_m))
        loss_bm = torch.mean((V_m - target_m)**2)

        S_t = torch.tensor(data["terminal"][0], dtype=torch.float32, device=device).view(-1, 1)
        t_t = torch.tensor(data["terminal"][1], dtype=torch.float32, device=device).view(-1, 1)
        V_t = model(torch.cat([S_t, t_t], 1))
        payoff = torch.maximum(S_t - K, torch.zeros_like(S_t))
        loss_term = torch.mean((V_t - payoff)**2)

        loss = loss_pde + loss_b0 + loss_bm + loss_term
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1:4d} | Loss: {loss.item():.6e}")

    torch.save(model.state_dict(), "models/pinn_bs.pth")
    np.save("data/loss_history.npy", np.array(history))
    return model, history

def evaluate(model):
    model.eval()
    S_grid = np.linspace(1, S_max, 80)
    t_grid = np.linspace(0, T, 40)
    S_mesh, t_mesh = np.meshgrid(S_grid, t_grid)
    S_flat = S_mesh.ravel()
    t_flat = t_mesh.ravel()
    with torch.no_grad():
        x = torch.tensor(np.column_stack([S_flat, t_flat]), dtype=torch.float32, device=device)
        V_pred = model(x).cpu().numpy().ravel()
    V_true = black_scholes_call(S_flat, t_flat, K, r, sigma, T)
    error = np.abs(V_pred - V_true)
    print(f"\nMean Absolute Error: {error.mean():.4f}")
    print(f"Max Absolute Error:  {error.max():.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    loss_hist = np.load("data/loss_history.npy")
    axes[0].semilogy(loss_hist)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    idx = np.argmin(np.abs(t_grid))
    axes[1].plot(S_grid, V_pred.reshape(len(t_grid), -1)[idx], label="PINN", lw=2)
    axes[1].plot(S_grid, V_true.reshape(len(t_grid), -1)[idx], "--", label="Analytical")
    axes[1].set_title("Call Price (t=0)")
    axes[1].set_xlabel("Underlying Price S")
    axes[1].legend()

    err_grid = error.reshape(len(t_grid), len(S_grid))
    im = axes[2].contourf(S_mesh, t_mesh, err_grid, levels=20, cmap="hot")
    axes[2].set_title("Absolute Error")
    axes[2].set_xlabel("S")
    axes[2].set_ylabel("Time t")
    plt.colorbar(im, ax=axes[2])
    plt.tight_layout()
    plt.savefig("data/results.png", dpi=150)
    print("Saved data/results.png")
    plt.close()

if __name__ == "__main__":
    print("Training PINN for Black-Scholes...")
    model, _ = train()
    print("\nEvaluating...")
    evaluate(model)
    print("\nFinished. Model: models/pinn_bs.pth")
