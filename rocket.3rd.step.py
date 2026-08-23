import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- 1. LOAD AND PREPROCESS DATASET ---
df = pd.read_csv("rocket_trajectory_dataset.csv")

X = df[
    ["altitude", "downrange", "vx", "vy", "mass", "wind_shear"]
].values.astype(np.float32)
y = df[["optimal_pitch", "optimal_throttle"]].values.astype(np.float32)

# Compute normalization statistics
X_mean, X_std = X.mean(axis=0), X.std(axis=0) + 1e-8
y_mean, y_std = y.mean(axis=0), y.std(axis=0) + 1e-8

X_norm = (X - X_mean) / X_std
y_norm = (y - y_mean) / y_std

# Save normalization parameters
np.savez(
    "norm_params.npz", X_mean=X_mean, X_std=X_std, y_mean=y_mean, y_std=y_std
)

# Shuffle indices before splitting to prevent trend bias
indices = np.arange(len(X))
np.random.seed(42)
np.random.shuffle(indices)

split = int(0.8 * len(X))
train_idx, val_idx = indices[:split], indices[split:]

X_train, X_val = torch.tensor(X_norm[train_idx]), torch.tensor(X_norm[val_idx])
y_train, y_val = torch.tensor(y_norm[train_idx]), torch.tensor(y_norm[val_idx])

train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=64, shuffle=True
)


# --- 2. OPTIMIZED SURROGATE ARCHITECTURE ---
class RocketSurrogateMLP(nn.Module):

    def __init__(self):
        super(RocketSurrogateMLP, self).__init__()
        # Expanded capacity without Dropout to avoid underfitting
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


model = RocketSurrogateMLP()
criterion = nn.MSELoss()

# Light L2 weight decay to maintain smooth control curves without restricting capacity
optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

# Cosine Annealing learning rate schedule for optimal loss minimization
epochs = 200
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=epochs, eta_min=1e-5
)

# --- 3. TRAIN WITH BEST MODEL CHECKPOINTING ---
best_val_loss = float("inf")
best_model_weights = None

print("Training Optimized Neural Surrogate Model...")

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * inputs.size(0)

    train_loss /= len(X_train)

    # Validation evaluation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val).item()

    scheduler.step()

    # Save best checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_weights = model.state_dict().copy()

    if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
        print(
            f"Epoch {epoch+1:03d}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Best Val Loss: {best_val_loss:.6f}"
        )

# Restore best weights
if best_model_weights is not None:
    model.load_state_dict(best_model_weights)

# --- 4. EXPORT TO ONNX FOR ULTRA-LOW LATENCY ---
model.eval()
dummy_input = torch.randn(1, 6, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy_input,
    "rocket_surrogate.onnx",
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=["flight_state"],
    output_names=["predicted_controls"],
    dynamic_axes={
        "flight_state": {0: "batch_size"},
        "predicted_controls": {0: "batch_size"},
    },
)

print(
    f"\nOptimal model saved to 'rocket_surrogate.onnx' with Best Val Loss: {best_val_loss:.6f}!"
)