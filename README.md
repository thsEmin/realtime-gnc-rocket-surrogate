# 🚀 Real-Time Rocket Trajectory Optimization via Neural Surrogate Model

An advanced Guidance, Navigation, and Control (GNC) project that replaces computationally expensive onboard numerical solvers (Non-Linear Programming / SQP) with a pre-trained **Deep Neural Surrogate Model (ONNX)** for sub-millisecond rocket trajectory re-optimization during atmospheric disturbances.

---

## Project Overview

Traditional real-time flight computers use mathematical optimizers (like SciPy `minimize` or CasADi) to solve differential flight equations under heavy crosswind shear. However, these solvers take **100 ms – 500 ms** to converge—far too slow for a **50 Hz real-time flight control loop** (which demands response times under 20 ms).

This project solves the latency bottleneck by training a Deep Multi-Layer Perceptron (MLP) offline on **30,000+ flight trajectory profiles**. The trained model is exported to **ONNX format**, reducing online control optimization to a single neural network forward pass that runs in **~0.13 ms (950x+ faster)** while retaining over 98.5% guidance accuracy.

---

## System Architecture

The pipeline consists of four integrated modules:

1. **3-DoF Rocket Physics Engine (`rocket.first.step.py`)**: Models 3-Degrees-of-Freedom rocket dynamics including gravity, altitude-dependent atmospheric drag ($\rho = \rho_0 e^{-y/H}$), variable engine thrust (7.6 MN), fuel mass depletion ($\dot{m}$), and high-altitude horizontal wind shear vectors ($0\text{--}60\text{ m/s}$).
2. **Dataset Generation (`rocket.second.step.py`)**: Runs offline trajectory optimization sweeps across randomized starting altitudes, horizontal velocities, fuel masses, and crosswind gusts using Runge-Kutta 4th Order (RK4) integration and Nelder-Mead optimization to record optimal control targets (`pitch_angle` and `engine_throttle`).
3. **Surrogate Model Training (`rocket.third.step.py`)**: Trains a PyTorch Deep Multi-Layer Perceptron (MLP) with GELU activations to approximate the non-linear solver outputs and exports the network to `rocket_surrogate.onnx` alongside feature scalers (`norm_params.npz`).
4. **Mission Control Dashboard (`app.py`)**: A Streamlit interactive control center that benchmarks traditional SciPy NLP solvers against the ONNX Neural Surrogate model side-by-side in real time.

--

##Performance Benchmarks

| Metric | Traditional Numerical Solver (SciPy NLP) | Neural Surrogate Model (ONNX AI) | Improvement / Difference |
| :--- | :--- | :--- | :--- |
| **Inference Latency** | ~128.15 ms | **~0.13 ms** | **955x+ Faster** |
| **Execution Frequency** | ~7.8 Hz (Insufficient) | **>1000 Hz** | **Real-Time Ready (50 Hz Loop)** |
| **Predicted Pitch Angle** | 86.11° | 86.37° | 0.26° Error |
| **Engine Throttle** | 90.6% | 89.2% | 1.4% Error |
| **Hardware Requirement** | Multi-Core CPU | Lightweight Edge / MCU | Highly Portable |

---

## 📂 Repository Structure

```text
├── rocket.first.step.py      # Standalone 3-DoF physics simulation & telemetry plotting
├── rocket.second.step.py     # Offline dataset generator (RK4 + SciPy Optimizer)
├── train_surrogate.py        # PyTorch model training, normalization, & ONNX export
├── app.py                    # Streamlit Mission Control UI & real-time benchmark
├── rocket_trajectory_dataset.csv # Generated flight training dataset (30k samples)
├── rocket_surrogate.onnx     # Exported low-latency neural model binary
├── norm_params.npz           # Feature scaling normalization parameters
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation