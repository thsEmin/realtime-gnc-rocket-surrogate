import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Physics Constants
RHO_0 = 1.225
SCALE_HEIGHT = 8500.0
G_0 = 9.81
DRAG_COEFF = 0.5
AREA = 10.75
ISP = 300.0
DRY_MASS = 25000.0
MAX_THRUST = 7.6e6


def simulate_flight_rk4(control_inputs, initial_state, wind_speed):
    """RK4 simulation using 2 control variables: pitch and throttle."""
    x, y, vx, vy, m = initial_state
    dt = 0.5

    # Unpack 2 control variables
    pitch, throttle = control_inputs[0], control_inputs[1]
    effective_thrust = MAX_THRUST * np.clip(throttle, 0.4, 1.0)

    for _ in range(100):  # 50-second trajectory horizon
        if m <= DRY_MASS or y <= 0:
            break

        def derivatives(cur_x, cur_y, cur_vx, cur_vy, cur_m):
            v_rel_x = cur_vx - wind_speed
            v_rel = np.hypot(v_rel_x, cur_vy)
            rho = RHO_0 * np.exp(-max(0, cur_y) / SCALE_HEIGHT)
            drag = 0.5 * rho * (v_rel**2) * DRAG_COEFF * AREA

            drag_x = -drag * (v_rel_x / v_rel) if v_rel > 1e-5 else 0
            drag_y = -drag * (cur_vy / v_rel) if v_rel > 1e-5 else 0

            thrust_x = effective_thrust * np.cos(pitch)
            thrust_y = effective_thrust * np.sin(pitch)

            ax = (thrust_x + drag_x) / cur_m
            ay = (thrust_y + drag_y - cur_m * G_0) / cur_m
            mdot = -effective_thrust / (ISP * G_0)
            return cur_vx, cur_vy, ax, ay, mdot

        # Runge-Kutta 4th Order Integration
        k1_vx, k1_vy, k1_ax, k1_ay, k1_m = derivatives(x, y, vx, vy, m)
        k2_vx, k2_vy, k2_ax, k2_ay, k2_m = derivatives(
            x + 0.5 * dt * k1_vx,
            y + 0.5 * dt * k1_vy,
            vx + 0.5 * dt * k1_ax,
            vy + 0.5 * dt * k1_ay,
            m + 0.5 * dt * k1_m,
        )
        k3_vx, k3_vy, k3_ax, k3_ay, k3_m = derivatives(
            x + 0.5 * dt * k2_vx,
            y + 0.5 * dt * k2_vy,
            vx + 0.5 * dt * k2_ax,
            vy + 0.5 * dt * k2_ay,
            m + 0.5 * dt * k2_m,
        )
        k4_vx, k4_vy, k4_ax, k4_ay, k4_m = derivatives(
            x + dt * k3_vx,
            y + dt * k3_vy,
            vx + dt * k3_ax,
            vy + dt * k3_ay,
            m + dt * k3_m,
        )

        x += (dt / 6.0) * (k1_vx + 2 * k2_vx + 2 * k3_vx + k4_vx)
        y += (dt / 6.0) * (k1_vy + 2 * k2_vy + 2 * k3_vy + k4_vy)
        vx += (dt / 6.0) * (k1_ax + 2 * k2_ax + 2 * k3_ax + k4_ax)
        vy += (dt / 6.0) * (k1_ay + 2 * k2_ay + 2 * k3_ay + k4_ay)
        m += (dt / 6.0) * (k1_m + 2 * k2_m + 2 * k3_m + k4_m)

    return x, y, vx, vy, m


def trajectory_cost(controls, initial_state, wind_speed, target_x=0.0):
    final_x, final_y, final_vx, final_vy, final_m = simulate_flight_rk4(
        controls, initial_state, wind_speed
    )
    # Penalty for missing target landing pad (x=0) and fuel consumption
    return (final_x - target_x) ** 2 - (final_m * 0.1)


def generate_dataset(num_samples=30000):
    data = []
    print(f"Generating {num_samples} trajectory samples (2 Outputs)...")

    for i in range(num_samples):
        altitude = np.random.uniform(5000, 25000)
        downrange = np.random.uniform(-3000, 3000)
        vx = np.random.uniform(-100, 100)
        vy = np.random.uniform(150, 600)
        mass = np.random.uniform(50000, 110000)
        wind_shear = np.random.uniform(0, 60.0)

        initial_state = [downrange, altitude, vx, vy, mass]

        # Initial guesses & bounds for [pitch, throttle]
        initial_guess = [np.radians(80.0), 0.85]
        bounds = [(np.radians(10.0), np.radians(100.0)), (0.4, 1.0)]

        res = minimize(
            trajectory_cost,
            initial_guess,
            args=(initial_state, wind_shear),
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": 100},
        )

        opt_pitch, opt_throttle = res.x[0], res.x[1]
        data.append(
            [
                altitude,
                downrange,
                vx,
                vy,
                mass,
                wind_shear,
                opt_pitch,
                opt_throttle,
            ]
        )

        if (i + 1) % 500 == 0:
            print(f"Progress: {i + 1}/{num_samples} samples generated.")

    columns = [
        "altitude",
        "downrange",
        "vx",
        "vy",
        "mass",
        "wind_shear",
        "optimal_pitch",
        "optimal_throttle",
    ]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv("rocket_trajectory_dataset.csv", mode="w", index=False)
    print(f"Done! Successfully generated all {len(df)} samples.")
    return df


if __name__ == "__main__":
    generate_dataset(num_samples=30000)