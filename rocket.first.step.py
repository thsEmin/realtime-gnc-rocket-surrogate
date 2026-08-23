import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# --- 1. SIMULATION SETUP ---
RHO_0 = 1.225         # Sea-level density (kg/m^3)
SCALE_HEIGHT = 8500.0 # Scale height (m)
G_0 = 9.81            # Gravity (m/s^2)

DRAG_COEFF = 0.5      # Drag coefficient (Cd)
AREA = 10.75          # Cross-sectional area (m^2)
ISP = 300.0           # Specific impulse (s)
DRY_MASS = 25000.0    # Dry mass (kg)
WET_MASS = 120000.0   # Total mass (kg)
MAX_THRUST = 7.6e6    # Max engine thrust (N)

def atmospheric_density(altitude):
    return RHO_0 * np.exp(-max(0, altitude) / SCALE_HEIGHT)

def jetstream_wind_profile(altitude):
    if 8000 <= altitude <= 14000:
        return 45.0  # 45 m/s jetstream crosswind shear
    return 5.0

def linear_pitch_program(t, altitude):
    throttle = 1.0 if t < 150 else 0.0  # Main engine cutoff at t=150s
    if altitude < 1000:
        pitch = np.radians(90.0)
    elif altitude > 50000:
        pitch = np.radians(20.0)
    else:
        fraction = (altitude - 1000) / (50000 - 1000)
        pitch = np.radians(90.0 - fraction * 70.0)
    return throttle, pitch

def rocket_dynamics(t, state):
    x, y, vx, vy, m = state
    if y <= 0 and vy < 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    throttle, pitch_angle = linear_pitch_program(t, y)
    wind_x = jetstream_wind_profile(y)

    if m <= DRY_MASS or throttle <= 0:
        thrust = 0.0
        mdot = 0.0
    else:
        thrust = throttle * MAX_THRUST
        mdot = -thrust / (ISP * G_0)

    v_rel_x = vx - wind_x
    v_rel_y = vy
    v_rel = np.hypot(v_rel_x, v_rel_y)

    rho = atmospheric_density(y)
    drag_mag = 0.5 * rho * (v_rel**2) * DRAG_COEFF * AREA

    if v_rel > 1e-5:
        drag_x = -drag_mag * (v_rel_x / v_rel)
        drag_y = -drag_mag * (v_rel_y / v_rel)
    else:
        drag_x, drag_y = 0.0, 0.0

    thrust_x = thrust * np.cos(pitch_angle)
    thrust_y = thrust * np.sin(pitch_angle)

    ax = (thrust_x + drag_x) / m
    ay = (thrust_y + drag_y - m * G_0) / m

    return [vx, vy, ax, ay, mdot]

# --- 2. EXECUTE SIMULATION ---
initial_state = [0.0, 0.0, 0.0, 0.0, WET_MASS]
t_span = (0.0, 180.0)
t_eval = np.linspace(t_span[0], t_span[1], 1000)

sol = solve_ivp(
    fun=rocket_dynamics,
    t_span=t_span,
    y0=initial_state,
    t_eval=t_eval,
    method='RK45'
)

# Extract trajectory variables
t = sol.t
x, y = sol.y[0] / 1000.0, sol.y[1] / 1000.0  # Convert to km
vx, vy = sol.y[2], sol.y[3]
v_total = np.hypot(vx, vy)
mass = sol.y[4] / 1000.0                      # Convert to metric tons

pitches = [np.degrees(linear_pitch_program(ti, yi * 1000)[1]) for ti, yi in zip(t, y)]

# --- 3. AEROSPACE MISSION CONTROL DASHBOARD ---
plt.style.use('dark_background')
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('3-DoF Rocket Flight Telemetry Dashboard', fontsize=16, fontweight='bold', color='#00ffcc')

# Subplot 1: 2D Spatial Trajectory
axs[0, 0].plot(x, y, color='#00ffcc', linewidth=2.5, label='Flight Path')
axs[0, 0].axhspan(8, 14, color='#ff0055', alpha=0.15, label='Jetstream Shear Layer (8-14 km)')
axs[0, 0].set_title('2D Trajectory Profile (Downrange vs Altitude)')
axs[0, 0].set_xlabel('Downrange Distance (km)')
axs[0, 0].set_ylabel('Altitude (km)')
axs[0, 0].grid(True, linestyle='--', alpha=0.3)
axs[0, 0].legend(loc='upper left')

# Subplot 2: Velocity Components
axs[0, 1].plot(t, v_total, color='#ffcc00', linewidth=2, label='Total Velocity')
axs[0, 1].plot(t, vx, color='#00bfff', linestyle='--', label='Horizontal (Vx)')
axs[0, 1].plot(t, vy, color='#ff5500', linestyle='--', label='Vertical (Vy)')
axs[0, 1].set_title('Velocity Components vs Time')
axs[0, 1].set_xlabel('Time (s)')
axs[0, 1].set_ylabel('Velocity (m/s)')
axs[0, 1].grid(True, linestyle='--', alpha=0.3)
axs[0, 1].legend(loc='upper left')

# Subplot 3: Altitude & Pitch Angle
ax3_twin = axs[1, 0].twinx()
p1 = axs[1, 0].plot(t, y, color='#33ff33', linewidth=2, label='Altitude (km)')
p2 = ax3_twin.plot(t, pitches, color='#ff66cc', linestyle=':', linewidth=2, label='Pitch Angle (°)')
axs[1, 0].set_title('Altitude & Pitch Attitude Program')
axs[1, 0].set_xlabel('Time (s)')
axs[1, 0].set_ylabel('Altitude (km)', color='#33ff33')
ax3_twin.set_ylabel('Pitch Angle (°)', color='#ff66cc')
axs[1, 0].grid(True, linestyle='--', alpha=0.3)

# Subplot 4: Mass Depletion Profile
axs[1, 1].plot(t, mass, color='#ff3333', linewidth=2.5, label='Rocket Mass')
axs[1, 1].axhline(DRY_MASS / 1000.0, color='#aaaaaa', linestyle='--', label='Dry Mass Threshold')
axs[1, 1].set_title('Mass Consumption (Fuel Depletion)')
axs[1, 1].set_xlabel('Time (s)')
axs[1, 1].set_ylabel('Total Mass (Metric Tons)')
axs[1, 1].grid(True, linestyle='--', alpha=0.3)
axs[1, 1].legend(loc='upper right')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()