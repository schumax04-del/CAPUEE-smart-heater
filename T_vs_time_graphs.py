import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ============================================================
# 1. CONFIGURATION & DATA LOADING
# ============================================================

# Default path (can also pass a custom file path via command line: python T_vs_time_graphs.py path/to/data.txt)
DEFAULT_TXT_FILE = r"C:\Users\schum\OneDrive\Dokumente\M2\Control\kettle_temperature.txt"
TXT_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_TXT_FILE)

# Fallback: if the exact filename is not found, search the same folder (or current folder) for matching .txt/.csv logs
if not TXT_FILE.exists():
    search_dirs = [TXT_FILE.parent, Path.cwd()] if TXT_FILE.parent.exists() else [Path.cwd()]
    candidates = []
    for d in search_dirs:
        candidates.extend(sorted(d.glob("*kettle*.txt")) + sorted(d.glob("*kettle*.csv")))
    if candidates:
        TXT_FILE = candidates[0]
        print(f"Note: Default file not found; using {TXT_FILE}")
    else:
        raise FileNotFoundError(
            f"Data file not found: {TXT_FILE}\n"
            f"Pass the file path as an argument, e.g.: python T_vs_time_graphs.py your_data.txt"
        )

OUTPUT_PNG = TXT_FILE.with_name("kettle_fitted_equations.png")

WATER_MASS_KG = 1.000       # Exact water mass in kg (1 L ≈ 1.0 kg)
CP_WATER = 4186.0           # Specific heat capacity of water (J / (kg * K))
MAINS_VOLTAGE_V = 230.0     # Mains voltage (V) used to compute active power P_elec = V * I (cos(phi) ≈ 1)
FLOW_THRESHOLD_A = 0.2      # Current threshold (A) indicating heater is ON (matches ESP32 firmware)
INERTIA_SKIP_S = 20.0       # Seconds to skip after switching to avoid element thermal lag

C_WATER = WATER_MASS_KG * CP_WATER  # Thermal capacitance (J/K)


def load_experiment_data(filepath: Path) -> tuple[pd.DataFrame, bool]:
    """
    Loads 3-column (time_s, temp_c, current_a) or 4-column (time_s, water_temp_c, kettle_body_temp_c, current_a)
    data robustly, handling commented headers (#), CSV/TSV/whitespace delimiters, and headerless logs.
    """
    # Inspect non-empty lines to detect commented headers vs. raw numeric rows
    raw_lines = [ln.strip() for ln in filepath.read_text(encoding="utf-8-sig", errors="ignore").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"The file {filepath} is empty.")

    # Read data ignoring '#' comment lines
    df = pd.read_csv(filepath, sep=None, engine="python", comment="#", header=None, encoding="utf-8-sig")

    # Drop first row if it contains text headers (non-numeric)
    first_row_numeric = pd.to_numeric(df.iloc[0], errors="coerce")
    if first_row_numeric.isna().any():
        raw_headers = [str(c).strip().lower() for c in df.iloc[0]]
        df = df.iloc[1:].reset_index(drop=True)
    else:
        # Check if the last '#' comment line before data was actually a column header
        raw_headers = None
        for ln in raw_lines:
            if ln.startswith("#"):
                candidate = ln.lstrip("#").strip()
                if any(k in candidate.lower() for k in ("time", "temp", "curr", "t_")):
                    raw_headers = [c.strip().lower() for c in candidate.replace(";", ",").replace("\t", ",").split(",")]
            else:
                break

    # Convert all cells to numeric and drop any malformed rows
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all").reset_index(drop=True)
    df = df.dropna(axis=1, how="all")

    n_cols = df.shape[1]
    if n_cols == 3:
        # 3-column setup: outer-wall temperature is treated directly as water temperature
        df.columns = ["time_s", "water_temp_c", "current_a"]
        df["kettle_body_temp_c"] = df["water_temp_c"]
        has_separate_body = False
    elif n_cols >= 4:
        df = df.iloc[:, :4]
        df.columns = ["time_s", "water_temp_c", "kettle_body_temp_c", "current_a"]
        has_separate_body = not np.allclose(df["water_temp_c"], df["kettle_body_temp_c"], atol=1e-4)
    else:
        raise ValueError(f"Expected 3 or 4 numeric columns in {filepath}, but found {n_cols}.")

    df = df.dropna().sort_values("time_s").reset_index(drop=True)
    if len(df) < 10:
        raise ValueError(f"Not enough valid numeric rows ({len(df)}) in {filepath} to fit curves.")

    return df, has_separate_body


df, has_separate_body = load_experiment_data(TXT_FILE)

t_sec = df["time_s"].to_numpy(dtype=float)
T_water = df["water_temp_c"].to_numpy(dtype=float)
T_body = df["kettle_body_temp_c"].to_numpy(dtype=float)
I_amp = df["current_a"].to_numpy(dtype=float)

# ============================================================
# 2. DETECT HEATING & COOLING WINDOWS FROM CURRENT
# ============================================================

heating_mask = I_amp > FLOW_THRESHOLD_A
if not np.any(heating_mask):
    raise ValueError(
        f"No heating phase detected (no rows with current > {FLOW_THRESHOLD_A} A). "
        f"Max current in file is {np.max(I_amp):.3f} A."
    )

# Identify the contiguous main heating block (handles noise spikes or multiple pulses cleanly)
on_indices = np.flatnonzero(heating_mask)
splits = np.where(np.diff(on_indices) > 1)[0] + 1
blocks = np.split(on_indices, splits)
main_heat_block = max(blocks, key=len)  # Longest continuous ON period

t_heat_start = float(t_sec[main_heat_block[0]])
t_heat_end = float(t_sec[main_heat_block[-1]])
mean_current_a = float(np.mean(I_amp[main_heat_block]))
P_elec_w = MAINS_VOLTAGE_V * mean_current_a

# Pre-heating ambient estimate from initial temperature before heater turns ON
pre_mask = t_sec < t_heat_start
T_amb_init = float(np.mean(T_water[pre_mask])) if np.any(pre_mask) else float(np.min(T_water))

# ============================================================
# 3. FIT COOLING & HEATING EQUATIONS FOR WATER TEMPERATURE
# ============================================================

# --- A. Passive Cooling Fit: T(t) = T_amb + (T0 - T_amb) * exp(-(UA / C) * (t - t0)) ---
cool_fit_mask = t_sec >= (t_heat_end + INERTIA_SKIP_S)
if np.sum(cool_fit_mask) < 5:
    # Fallback if cooling window is short: skip less inertia time
    cool_fit_mask = t_sec > t_heat_end
if np.sum(cool_fit_mask) < 5:
    raise ValueError("Not enough data points after heater shutoff to fit the cooling curve.")

t_cool = t_sec[cool_fit_mask]
T_cool = T_water[cool_fit_mask]
t0_cool = float(t_cool[0])

def cooling_model(t, ua, t_amb, t0_val):
    return t_amb + (t0_val - t_amb) * np.exp(-(ua / C_WATER) * (t - t0_cool))

# Ensure initial guesses strictly lie inside bounds
t_amb_guess = float(np.clip(T_amb_init, 5.1, 44.9))
t0_cool_guess = float(np.clip(T_cool[0], 10.1, 109.9))

popt_cool, _ = curve_fit(
    cooling_model,
    t_cool,
    T_cool,
    p0=[2.0, t_amb_guess, t0_cool_guess],
    bounds=([0.01, 5.0, 10.0], [50.0, 45.0, 110.0]),
    maxfev=10000,
)
UA_W_K, T_amb_fit, T0_cool_fit = popt_cool
tau_cool_s = C_WATER / UA_W_K

# --- B. Active Heating Fit: T(t) = T_inf + (T0 - T_inf) * exp(-(UA / C) * (t - t0)) ---
heat_fit_mask = (t_sec >= (t_heat_start + INERTIA_SKIP_S)) & (t_sec <= t_heat_end)
if np.sum(heat_fit_mask) < 5:
    # Fallback for short heating pulses
    heat_fit_mask = (t_sec >= t_heat_start) & (t_sec <= t_heat_end)
if np.sum(heat_fit_mask) < 5:
    raise ValueError("Not enough data points during heating to fit the heating curve.")

t_heat = t_sec[heat_fit_mask]
T_heat = T_water[heat_fit_mask]
t0_heat = float(t_heat[0])

def heating_model(t, eff, t0_val):
    t_inf = T_amb_fit + (eff * P_elec_w) / UA_W_K
    return t_inf + (t0_val - t_inf) * np.exp(-(UA_W_K / C_WATER) * (t - t0_heat))

t0_heat_guess = float(np.clip(T_heat[0], 5.1, 99.9))

popt_heat, _ = curve_fit(
    heating_model,
    t_heat,
    T_heat,
    p0=[0.90, t0_heat_guess],
    bounds=([0.05, 5.0], [1.20, 100.0]),
    maxfev=10000,
)
HEATER_EFF, T0_heat_fit = popt_heat
T_asymp_heat = T_amb_fit + (HEATER_EFF * P_elec_w) / UA_W_K

# --- C. Kettle Body Passive Cooling Fit (only if separate body temperature column exists) ---
if has_separate_body:
    body_peak_idx = int(np.argmax(T_body))
    t_body_cool = t_sec[body_peak_idx:]
    T_body_cool = T_body[body_peak_idx:]
    t0_body = float(t_body_cool[0])

    def body_cooling_model(t, k_body, t0_b):
        return T_amb_fit + (t0_b - T_amb_fit) * np.exp(-k_body * (t - t0_body))

    k_guess = float(np.clip(1.0 / tau_cool_s, 1e-5, 0.99))
    t0_body_guess = float(np.clip(T_body_cool[0], 10.1, 109.9))

    popt_body, _ = curve_fit(
        body_cooling_model,
        t_body_cool,
        T_body_cool,
        p0=[k_guess, t0_body_guess],
        bounds=([1e-6, 10.0], [1.0, 110.0]),
        maxfev=10000,
    )
    k_body_fit, T0_body_fit = popt_body

# ============================================================
# 4. PRINT EQUATIONS & PARAMETERS (READY FOR control_1_03.py)
# ============================================================

print("\n==================== CALIBRATION RESULTS ====================")
print(f"Data file               = {TXT_FILE.name}")
print(f"Thermal Capacitance C   = {C_WATER:.1f} J/K (for {WATER_MASS_KG:.3f} kg water)")
print(f"Active Electrical Power = {P_elec_w:.1f} W ({mean_current_a:.3f} A @ {MAINS_VOLTAGE_V:.0f} V)")
print(f"UA_W_K                  = {UA_W_K:.4f} W/K")
print(f"HEATER_EFF              = {HEATER_EFF:.4f} ({HEATER_EFF * 100:.1f}%)")
print(f"Fitted Ambient Temp     = {T_amb_fit:.2f} °C")
print(f"Cooling Time Constant τ = {tau_cool_s:.1f} s ({tau_cool_s / 60:.1f} min)")

print("\n--- Copy-Paste Constants for control_1_03.py ---")
print(f"AMBIENT_C = {T_amb_fit:.2f}")
print(f"NOMINAL_POWER_W = {P_elec_w:.1f}")
print(f"EFF = {HEATER_EFF:.4f}")
print(f"UA_W_K = {UA_W_K:.4f}")

print("\n--- Approximated Temperature Equations ---")
print(
    f"Water Heating (t in [{t0_heat:.0f}, {t_heat_end:.0f}] s):\n"
    f"  T_water(t) = {T_asymp_heat:.2f} - {T_asymp_heat - T0_heat_fit:.2f} * exp(-{UA_W_K / C_WATER:.6f} * (t - {t0_heat:.0f}))"
)
print(
    f"Water Cooling (t >= {t0_cool:.0f} s):\n"
    f"  T_water(t) = {T_amb_fit:.2f} + {T0_cool_fit - T_amb_fit:.2f} * exp(-{UA_W_K / C_WATER:.6f} * (t - {t0_cool:.0f}))"
)
if has_separate_body:
    print(
        f"Kettle Body Cooling (t >= {t0_body:.0f} s):\n"
        f"  T_body(t)  = {T_amb_fit:.2f} + {T0_body_fit - T_amb_fit:.2f} * exp(-{k_body_fit:.6f} * (t - {t0_body:.0f}))"
    )
print("=============================================================\n")

# ============================================================
# 5. PLOT MEASURED DATA + FITTED CURVES (DUAL Y-AXIS)
# ============================================================

fig, ax1 = plt.subplots(figsize=(12, 6))

# Measured temperatures
l1 = ax1.plot(t_sec, T_water, color="tab:red", lw=2.0, alpha=0.55, label="Water Temp — Measured (°C)")
all_lines = list(l1)

if has_separate_body:
    l2 = ax1.plot(t_sec, T_body, color="tab:orange", lw=2.0, alpha=0.45, label="Kettle Body Temp — Measured (°C)")
    all_lines.extend(l2)

# Fitted exponential curves
l3 = ax1.plot(
    t_heat,
    heating_model(t_heat, *popt_heat),
    color="darkred",
    ls="--",
    lw=2.2,
    label=f"Water Heating Fit (eff={HEATER_EFF:.2f})",
)
l4 = ax1.plot(
    t_cool,
    cooling_model(t_cool, *popt_cool),
    color="black",
    ls="--",
    lw=2.0,
    label=f"Water Cooling Fit (UA={UA_W_K:.3f} W/K)",
)
all_lines.extend(l3 + l4)

if has_separate_body:
    l5 = ax1.plot(
        t_body_cool,
        body_cooling_model(t_body_cool, *popt_body),
        color="saddlebrown",
        ls=":",
        lw=2.0,
        label="Kettle Body Cooling Fit",
    )
    all_lines.extend(l5)

ax1.set_xlabel("Time (s)", fontsize=11)
ax1.set_ylabel("Temperature (°C)", fontsize=11, color="tab:red")
ax1.tick_params(axis="y", labelcolor="tab:red")
ax1.grid(True, which="both", linestyle=":", alpha=0.5)

# Right Y-axis: Current
ax2 = ax1.twinx()
l6 = ax2.plot(t_sec, I_amp, color="tab:blue", lw=1.6, alpha=0.75, label="Current (A)")
ax2.set_ylabel("Current (A)", fontsize=11, color="tab:blue")
ax2.tick_params(axis="y", labelcolor="tab:blue")
ax2.set_ylim(bottom=-0.5, top=max(1.0, float(np.max(I_amp)) * 1.15))

# Shutoff marker & combined legend
ax1.axvspan(t_heat_start, t_heat_end, color="tab:blue", alpha=0.06)
l7 = ax1.axvline(t_heat_end, color="tab:gray", ls="-.", lw=1.2, label=f"Heater OFF ({t_heat_end:.0f} s)")
all_lines.extend(l6 + [l7])

ax1.legend(all_lines, [l.get_label() for l in all_lines], loc="upper right", fontsize=9, frameon=True)

plt.title(f"Boiler Curve Approximation & Parameter Fit (UA = {UA_W_K:.3f} W/K, eff = {HEATER_EFF:.2f})", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300)
plt.show()
