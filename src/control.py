"""
control.py  (Python host controller)

Features:
  - Fetches hourly Spanish spot electricity prices (Europe/Madrid) from the REE API.
  - Plans the cheapest 15-minute ON/OFF heating slots on a 100x virtual clock before the deadline.
  - Communicates with the ESP32 over USB serial (115200 baud) using 'H' (ON) and 'L' (OFF),
    defaulting to 30.0 C at 07:00 and updating when Telegram /ready or /temp commands arrive.
  - Logs measured temperature and current, stops safely on Ctrl+C, prints baseline comparisons,
    and saves the summary plot in the Results folder.

Serial protocol (115200 baud):
  ESP32 -> Python : "T:45.62", "T:ERR", "I:1.234", "FLOW:ON/OFF", "STATE:ON/OFF",
                    "READY:18:30", "TARGET:45.0"
  Python -> ESP32 : 'H' relay ON, 'L' relay OFF
"""

import time
from pathlib import Path
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo
import numpy as np
import requests
import serial
import matplotlib
matplotlib.use("Agg")  # Save plots to file without opening a window
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

# ==============================================================================
# 1. CONFIGURATION & THERMAL PARAMETERS
# ==============================================================================
SERIAL_PORT, BAUD_RATE = 'COM8', 115200
SPEED, VOLUME_L = 100.0, 1.0            # 100x virtual clock (15 min slot = 9 s lab time)

ready = dtime(7, 0)                     # Default target ready time (7:00 AM)
TARGET_C, MAX_C = 30.0, 60.0            # Default target temperature (°C) and safety cutoff (°C)
AMBIENT_C = 20.0
MAINS_V = 230.0
POWER_W = 2020.0                        # Initial fallback until measured current arrives
EFF = 0.9                               # Kept uncalibrated because fitted values were unphysical
UA_W_K = 1.0                            # Kept uncalibrated because fitted values were unphysical
CP = 4186.0

SLOT_S = 900
DECAY = np.exp(-UA_W_K * SLOT_S / SPEED / (VOLUME_L * CP))

CURRENT_ON_A = 0.2
POWER_SAMPLES = 20
STALE_S = 10.0

# Spanish electricity market (REE) API configuration
TZ = ZoneInfo("Europe/Madrid")
URL = "https://apidatos.ree.es/en/datos/mercados/precios-mercados-tiempo-real"
HEADERS = {"Accept": "application/json", "Content-Type": "application/json", "Host": "apidatos.ree.es"}
prices = {}
PLANS_DIR = Path(__file__).resolve().parent.parent / "Results"  # Repo-root Results folder


# ==============================================================================
# 2. ELECTRICITY PRICE FETCHING & LOOKUP
# ==============================================================================
# Returns True if hourly spot prices are already cached for the given date.
def has_day(day):
    return any(k.date() == day for k in prices)


# Downloads hourly spot market prices for today and tomorrow from the REE API.
def fetch_prices():
    today = datetime.now(TZ).date()
    for day in (today, today + timedelta(days=1)):
        if has_day(day):
            continue
        try:
            r = requests.get(URL, headers=HEADERS, timeout=30, params={
                "start_date": f"{day}T00:00",
                "end_date": f"{day}T23:59",
                "time_trunc": "hour"
            })
            if r.status_code == 200:
                for item in r.json().get("included", []):
                    if item["attributes"]["title"] == "Spot market price":
                        for v in item["attributes"]["values"]:
                            prices[datetime.fromisoformat(v["datetime"]).astimezone(TZ)] = v["value"]
        except requests.RequestException as e:
            print(f"fetch failed for {day}: {e}")


# Looks up the electricity price in EUR/kWh for timestamp t, falling back to nearby days or 0.10 EUR/kWh.
def price_kwh(t):
    for d in (0, -1, -2, 1, 2):
        slot = (t + timedelta(days=d)).astimezone(TZ).replace(second=0, microsecond=0)
        slot = slot.replace(minute=(slot.minute // 15) * 15)
        p = prices.get(slot, prices.get(slot.replace(minute=0)))
        if p is not None:
            return p / 1000.0
    return 0.10


# ==============================================================================
# 3. THERMAL PHYSICS MODEL & MPC SCHEDULE OPTIMIZER
# ==============================================================================
# Simulates the final water temperature across a binary ON/OFF heating schedule.
def final_temp(temp, plan, power_w=POWER_W):
    for on in plan:
        t_inf = AMBIENT_C + on * EFF * power_w / UA_W_K
        temp = min(t_inf + (temp - t_inf) * DECAY, MAX_C)
    return temp


# Computes the next upcoming deadline datetime matching the configured ready hour.
def next_ready(vnow):
    t = datetime.combine(vnow.date(), ready, TZ)
    return t if t > vnow else t + timedelta(days=1)


# Builds the cheapest binary ON/OFF slot plan that reaches TARGET_C before the deadline.
def plan_heating(vnow, temp, deadline, power_w=POWER_W):
    n = int((deadline - vnow).total_seconds() // SLOT_S)
    if n == 0:
        return np.array([int(temp < TARGET_C)])

    start = vnow.replace(minute=(vnow.minute // 15) * 15, second=0, microsecond=0)
    p = np.array([price_kwh(start + timedelta(seconds=i * SLOT_S)) for i in range(n)])

    gain = (EFF * power_w / UA_W_K) * (1 - DECAY) * DECAY ** (n - 1 - np.arange(n))
    ok = lambda pl: final_temp(temp, pl, power_w) >= min(TARGET_C + 0.2, MAX_C)

    plan = np.zeros(n, dtype=int)
    for i in np.argsort(p / gain):
        if ok(plan):
            break
        plan[i] = 1

    for i in sorted(np.flatnonzero(plan), key=lambda i: -p[i] / gain[i]):
        plan[i] = 0
        if not ok(plan):
            plan[i] = 1
    return plan


# ==============================================================================
# 4. COST COMPARISON & SUMMARY VISUALIZATION (ON KEYBOARD INTERRUPT)
# ==============================================================================
# Formats a virtual duration in seconds together with its equivalent real lab time.
def _fmt_duration(virt_s):
    virt_min = virt_s / 60.0
    real_s = virt_s / SPEED
    h, m = divmod(int(round(virt_min)), 60)
    v_str = f"{h}h {m:02d}m" if h else f"{m}m"
    return f"{v_str} ({real_s:.0f}s lab)"


# Prints measured energy and baseline cost comparisons, then saves the summary PNG in Results.
def summarize_and_plot(history, deadlines, power_w=POWER_W, changes=None):
    if len(history) < 2:
        print(f"[summary] Only {len(history)} sample(s) logged -> nothing to summarize.")
        return None

    changes = changes or []
    times = [r["vnow"] for r in history]
    t_stamps = np.array([t.timestamp() for t in times])
    temps = np.array([r["temp"] for r in history])
    target_arr = np.array([r.get("target_c", TARGET_C) for r in history])
    p_arr = np.array([r["price"] for r in history])
    on_arr = np.array([int(r["desired"]) for r in history])
    current_arr = np.array([r["current_a"] for r in history])
    power_arr = np.array([r["power_w"] for r in history])

    if isinstance(deadlines, datetime):
        deadlines = [deadlines]
    in_window_dl = [d for d in deadlines if times[0] - timedelta(minutes=30) <= d <= times[-1] + timedelta(hours=3)]
    primary_deadline = in_window_dl[-1] if in_window_dl else deadlines[-1]

    dt_virt_s = np.diff(t_stamps)
    dt_h = dt_virt_s / SPEED / 3600.0
    energy_kwh = (power_arr[:-1] / 1000.0) * dt_h
    smart_kwh = float(energy_kwh.sum())
    smart_cost = float((energy_kwh * p_arr[:-1]).sum())
    smart_virt_s = float(np.sum(on_arr[:-1] * dt_virt_s))

    on_current = current_arr[current_arr > CURRENT_ON_A]
    mean_on_a = float(on_current.mean()) if on_current.size else 0.0

    n_slots = max(1, int((times[-1] - times[0]).total_seconds() // SLOT_S))
    slot_times = [times[0] + timedelta(seconds=i * SLOT_S) for i in range(n_slots)]
    slot_p = np.array([price_kwh(st) for st in slot_times])
    slot_kwh = (power_w / 1000.0) * (SLOT_S / SPEED / 3600.0)

    slot_ts = np.array([st.timestamp() for st in slot_times])
    idx_map = np.clip(np.searchsorted(t_stamps, slot_ts, side="right") - 1, 0, len(target_arr) - 1)
    slot_targets = target_arr[idx_map]

    t_c, const_on = temps[0], np.zeros(n_slots, dtype=int)
    heat = t_c < slot_targets[0]
    for i in range(n_slots):
        tgt = slot_targets[i]
        heat = True if t_c < tgt else (False if t_c >= tgt + 1.0 else heat)
        const_on[i] = int(heat)
        t_c = final_temp(t_c, [const_on[i]], power_w)

    final_tgt = float(target_arr[-1])
    jit_on = np.zeros(n_slots, dtype=int)
    jit_deadlines = in_window_dl if in_window_dl else [primary_deadline]
    prev_end = 0
    for dl in jit_deadlines:
        d_idx = min(n_slots, max(prev_end + 1, int((dl - times[0]).total_seconds() // SLOT_S)))
        start_temp = temps[0] if prev_end == 0 else final_temp(temps[0], jit_on[:prev_end], power_w)
        tgt_at_dl = float(slot_targets[min(d_idx - 1, n_slots - 1)])
        for k in range(1, d_idx - prev_end + 1):
            jit_on[d_idx - k:d_idx] = 1
            if final_temp(start_temp, jit_on[prev_end:d_idx], power_w) >= tgt_at_dl:
                break
        prev_end = d_idx

    const_cost = float(np.sum(const_on * slot_kwh * slot_p))
    jit_cost = float(np.sum(jit_on * slot_kwh * slot_p))
    const_virt_s = float(np.sum(const_on) * SLOT_S)
    jit_virt_s = float(np.sum(jit_on) * SLOT_S)

    print(f"\n--- SESSION SUMMARY (deadline {primary_deadline:%a %H:%M} | target {final_tgt:.1f} °C) ---")
    print(f"Final temperature : {temps[-1]:.1f} °C")
    if mean_on_a:
        print(f"Measured heater   : I = {mean_on_a:.2f} A -> P = {MAINS_V * mean_on_a:.0f} W @ {MAINS_V:.0f} V")
    else:
        print("Measured heater   : no ON current recorded in this run")
    print(f"Smart MPC         : €{smart_cost:.4f} ({smart_kwh:.3f} kWh | heat time: {_fmt_duration(smart_virt_s)})")
    print(f"Constant {final_tgt:.1f}°C   : €{const_cost:.4f} (Savings: €{const_cost - smart_cost:+.4f} | heat time: {_fmt_duration(const_virt_s)})")
    print(f"Just-in-Time      : €{jit_cost:.4f} (Savings: €{jit_cost - smart_cost:+.4f} | heat time: {_fmt_duration(jit_virt_s)})")
    if changes:
        print("Mid-run changes   : " + "; ".join(c["label"] for c in changes))
    print(f"(Baselines simulated with P = {power_w:.0f} W)")

    fig, ax1 = plt.subplots(figsize=(12, 5.2))
    ax2 = ax1.twinx()

    y_top = max(MAX_C + 5, float(np.max(temps)) + 5, float(np.max(target_arr)) + 5)
    l1 = ax1.plot(times, temps, color="tab:red", lw=2.0, label="Water Temperature (°C)")

    tgt_label = (f"Target Temp ({final_tgt:.1f} °C)"
                 if np.allclose(target_arr, target_arr[0])
                 else f"Target Temp ({target_arr[0]:.1f} -> {final_tgt:.1f} °C)")
    l2 = ax1.step(times, target_arr, where="post", color="tab:green", ls="--", lw=1.8, label=tgt_label)
    l3 = ax2.step(times, p_arr, where="post", color="tab:blue", alpha=0.85, lw=1.6, label="Electricity Price (€/kWh)")

    ax1.fill_between(times, 0, y_top, where=on_arr == 1, step="post", color="tab:orange", alpha=0.22)
    smart_patch = Patch(facecolor="tab:orange", alpha=0.28, label=f"Smart MPC ON ({_fmt_duration(smart_virt_s)})")

    deadline_line = None
    for idx_d, dl in enumerate(in_window_dl):
        ln_dl = ax1.axvline(dl, color="purple", ls="-.", lw=1.8)
        if idx_d == len(in_window_dl) - 1:
            ln_dl.set_label(f"Ready Deadline ({dl:%H:%M} -> {final_tgt:.0f} °C)")
            deadline_line = ln_dl

    change_handles = []
    seen_temp_chg, seen_time_chg, seen_old_dl = False, False, False
    for idx_c, chg in enumerate(changes):
        t_chg = chg["vnow"]
        is_temp = chg["kind"] == "temp"
        c_col = "darkorange" if is_temp else "mediumorchid"
        c_ls = ":" if is_temp else "--"

        ln_chg = ax1.axvline(t_chg, color=c_col, ls=c_ls, lw=1.7, zorder=5)

        if is_temp and not seen_temp_chg:
            ln_chg.set_label("Target Temp Change")
            change_handles.append(ln_chg)
            seen_temp_chg = True
        elif not is_temp and not seen_time_chg:
            ln_chg.set_label("Target Time Change")
            change_handles.append(ln_chg)
            seen_time_chg = True

        y_pos = y_top - 2.2 - (idx_c % 3) * 4.2
        ax1.annotate(
            f"{t_chg:%H:%M}: {chg['short']}",
            xy=(t_chg, y_pos),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=c_col,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c_col, alpha=0.9, lw=0.9),
            zorder=6,
        )

        old_dl = chg.get("old_deadline")
        if old_dl and times[0] <= old_dl <= times[-1] + timedelta(hours=3) and old_dl not in in_window_dl:
            ln_old = ax1.axvline(old_dl, color="gray", ls=":", lw=1.2, alpha=0.75)
            if not seen_old_dl:
                ln_old.set_label(f"Previous Deadline ({old_dl:%H:%M})")
                change_handles.append(ln_old)
                seen_old_dl = True

    ax1.set_ylabel("Temperature (°C)", color="tab:red")
    ax2.set_ylabel("Electricity Price (€/kWh)", color="tab:blue")
    ax1.set_xlabel("Virtual Time (Europe/Madrid)")
    ax1.set_ylim(min(12.0, float(np.min(temps)) - 2.0), y_top)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ))

    handles = l1 + l2 + l3 + [smart_patch]
    if deadline_line is not None:
        handles.append(deadline_line)
    handles.extend(change_handles)
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=8.5, framealpha=0.9)

    fig.autofmt_xdate()
    path = PLANS_DIR / f"boiler_summary_{primary_deadline:%Y%m%d_%H%M}.png"
    plt.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Summary plot saved: {path}\n")
    return path


# ==============================================================================
# 5. MAIN CONTROL LOOP
# ==============================================================================
# Runs the serial control loop, updates heating plans per slot, and summarizes the session on Ctrl+C.
def main():
    global ready, TARGET_C
    PLANS_DIR.mkdir(parents=True, exist_ok=True)
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    fetch_prices()

    last_fetch = START = time.time()
    tomorrow = datetime.now(TZ).date() + timedelta(days=1)
    origin = datetime.combine(tomorrow if has_day(tomorrow) else tomorrow - timedelta(days=1), dtime(0), TZ)

    temp, temp_t = None, 0.0
    current_a, current_t = None, 0.0
    power_w, on_powers = POWER_W, []

    relay_on, sent_t, desired = False, 0.0, False
    plan, last_slot = np.zeros(0), None
    active_deadline = next_ready(origin)

    history = []
    changes = []
    deadlines = [active_deadline]
    interrupted = False

    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            try:
                if line.startswith("T:") and line != "T:ERR":
                    temp, temp_t = float(line[2:]), time.time()
                elif line.startswith("I:"):
                    current_a, current_t = float(line[2:]), time.time()
                    if current_a > CURRENT_ON_A:
                        on_powers = (on_powers + [MAINS_V * current_a])[-POWER_SAMPLES:]
                        power_w = float(np.mean(on_powers))
                elif line.startswith("READY:"):
                    old_ready, old_deadline = ready, active_deadline
                    ready, last_slot = dtime(*map(int, line[6:].split(":"))), None
                    vnow_evt = origin + timedelta(seconds=(time.time() - START) * SPEED)
                    active_deadline = next_ready(vnow_evt)
                    deadlines[-1] = active_deadline
                    changes.append({
                        "vnow": vnow_evt,
                        "kind": "time",
                        "label": f"Ready time: {old_ready:%H:%M} -> {ready:%H:%M}",
                        "short": f"Time -> {ready:%H:%M}",
                        "old_deadline": old_deadline,
                        "new_deadline": active_deadline,
                    })
                    print(f"Ready hour set to {ready:%H:%M} (next deadline: {active_deadline:%a %H:%M})")
                elif line.startswith("TARGET:"):
                    new_target = float(line[7:])
                    if 15.0 <= new_target <= MAX_C - 1.0:
                        old_target = TARGET_C
                        TARGET_C = new_target
                        last_slot = None
                        vnow_evt = origin + timedelta(seconds=(time.time() - START) * SPEED)
                        changes.append({
                            "vnow": vnow_evt,
                            "kind": "temp",
                            "label": f"Target temp: {old_target:.1f} -> {TARGET_C:.1f} °C",
                            "short": f"Temp -> {TARGET_C:.1f} °C",
                        })
                        print(f"Target temperature set to {TARGET_C:.1f} C")
                    else:
                        print(f"Ignored out-of-range target temperature: {new_target:.1f} C")
                elif line.startswith("STATE:"):
                    relay_on = line == "STATE:ON"
                elif line:
                    print(f"Arduino: {line}")
            except ValueError:
                pass

            if not has_day(datetime.now(TZ).date() + timedelta(days=1)) and time.time() - last_fetch > 1800:
                fetch_prices()
                last_fetch, last_slot = time.time(), None

            now = time.time()
            vnow = origin + timedelta(seconds=(now - START) * SPEED)
            slot = int(vnow.timestamp() // SLOT_S)
            fresh = temp is not None and now - temp_t < STALE_S
            current_fresh = current_a is not None and now - current_t < STALE_S

            inst_power_w = MAINS_V * current_a if current_fresh else (power_w if relay_on else 0.0)
            t_txt = f"{temp:.1f} °C" if temp is not None else "n/a"
            i_txt = f"{current_a:.2f} A" if current_fresh else "n/a"
            status = f"T={t_txt} | I={i_txt} | P={inst_power_w:.0f} W"

            if vnow >= active_deadline:
                reached = fresh and temp >= TARGET_C
                desired = False
                print(f"[{vnow:%a %H:%M}] Deadline reached | {status} -> target {TARGET_C:.1f} °C "
                      f"{'reached' if reached else 'NOT reached'} -> heater OFF.")
                active_deadline, last_slot, plan = next_ready(vnow), slot, np.zeros(0)
                deadlines.append(active_deadline)
                print(f"[{vnow:%a %H:%M}] Next deadline scheduled: {active_deadline:%a %H:%M}")

            elif fresh and (slot != last_slot or len(plan) == 1):
                plan = plan_heating(vnow, temp, active_deadline, power_w)
                desired = bool(plan[0])
                if slot != last_slot:
                    print(f"[{vnow:%a %H:%M}] {status} | P_plan={power_w:.0f} W -> "
                          f"{plan.sum()}/{len(plan)} slots -> {'ON' if desired else 'OFF'}")
                last_slot = slot

            if not fresh or temp >= MAX_C:
                desired = False

            if fresh:
                history.append({
                    "vnow": vnow,
                    "temp": temp,
                    "target_c": TARGET_C,
                    "deadline": active_deadline,
                    "price": price_kwh(vnow),
                    "desired": desired,
                    "current_a": current_a if current_fresh else 0.0,
                    "power_w": inst_power_w,
                })

            if relay_on != desired and time.time() - sent_t > (0.5 if not desired else 3.0):
                ser.write(b'H' if desired else b'L')
                sent_t = time.time()

    except KeyboardInterrupt:
        interrupted = True
        print("Stopped by user")
    finally:
        try:
            ser.write(b'L')
            ser.close()
        except serial.SerialException as e:
            print(f"Serial error on shutdown: {e}")
        if interrupted and history:
            summarize_and_plot(history, deadlines, power_w, changes)


if __name__ == "__main__":
    main()
