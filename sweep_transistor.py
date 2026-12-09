import sys
import time
import csv
from pathlib import Path
import pyvisa
import matplotlib.pyplot as plt

import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import minimize_scalar

# Platform adapter (unchanged)
if sys.platform.startswith("win"):
    VISA_BACKEND = None
    DATA_DIR = Path.home() / "Documents" / "keithley_data"
elif sys.platform.startswith("linux"):
    VISA_BACKEND = "@py"
    DATA_DIR = Path.home() / "keithley_data"
else:
    raise RuntimeError(f"Unsupported platform: {sys.platform}")



# Connection mode: "USB" or "LAN"
CONNECTION_MODE = "LAN"  # options: "USB" and "LAN" (ethernet)

# LAN settings (only used when CONNECTION_MODE = "LAN")
KEITHLEY_IP = "10.42.0.203"  # Your 2612B IP address

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Sweep parameters (converted according to your requirements)
START_V = -0.3          # smub sweep start
STOP_V = 0.5           # smub sweep stop (0.5 for OECT, 0.7 for BJT)
STEP_V = 0.005          # step size
POINTS = int((STOP_V - START_V) / STEP_V) + 1  # 161 points
STIME = 0.1             # settling time per step (approximately 0.05 V/s)

GATE_V = 0.6           # smua fixed voltage (-0.6 for OECT, 0.6 for BJT)
GATE_COMPLIANCE = 1e-3  # smua current limit (1e-3 for OECT, 1e-5 for BJT)
DRAIN_COMPLIANCE = 1e-3 # smub current limit

def connect_keithley(model="2612B"):
    rm = pyvisa.ResourceManager() if VISA_BACKEND is None else pyvisa.ResourceManager(VISA_BACKEND)


    if CONNECTION_MODE == "LAN":
        # Try VXI-11 first
        resource = f"TCPIP0::{KEITHLEY_IP}::INSTR"
        try:
            inst = rm.open_resource(resource)
            inst.timeout = 10000
            idn = inst.query("*IDN?").strip()
            if model in idn:
                print(f"Connected via LAN (VXI-11): {idn}")
                return inst
            inst.close()
        except Exception as e:
            print(f"VXI-11 failed: {e}, trying raw socket...")

        # Fallback to raw socket
        resource = f"TCPIP0::{KEITHLEY_IP}::5025::SOCKET"
        inst = rm.open_resource(resource)
        inst.read_termination = '\n'  # Socket mode requires explicit terminator
        inst.timeout = 10000
        idn = inst.query("*IDN?").strip()
        if model in idn:
            print(f"Connected via LAN (raw socket): {idn}")
            return inst
        inst.close()
        raise RuntimeError(f"No instrument found at {KEITHLEY_IP}")
    else:
        # Original USB logic remains unchanged

        candidates = [r for r in rm.list_resources() if r.startswith("USB")]
        if not candidates:
            raise RuntimeError("No USB VISA resources found.")
        for res in candidates:
            try:
                inst = rm.open_resource(res)
                idn = inst.query("*IDN?").strip()
                if model in idn:
                    print(f"Connected to: {idn}")
                    return inst
                inst.close()
            except Exception:
                continue
        raise RuntimeError(f"No instrument matching '{model}' found.")

def configure_channels(inst):
    """Configure smua as fixed voltage source, smub as sweep source."""
    inst.write("*RST")

    # smua: fixed gate voltage, measure current
    inst.write("smua.reset()")
    inst.write("smua.source.func = smua.OUTPUT_DCVOLTS")
    inst.write(f"smua.source.levelv = {GATE_V}")
    inst.write(f"smua.source.limiti = {GATE_COMPLIANCE}")
    inst.write("smua.measure.func = smua.MEASURE_DCAMPS")
    inst.write("smua.measure.nplc = 1")

    # smub: sweep source, measure current
    inst.write("smub.reset()")
    inst.write("smub.source.func = smub.OUTPUT_DCVOLTS")
    inst.write(f"smub.source.levelv = {START_V}")
    inst.write(f"smub.source.limiti = {DRAIN_COMPLIANCE}")
    inst.write("smub.measure.func = smub.MEASURE_DCAMPS")
    inst.write("smub.measure.nplc = 1")

def run_sweep_live(inst):
    """Manual step sweep with live plotting."""
    configure_channels(inst)

    # Turn on smua output (gate bias stays constant throughout)
    inst.write("smua.source.output = smua.OUTPUT_ON")
    time.sleep(0.2)

    # Turn on smub output (starts at START_V)
    inst.write("smub.source.output = smub.OUTPUT_ON")
    time.sleep(0.1)

    # Generate voltage list
    voltages_sweep = [START_V + i * STEP_V for i in range(POINTS)]

    # Data storage
    voltages = []
    currents_a = []
    currents_b = []
    voltages_b = []
    derivatives = []        # dI/dV values
    voltages_deriv = []     # x-coordinates for the derivative (midpoint or current point)

    # Real-time plotting setup — three stacked subplots
    plt.ion()
    fig, ax_main = plt.subplots()

    line_main, = ax_main.plot([], [], '.-', color='tab:blue', label='I_A')   # <-- capture the line

    ax_main.set_xlabel("Channel B voltage (V)  [gate-source sweep]")
    ax_main.set_ylabel("Channel A current (A)  [drain-source]")
    ax_main.tick_params(axis='y', labelcolor='tab:blue')
    ax_main.set_title(f"Transfer characteristic — channel A fixed at {GATE_V} V")
    ax_main.grid(True)

    ax_deriv = ax_main.twinx()
    line_deriv, = ax_deriv.plot([], [], '.-', color='tab:orange', label='dI/dV')
    ax_deriv.set_ylabel("dI/dV (A/V)", color='tab:orange')
    ax_deriv.tick_params(axis='y', labelcolor='tab:orange')




    try:
        for idx, v in enumerate(voltages_sweep):
            inst.write(f"smub.source.levelv = {v}")
            time.sleep(STIME)

            ia = float(inst.query("print(smua.measure.i())").strip())
            ib = float(inst.query("print(smub.measure.i())").strip())
            vb = float(inst.query("print(smub.source.levelv)").strip())

            voltages.append(v)
            voltages_b.append(vb)
            currents_a.append(ia)
            currents_b.append(ib)

            # Compute derivative from the last two points
            if len(currents_a) >= 2:
                dv = voltages[-1] - voltages[-2]
                di = currents_a[-1] - currents_a[-2]
                if dv != 0:
                    deriv = di / dv
                    derivatives.append(deriv)
                    # Place the derivative at the current voltage point
                    voltages_deriv.append(voltages[-1])

                    line_deriv.set_data(voltages_deriv, derivatives)
                    ax_deriv.relim()
                    ax_deriv.autoscale_view()

            # Update main trace
            line_main.set_data(voltages, currents_a)
            ax_main.relim()
            ax_main.autoscale_view()

            fig.canvas.draw()
            fig.canvas.flush_events()

            print(f"V_set={v:.3f} V, V_read={vb:.3f} V, Ia={ia:.3e} A, Ib={ib:.3e} A")

    finally:
        inst.write("smua.source.output = smua.OUTPUT_OFF")
        inst.write("smub.source.output = smub.OUTPUT_OFF")
        # Query the instrument's error queue via TSP, not Python
        try:
            err = inst.query("print(errorqueue.next())").strip()
            print(f"Error queue after sweep: {err}")
            inst.write("errorqueue.clear()")
        except Exception as e:
            print(f"Could not read error queue: {e}")



    # ---------------------------------------------------------------
    # Post-processing: smooth, differentiate, fit cubic, find peak
    # ---------------------------------------------------------------
    v_arr = np.array(voltages)
    i_arr = np.array(currents_a)

    # Smooth the current to suppress point-to-point noise
    # window_length must be odd and <= len(i_arr)
    window = min(11, len(i_arr) - (1 - len(i_arr) % 2))
    if window % 2 == 0:
        window -= 1
    if window >= 5:
        i_smooth = savgol_filter(i_arr, window_length=window, polyorder=3)
    else:
        i_smooth = i_arr.copy()

    # Derivative of the smoothed current with respect to voltage
    dv = np.gradient(v_arr)
    di = np.gradient(i_smooth)
    deriv = di / dv
    v_deriv = v_arr  # derivative is defined at the same x-points

    # Fit a cubic polynomial to the derivative
    coeffs = np.polyfit(v_deriv, deriv, deg=3)
    poly = np.poly1d(coeffs)

    # Find the maximum of the fitted cubic on the sweep interval
    # The maximum of a cubic on an interval is either at a critical point
    # (root of the derivative) or at one of the endpoints.
    dpoly = np.polyder(poly)               # quadratic: derivative of the cubic
    critical_points = np.roots(dpoly)      # roots of the quadratic

    # Keep only real roots inside the sweep range
    candidates = [v_arr[0], v_arr[-1]]
    for r in critical_points:
        if np.isreal(r):
            r = float(np.real(r))
            if v_arr[0] <= r <= v_arr[-1]:
                candidates.append(r)

    # Evaluate the fitted cubic at all candidates and pick the largest
    candidates = np.array(candidates)
    values = poly(candidates)
    idx_max = int(np.argmax(values))
    v_max = float(candidates[idx_max])
    deriv_max = float(values[idx_max])

    print(f"\nFitted cubic derivative peak: V_max = {v_max:.4f} V, "
          f"dI/dV_max = {deriv_max:.4e} A/V")

    # Overlay the fitted curve and mark the peak
    v_fit = np.linspace(v_arr[0], v_arr[-1], 400)
    ax_deriv.plot(v_fit, poly(v_fit), '-', color='tab:orange', lw=1.5,
                  label='cubic fit')
    ax_deriv.axvline(v_max, color='tab:orange', ls='--', lw=1.0)
    ax_deriv.annotate(f"V_max = {v_max:.3f} V",
                      xy=(v_max, deriv_max),
                      xytext=(v_max, deriv_max),
                      color='tab:orange',
                      fontsize=16,
                      ha='left', va='bottom')

    fig.canvas.draw()
    fig.canvas.flush_events()






    return voltages, voltages_b, currents_a, currents_b

def save_csv(voltages, voltages_b, currents_a, currents_b, filename):
    filepath = DATA_DIR / filename
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["V_set (V)", "V_read (V)", "I_A (A)", "I_B (A)"])
        for vs, vr, ia, ib in zip(voltages, voltages_b, currents_a, currents_b):
            writer.writerow([vs, vr, ia, ib])
    print(f"Saved {len(voltages)} points to: {filepath}")
    return filepath

def main():
    inst = None
    try:
        inst = connect_keithley()
        voltages, voltages_b, ia, ib = run_sweep_live(inst)
        print(f"\nSweep complete. {len(voltages)} points collected.")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_csv(voltages, voltages_b, ia, ib, f"dual_sweep_{timestamp}.csv")


        plt.show(block=True)   # blocking call: script pauses here until you close the window
    except Exception as e:
        print(f"Sweep failed: {e}")
    finally:
        if inst is not None:
            try:
                inst.write("smua.source.output = smua.OUTPUT_OFF")
                inst.write("smub.source.output = smub.OUTPUT_OFF")
                print("Outputs turned off.")
            except Exception:
                pass
            inst.close()

if __name__ == "__main__":
    main()
