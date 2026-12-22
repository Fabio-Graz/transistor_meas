import sys
import time
import csv
from dataclasses import dataclass
from pathlib import Path
import pyvisa
import matplotlib.pyplot as plt

import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import minimize_scalar

import tkinter as tk
from tkinter import ttk, messagebox

#
# ---------------------------------------------------------------
# Platform adapter
# ---------------------------------------------------------------
if sys.platform.startswith("win"):
    VISA_BACKEND = None
    DATA_DIR = Path.home() / "Documents" / "keithley_data"
elif sys.platform.startswith("linux"):
    VISA_BACKEND = "@py"
    DATA_DIR = Path.home() / "keithley_data"
elif sys.platform.startswith("darwin"):
    VISA_BACKEND = "@py"
    DATA_DIR = Path.home() / "keithley_data"
else:
    raise RuntimeError(f"Unsupported platform: {sys.platform}")

DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------
@dataclass
class SweepParams:
    connection_mode: str
    keithley_ip: str
    start_v: float
    stop_v: float
    step_v: float
    gate_v: float
    gate_compliance: float
    drain_compliance: float

    @property
    def points(self):
        return int(round((self.stop_v - self.start_v) / self.step_v)) + 1

# ---------------------------------------------------------------
# Tooltip helper
# ---------------------------------------------------------------
class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _event=None):
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        label = tk.Label(self.tip, text=self.text, justify="left",
                         background="#ffffe0", foreground="#000000", relief="solid", borderwidth=1,
                         font=("TkDefaultFont", 9))
        label.pack(ipadx=4, ipady=2)

    def hide(self, _event=None):
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None

# ---------------------------------------------------------------
# Instrument functions (now parameterized)
# ---------------------------------------------------------------
def connect_keithley(params, model="2612B"):
    rm = pyvisa.ResourceManager() if VISA_BACKEND is None else pyvisa.ResourceManager(VISA_BACKEND)

    if params.connection_mode.upper() == "LAN":
        resource = f"TCPIP0::{params.keithley_ip}::INSTR"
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

        resource = f"TCPIP0::{params.keithley_ip}::5025::SOCKET"
        inst = rm.open_resource(resource)
        inst.read_termination = "\n"
        inst.timeout = 10000
        idn = inst.query("*IDN?").strip()
        if model in idn:
            print(f"Connected via LAN (raw socket): {idn}")
            return inst
        inst.close()
        raise RuntimeError(f"No instrument found at {params.keithley_ip}")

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

def configure_channels(inst, params):
    inst.write("*RST")

    # smua: fixed gate voltage, measure current
    inst.write("smua.reset()")
    inst.write("smua.source.func = smua.OUTPUT_DCVOLTS")
    inst.write(f"smua.source.levelv = {params.gate_v}")
    inst.write(f"smua.source.limiti = {params.gate_compliance}")
    inst.write("smua.measure.func = smua.MEASURE_DCAMPS")
    inst.write("smua.measure.nplc = 1")

    # smub: sweep source, measure current
    inst.write("smub.reset()")
    inst.write("smub.source.func = smub.OUTPUT_DCVOLTS")
    inst.write(f"smub.source.levelv = {params.start_v}")
    inst.write(f"smub.source.limiti = {params.drain_compliance}")
    inst.write("smub.measure.func = smub.MEASURE_DCAMPS")
    inst.write("smub.measure.nplc = 1")

def run_sweep_live(inst, params):
    configure_channels(inst, params)

    # Turn on smua output (gate bias stays constant throughout)
    inst.write("smua.source.output = smua.OUTPUT_ON")
    time.sleep(0.2)

    # Turn on smub output (starts at START_V)
    inst.write("smub.source.output = smub.OUTPUT_ON")
    time.sleep(0.1)

    voltages_sweep = [params.start_v + i * params.step_v for i in range(params.points)]

    voltages, currents_a, currents_b, voltages_b = [], [], [], []
    derivatives, voltages_deriv = [], []

    # Real-time plotting setup — three stacked subplots
    plt.ion()
    fig, ax_main = plt.subplots()
    line_main, = ax_main.plot([], [], ".-", color="tab:blue", label="I_A")
    ax_main.set_xlabel("Channel B voltage (V)  [gate-source sweep]")
    ax_main.set_ylabel("Channel A current (A)  [drain-source]")
    ax_main.tick_params(axis="y", labelcolor="tab:blue")
    ax_main.set_title(f"Transfer characteristic — channel A fixed at {params.gate_v} V")
    ax_main.grid(True)

    ax_deriv = ax_main.twinx()
    line_deriv, = ax_deriv.plot([], [], ".-", color="tab:orange", label="dI/dV")
    ax_deriv.set_ylabel("dI/dV (A/V)", color="tab:orange")
    ax_deriv.tick_params(axis="y", labelcolor="tab:orange")

    try:
        for v in voltages_sweep:
            inst.write(f"smub.source.levelv = {v}")
            time.sleep(0.1)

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
                    derivatives.append(di / dv)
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
            print(f"V_set={v:.3f} V, Ia={ia:.3e} A")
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
    i_smooth = savgol_filter(i_arr, window_length=window, polyorder=3) if window >= 5 else i_arr.copy()

    deriv = np.gradient(i_smooth) / np.gradient(v_arr)
    coeffs = np.polyfit(v_arr, deriv, deg=3)
    poly = np.poly1d(coeffs)
    dpoly = np.polyder(poly)
    candidates = [v_arr[0], v_arr[-1]]
    for r in np.roots(dpoly):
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
    ax_deriv.plot(v_fit, poly(v_fit), "-", color="tab:orange", lw=1.5, label="cubic fit")
    ax_deriv.axvline(v_max, color="tab:orange", ls="--", lw=1.0)
    ax_deriv.annotate(f"V_max = {v_max:.3f} V",
                      xy=(v_max, deriv_max), xytext=(v_max, deriv_max),
                      color="tab:orange", fontsize=16, ha="left", va="bottom")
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

# ---------------------------------------------------------------
# GUI
# ---------------------------------------------------------------
DEFAULTS = {
    "CONNECTION_MODE": "LAN",
    "KEITHLEY_IP": "10.42.0.203",
    "START_V": "-0.3",
    "STOP_V": "0.5",
    "STEP_V": "0.005",
    "GATE_V": "0.6",
    "GATE_COMPLIANCE": "1e-3",
    "DRAIN_COMPLIANCE": "1e-3",
}

HELP_TEXT = {
    "CONNECTION_MODE": "Connection interface: USB or LAN (Ethernet).\n"
                       "LAN requires the IP address to be reachable.",
    "KEITHLEY_IP": "IPv4 address of the Keithley 2612B on the LAN.\n"
                   "Only used when CONNECTION_MODE = LAN.",
    "START_V": "Sweep start voltage on channel B (gate-source), in volts.",
    "STOP_V": "Sweep stop voltage on channel B (gate-source), in volts.",
    "STEP_V": "Voltage step between consecutive sweep points, in volts.",
    "GATE_V": "Fixed voltage applied on channel A (drain-source), in volts.",
    "GATE_COMPLIANCE": "Current compliance limit on channel A, in amperes.\n"
                       "Protects the DUT if the current exceeds this value.",
    "DRAIN_COMPLIANCE": "Current compliance limit on channel B, in amperes.",
}

def build_gui():
    root = tk.Tk()
    root.title("Keithley 2612B — Transfer Characteristic Sweep")

    frame = ttk.Frame(root, padding=12)
    frame.grid(row=0, column=0, sticky="nsew")

    entries = {}
    for i, key in enumerate(DEFAULTS):
        label = ttk.Label(frame, text=key)
        label.grid(row=i, column=0, sticky="w", padx=(0, 8), pady=4)
        var = tk.StringVar(value=DEFAULTS[key])
        entry = ttk.Entry(frame, textvariable=var, width=24)
        entry.grid(row=i, column=1, sticky="ew", pady=4)
        ToolTip(label, HELP_TEXT[key])
        ToolTip(entry, HELP_TEXT[key])
        entries[key] = var

    def on_run():
        try:
            params = SweepParams(
                connection_mode=entries["CONNECTION_MODE"].get().strip(),
                keithley_ip=entries["KEITHLEY_IP"].get().strip(),
                start_v=float(entries["START_V"].get()),
                stop_v=float(entries["STOP_V"].get()),
                step_v=float(entries["STEP_V"].get()),
                gate_v=float(entries["GATE_V"].get()),
                gate_compliance=float(entries["GATE_COMPLIANCE"].get()),
                drain_compliance=float(entries["DRAIN_COMPLIANCE"].get()),
            )
        except ValueError as e:
            messagebox.showerror("Invalid input", f"Could not parse a field: {e}")
            return

        if params.step_v <= 0:
            messagebox.showerror("Invalid input", "STEP_V must be positive.")
            return
        if params.stop_v <= params.start_v:
            messagebox.showerror("Invalid input", "STOP_V must be greater than START_V.")
            return
        if params.connection_mode.upper() not in ("USB", "LAN"):
            messagebox.showerror("Invalid input", "CONNECTION_MODE must be 'USB' or 'LAN'.")
            return

        run_button.config(state="disabled")
        root.update()

        inst = None
        try:
            inst = connect_keithley(params)
            voltages, voltages_b, ia, ib = run_sweep_live(inst, params)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            save_csv(voltages, voltages_b, ia, ib, f"dual_sweep_{timestamp}.csv")
            plt.show(block=True)
        except Exception as e:
            messagebox.showerror("Sweep failed", str(e))
        finally:
            if inst is not None:
                try:
                    inst.write("smua.source.output = smua.OUTPUT_OFF")
                    inst.write("smub.source.output = smub.OUTPUT_OFF")
                except Exception:
                    pass
                inst.close()
            run_button.config(state="normal")

    run_button = ttk.Button(frame, text="Run Sweep", command=on_run)
    run_button.grid(row=len(DEFAULTS), column=0, columnspan=2, pady=(12, 0), sticky="ew")

    frame.columnconfigure(1, weight=1)
    root.mainloop()

if __name__ == "__main__":
    build_gui()
