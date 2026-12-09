import sys
import pyvisa
from pathlib import Path

# ---------------------------------------------------------------
# Platform adapter: the only place where OS differences are handled
# ---------------------------------------------------------------
if sys.platform.startswith("win"):
    VISA_BACKEND = None          # use NI-VISA (default backend)
    DATA_DIR = Path.home() / "Documents" / "keithley_data"
elif sys.platform.startswith("linux"):
    VISA_BACKEND = "@py"         # use pyvisa-py
    DATA_DIR = Path.home() / "keithley_data"
else:
    raise RuntimeError(f"Unsupported platform: {sys.platform}")

DATA_DIR.mkdir(parents=True, exist_ok=True)
# ---------------------------------------------------------------

def connect_keithley(model="2612B"):
    """Open the first USB resource whose IDN contains the model string."""
    rm = pyvisa.ResourceManager() if VISA_BACKEND is None else pyvisa.ResourceManager(VISA_BACKEND)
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

if __name__ == "__main__":
    inst = connect_keithley()
    try:
        print(inst.query("*IDN?").strip())
        # ... measurement logic here, identical on both platforms ...
        print(f"Data will be saved to: {DATA_DIR}")
    finally:
        inst.close()
