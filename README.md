# transistor_meas

Collection of python scripts used to automate several transistor measurements.

For now we use Keithley 2612B SourceMeter.

1. Keithley_visa.py is a simple test script to test the usb connection

2. sweep_transistor.py is the first real script, it performs 'Transfer Characteristic' measurement, accumulating datapoints on a plot, and plotting the derivative at the same time. At the end of the measurement it plots a (polynomial) best fit of the derivative and finds the voltage corresponding to the maximum of the derivative.
