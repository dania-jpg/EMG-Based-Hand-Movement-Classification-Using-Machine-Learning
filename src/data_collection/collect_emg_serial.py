import os
import time
import serial

# Serial port configuration
serial_port = "COM5"
baud_rate = 115200

# Resolve output path relative to repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
output_dir = os.path.join(REPO_ROOT, "data", "raw")
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, "recorded_emg.csv")

# Open the serial connection
ser = serial.Serial(serial_port, baud_rate, timeout=1)

# Allow some time for the serial connection to initialize
time.sleep(2)

# Open the output file
with open(output_file, "w") as file:
    print(f"Recording data to {output_file}. Press Ctrl+C to stop.")
    try:
        # Write the header
        file.write("EMG_Value,Label\n")
        while True:
            # Read a line from the serial port
            line = ser.readline().decode("utf-8").strip()
            if line:
                # Display all messages in the Python output
                print(line)

                # Check if the line contains EMG data
                if "," in line and line.split(",")[0].isdigit():
                    # Save only valid EMG data (value,label) to the CSV file
                    file.write(line + "\n")

                # Stop recording when the completion message is received
                if "Data recording for all movements and repetitions is complete." in line:
                    print("\nData recording completed successfully.")
                    break
    except KeyboardInterrupt:
        print("\nData recording stopped by user.")
    finally:
        ser.close()
