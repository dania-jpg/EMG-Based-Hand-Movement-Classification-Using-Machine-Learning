import os
import numpy as np
import pandas as pd

# Resolve paths relative to repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
raw_data_dir = os.path.join(REPO_ROOT, "data", "raw")
output_dir = os.path.join(REPO_ROOT, "data", "processed")
os.makedirs(output_dir, exist_ok=True)


def load_data(file_path):
    """Load data from all CSV files in the directory (sorted for reproducibility)."""
    data_list = []
    for file_name in sorted(os.listdir(file_path)):
        if file_name.endswith(".csv"):
            file_data = pd.read_csv(os.path.join(file_path, file_name))
            data_list.append(file_data)
    return data_list


def create_windows(data, window_size):
    """Segment EMG signal into non-overlapping fixed-size windows."""
    X = []  # To store the EMG signal windows
    y = []  # To store the corresponding labels
    for i in range(0, len(data) - window_size + 1, window_size):  # Non-overlapping windows
        window = data.iloc[i : i + window_size, :]
        X.append(window.iloc[:, 0].values)  # First column: EMG signal
        y.append(window.iloc[:, 1].mode()[0])  # Second column: majority label in the window
    return np.array(X), np.array(y)


def main():
    # Load all CSV session files
    data_files = load_data(raw_data_dir)

    # Parameters
    window_size = 200  # Number of samples per window (1 second at 200 Hz)
    all_X = []
    all_y = []

    # Apply windowing to each file
    for file_data in data_files:
        X, y = create_windows(file_data, window_size)
        all_X.append(X)
        all_y.append(y)

    # Combine all data from all files
    all_X = np.vstack(all_X)
    all_y = np.concatenate(all_y)

    # Print the results
    print(f"Shape of windowed data (X): {all_X.shape}")
    print(f"Shape of windowed labels (y): {all_y.shape}")

    # Save the windowed data
    np.save(os.path.join(output_dir, "windowed_X.npy"), all_X)
    np.save(os.path.join(output_dir, "windowed_y.npy"), all_y)

    print("Windowing completed and data saved!")


if __name__ == "__main__":
    main()
