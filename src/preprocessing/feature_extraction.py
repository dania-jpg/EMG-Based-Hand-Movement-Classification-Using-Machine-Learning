import os
import numpy as np

# Resolve paths relative to repository root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
processed_dir = os.path.join(REPO_ROOT, "data", "processed")

file_path_X = os.path.join(processed_dir, "windowed_X.npy")
file_path_y = os.path.join(processed_dir, "windowed_y.npy")


def extract_time_domain_features(windows):
    """Extract 7 time-domain features from each EMG window.

    Feature order:
        0: WL      - Waveform Length
        1: VAV     - Variance (computed via np.var)
        2: STD     - Standard Deviation
        3: RMS     - Root Mean Square
        4: MAX     - Maximum Value
        5: MAV     - Mean Absolute Value
        6: LOG_VAR - Log-Variance (log(var + 1e-6))
    """
    features = []
    for window in windows:
        wl = np.sum(np.abs(np.diff(window)))      # Waveform Length (WL)
        vav = np.var(window)                      # Variance (VAV)
        std = np.std(window)                      # Standard Deviation (STD)
        rms = np.sqrt(np.mean(window ** 2))       # Root Mean Square (RMS)
        max_val = np.max(window)                  # Maximum Value (MAX)
        mav = np.mean(np.abs(window))             # Mean Absolute Value (MAV)
        log_var = np.log(np.var(window) + 1e-6)   # Log-Variance (LOG_VAR)
        features.append([wl, vav, std, rms, max_val, mav, log_var])
    return np.array(features)


def main():
    # Load the windowed data and labels
    windowed_X = np.load(file_path_X)  # Shape: (num_windows, window_size)
    windowed_y = np.load(file_path_y)  # Shape: (num_windows,)

    # Extract features from the windowed data
    features = extract_time_domain_features(windowed_X)

    # Print the shape of the extracted features
    print(f"Shape of extracted features: {features.shape}")  # Expected: (600, 7)

    # Save the features and labels to files
    output_features_path = os.path.join(processed_dir, "features.npy")
    output_labels_path = os.path.join(processed_dir, "labels.npy")

    np.save(output_features_path, features)
    np.save(output_labels_path, windowed_y)

    print(f"Features saved to: {output_features_path}")
    print(f"Labels saved to: {output_labels_path}")


if __name__ == "__main__":
    main()
