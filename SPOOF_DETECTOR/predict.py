"""
GNSS Spoof Detector - Prediction Pipeline

This script:
1. Loads train.csv and test.csv competition data
2. Preprocesses the data (groups by time/channel, computes diffs)
3. Trains a linear autoencoder on clean (non-spoofed) training data
4. Uses the trained autoencoder to detect spoofing in test data
5. Outputs predictions in submission_format.csv format
"""

import os
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras import regularizers
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# Configuration
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(BASE_DIR, 'train.csv')
TEST_CSV = os.path.join(BASE_DIR, 'test.csv')
SUBMISSION_FORMAT_CSV = os.path.join(BASE_DIR, 'submission_format.csv')
OUTPUT_CSV = os.path.join(BASE_DIR, 'submission.csv')
MODEL_SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'autoencoder_model_new.keras')

# Features to use from the competition data (numeric columns per channel)
FEATURE_COLS = [
    'Carrier_Doppler_hz', 'Pseudorange_m', 'RX_time', 'TOW',
    'Carrier_phase', 'EC', 'LC', 'PC', 'PIP', 'PQP', 'TCD', 'CN0'
]

NUM_FEATURES = len(FEATURE_COLS)
NUM_CHANNELS = 8  # ch0 through ch7

# Autoencoder hyperparameters
ENCODING_DIM = 6  # bottleneck dimension
EPOCHS = 50
BATCH_SIZE = 256
VALIDATION_SPLIT = 0.1

# Anomaly detection threshold percentile (on training reconstruction errors)
THRESHOLD_PERCENTILE = 99


# ==============================================================================
# Data Loading & Preprocessing
# ==============================================================================
def load_and_preprocess(csv_path, is_train=True):
    """Load a CSV file and preprocess it for the autoencoder.
    
    Returns:
        times: sorted unique time values
        channel_data: dict mapping channel_name -> DataFrame of diff features (indexed by time)
        labels: dict mapping time -> spoofed label (only for training data)
    """
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows")

    # Identify rows that are valid numeric data
    # The first few rows of train.csv have channel names as values (placeholder rows)
    # We can detect these because numeric columns will fail to convert
    # Convert feature columns to numeric, coercing errors to NaN
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Also convert 'time' and 'PRN' to numeric
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df['PRN'] = pd.to_numeric(df['PRN'], errors='coerce')
    if is_train:
        df['spoofed'] = pd.to_numeric(df['spoofed'], errors='coerce')

    # Drop rows where any feature is NaN (placeholder rows)
    df = df.dropna(subset=FEATURE_COLS + ['time'])
    print(f"  After cleaning: {len(df)} rows")

    # Sort by time and channel
    df = df.sort_values(['time', 'channel']).reset_index(drop=True)

    # Get sorted unique times
    times = sorted(df['time'].unique())

    # Build per-channel data
    channels = sorted(df['channel'].unique())
    channel_data = {}

    for ch in channels:
        ch_df = df[df['channel'] == ch].copy()
        ch_df = ch_df.set_index('time')
        ch_df = ch_df.sort_index()

        # Extract feature values
        features = ch_df[FEATURE_COLS].copy()

        # Compute diffs (change between consecutive timesteps)
        features_diff = features.diff().fillna(0)

        channel_data[ch] = features_diff

    # Build labels dict (per time)
    labels = {}
    if is_train:
        for t in times:
            time_rows = df[df['time'] == t]
            # A timestep is spoofed if ANY of its channels is labeled spoofed
            labels[t] = int(time_rows['spoofed'].max())

    return times, channel_data, labels, channels


def build_feature_matrix(times, channel_data, channels):
    """Build a feature matrix where each row = one timestep, 
    columns = concatenated diff features across all channels.
    
    Shape: (num_timesteps, num_channels * num_features)
    """
    rows = []
    valid_times = []
    for t in times:
        row = []
        valid = True
        for ch in channels:
            if t in channel_data[ch].index:
                vals = channel_data[ch].loc[t].values
                if len(vals) == NUM_FEATURES:
                    row.extend(vals)
                else:
                    valid = False
                    break
            else:
                valid = False
                break
        if valid and len(row) == NUM_CHANNELS * NUM_FEATURES:
            rows.append(row)
            valid_times.append(t)

    X = np.array(rows, dtype=np.float64)
    return X, valid_times


# ==============================================================================
# Autoencoder Model
# ==============================================================================
def build_autoencoder(input_dim, encoding_dim):
    """Build a simple linear autoencoder (matching the original project's approach)."""
    input_layer = Input(shape=(input_dim,))

    # Encoder
    encoded = Dense(encoding_dim * 4, activation='relu')(input_layer)
    encoded = Dense(encoding_dim * 2, activation='relu')(encoded)
    encoded = Dense(encoding_dim, activation='relu')(encoded)

    # Decoder
    decoded = Dense(encoding_dim * 2, activation='relu')(encoded)
    decoded = Dense(encoding_dim * 4, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')

    return autoencoder


# ==============================================================================
# Main Pipeline
# ==============================================================================
def main():
    print("=" * 60)
    print("GNSS Spoof Detector - Prediction Pipeline")
    print("=" * 60)

    # 1. Load and preprocess training data
    print("\n[Step 1] Loading training data...")
    train_times, train_channel_data, train_labels, channels = load_and_preprocess(TRAIN_CSV, is_train=True)
    print(f"  Found {len(train_times)} unique timesteps, {len(channels)} channels")

    # 2. Build feature matrices
    print("\n[Step 2] Building feature matrices...")
    X_train_all, train_valid_times = build_feature_matrix(train_times, train_channel_data, channels)
    print(f"  Training feature matrix shape: {X_train_all.shape}")

    # Separate clean (non-spoofed) and spoofed samples
    train_labels_arr = np.array([train_labels.get(t, 0) for t in train_valid_times])
    clean_mask = train_labels_arr == 0
    X_train_clean = X_train_all[clean_mask]
    print(f"  Clean training samples: {X_train_clean.shape[0]}")
    print(f"  Spoofed training samples: {np.sum(~clean_mask)}")

    # Replace any remaining NaN/Inf with 0
    X_train_clean = np.nan_to_num(X_train_clean, nan=0.0, posinf=0.0, neginf=0.0)

    # 3. Scale features
    print("\n[Step 3] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)

    # 4. Train autoencoder
    print("\n[Step 4] Training autoencoder...")
    input_dim = X_train_scaled.shape[1]
    autoencoder = build_autoencoder(input_dim, ENCODING_DIM)
    autoencoder.summary()

    history = autoencoder.fit(
        X_train_scaled, X_train_scaled,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        shuffle=True,
        verbose=1
    )

    # Save the trained model
    autoencoder.save(MODEL_SAVE_PATH)
    print(f"  Model saved to {MODEL_SAVE_PATH}")

    # 5. Determine threshold from training data reconstruction errors
    print("\n[Step 5] Computing threshold...")
    X_train_all_scaled = scaler.transform(np.nan_to_num(X_train_all, nan=0.0, posinf=0.0, neginf=0.0))
    train_pred = autoencoder.predict(X_train_all_scaled, verbose=0)
    train_errors = np.mean(np.power(X_train_all_scaled - train_pred, 2), axis=1)

    # Use only clean samples to set threshold
    clean_errors = train_errors[clean_mask]
    threshold = np.percentile(clean_errors, THRESHOLD_PERCENTILE)
    print(f"  Threshold (percentile {THRESHOLD_PERCENTILE}): {threshold:.6f}")

    # Quick validation on training data
    train_predictions = (train_errors > threshold).astype(int)
    print(f"\n  --- Training set validation ---")
    print(f"  Total samples: {len(train_labels_arr)}")
    print(f"  Actual spoofed: {np.sum(train_labels_arr == 1)}")
    print(f"  Predicted spoofed: {np.sum(train_predictions == 1)}")
    tp = np.sum((train_predictions == 1) & (train_labels_arr == 1))
    fp = np.sum((train_predictions == 1) & (train_labels_arr == 0))
    fn = np.sum((train_predictions == 0) & (train_labels_arr == 1))
    tn = np.sum((train_predictions == 0) & (train_labels_arr == 0))
    print(f"  TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
        print(f"  Precision: {precision:.4f}")
    if (tp + fn) > 0:
        recall = tp / (tp + fn)
        print(f"  Recall: {recall:.4f}")

    # 6. Load and preprocess test data
    print("\n[Step 6] Loading test data...")
    test_times, test_channel_data, _, test_channels = load_and_preprocess(TEST_CSV, is_train=False)
    print(f"  Found {len(test_times)} unique timesteps")

    # 7. Build test feature matrix and predict
    print("\n[Step 7] Making predictions on test data...")
    X_test, test_valid_times = build_feature_matrix(test_times, test_channel_data, test_channels)
    print(f"  Test feature matrix shape: {X_test.shape}")

    X_test_scaled = scaler.transform(np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0))
    test_pred = autoencoder.predict(X_test_scaled, verbose=0)
    test_errors = np.mean(np.power(X_test_scaled - test_pred, 2), axis=1)

    # Classify and compute confidence
    test_spoofed = (test_errors > threshold).astype(int)

    # Confidence: normalized reconstruction error (clipped to [0, 1])
    # Higher error = higher confidence of spoofing
    max_error = max(np.max(test_errors), threshold * 2)
    test_confidence = np.clip(test_errors / max_error, 0.0, 1.0)

    print(f"  Predicted spoofed: {np.sum(test_spoofed == 1)} out of {len(test_spoofed)}")

    # 8. Create submission
    print("\n[Step 8] Creating submission...")
    submission = pd.read_csv(SUBMISSION_FORMAT_CSV)
    print(f"  Submission format has {len(submission)} rows")

    # Build a mapping from time -> (spoofed, confidence)
    predictions_map = {}
    for i, t in enumerate(test_valid_times):
        predictions_map[int(t)] = (test_spoofed[i], round(float(test_confidence[i]), 6))

    # Fill in submission
    spoofed_values = []
    confidence_values = []
    for _, row in submission.iterrows():
        t = int(row['time'])
        if t in predictions_map:
            sp, conf = predictions_map[t]
            spoofed_values.append(sp)
            confidence_values.append(conf)
        else:
            # Default: not spoofed, low confidence
            spoofed_values.append(0)
            confidence_values.append(0.0)

    submission['Spoofed'] = spoofed_values
    submission['Confidence'] = confidence_values

    submission.to_csv(OUTPUT_CSV, index=False)
    print(f"  Submission saved to {OUTPUT_CSV}")
    print(f"  Total rows: {len(submission)}")
    print(f"  Spoofed: {sum(spoofed_values)}")
    print(f"  Not spoofed: {len(spoofed_values) - sum(spoofed_values)}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
