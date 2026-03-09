# GNSS Spoof Detector

This project is aimed at detecting GNSS (Global Navigation Satellite System) spoofing attacks using a Deep Learning-based approach. The primary model uses a **Linear Autoencoder** to learn the patterns of normal, clean GNSS signal data, and detects anomalies (spoofed signals) based on reconstruction error.

## Real-world Applications

GNSS signals are essential for navigation, time synchronization, and tracking, but they can be easily spoofed (faked) to manipulate a device's perceived location or time. This project specifically monitors the following internal signal characteristics to detect spoofing:
*   **C/N0 (Carrier-to-Noise density ratio):** Significant fluctuations happen during an attack.
*   **Carrier Doppler Shift**
*   **Pseudorange Measurement**
*   **Prompt Correlator values**

---

## Project Structure

The project currently operates as an automated prediction pipeline that processes raw GNSS receiver output files (CSVs) into detection predictions.

- `spoof_detector/predict.py`: The core machine learning pipeline. It handles data preprocessing, training the Autoencoder on clean data, determining an anomaly threshold, and inferring spoofed instances from the test set.
- `train.csv`: Contains the clean (and partially labeled) GNSS data used for training the model.
- `test.csv`: Contains the unlabelled test data that the model will evaluate.
- `submission_format.csv`: The expected output template.
- `submission.csv`: The final generated output of the script containing predictions.
- `spoof_detector/autoencoder_model_new.keras`: The saved autoencoder model generated after training.

---

## How it Works

The pipeline defined in `predict.py` executes the following steps:
1. **Data Loading:** Loads `train.csv` and drops invalid rows.
2. **Preprocessing:** Groups the data by time and channel, extracting the difference (`diff()`) between consecutive timesteps for key numerical features.
3. **Training:** Trains a Linear Autoencoder purely on the clean (non-spoofed) time windows.
4. **Threshold Selection:** Uses the 99th percentile of the reconstruction Mean Squared Error (MSE) from the clean training set as the anomaly boundary.
5. **Inference:** Feeds the `test.csv` data into the model. Any timestep with a reconstruction error higher than the threshold is flagged as a spoofing attack.
6. **Submission Output:** The script writes the final predictions to `submission.csv`.

---

## Getting Started

### Prerequisites

Ensure you have Python 3 installed, along with the required machine learning libraries. It is highly recommended to use a virtual environment.

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# .\venv\Scripts\activate   # On Windows

# Install requirements
pip install numpy pandas scikit-learn tensorflow
```

### Running the Detector

To train the model and generate predictions, simply run the Python pipeline while in the root directory:

```bash
# Ensure your virtual environment is activated
source venv/bin/activate

# Run the prediction pipeline
python spoof_detector/predict.py
```

Upon completion, you will see `submission.csv` generated in your project root, containing timestamps, spoofing classifications (1 for spoofed, 0 for normal), and a confidence score for each timestep.
