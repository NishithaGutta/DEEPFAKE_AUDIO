"""
Training Module

Defines the training routine for the deepfake audio classifier. The model is
trained using features and labels and persisted to disk for later use.
"""

from sklearn.ensemble import RandomForestClassifier
import pickle
import numpy as np

from data_loader import load_protocol
from preprocess import preprocess_audio
from feature_extraction import extract_features_from_audio


def train_model(X, y):
    """
    Train a RandomForestClassifier and serialize it to a file.

    Args:
        X (array-like): Feature matrix for training samples.
        y (array-like): Corresponding labels for the training samples.

    Returns:
        None
    """

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    with open("models/deepfake_model.pkl", "wb") as f:
        pickle.dump(model, f)

    print("Model trained and saved")


def train_from_protocol(protocol_path, audio_folder):
    """
    Convenience wrapper that builds training data on the fly from a protocol file.

    Uses generators from :mod:`data_loader` so that entries are processed one at a
    time; memory spikes are limited to storing the feature matrix for fitting.
    Features are cast to ``np.float32`` to cut memory footprint in half compared
    to the default ``float64``.

    Args:
        protocol_path (str): Path to the protocol file.
        audio_folder (str): Directory containing the audio files referenced by the protocol.

    Returns:
        None
    """

    X_list = []
    y_list = []
    for filepath, label in load_protocol(protocol_path, audio_folder):
        audio, sr = preprocess_audio(filepath)
        feats = extract_features_from_audio(audio, sr)
        X_list.append(feats.astype(np.float32))
        y_list.append(int(label))

    if X_list:
        X = np.vstack(X_list)
        train_model(X, y_list)
    else:
        print("No training samples found.")