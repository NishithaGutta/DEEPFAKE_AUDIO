"""
Prediction Module

Loads a trained model and classifies new audio files as real or fake based on
extracted features.
"""

import pickle
import os
from feature_extraction import extract_features

# location of the serialized model artifact
MODEL_PATH = os.path.join("models", "deepfake_model.pkl")


def predict_audio(file_path):
    """
    Load the trained model and make a prediction on a single audio file.

    Args:
        file_path (str): Path to the audio file to classify.

    Returns:
        None: prints the classification result to stdout.
    """

    # deserialize the previously trained classifier
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # extract features from the provided audio file
    features = extract_features(file_path)

    # model.predict expects a 2D array-like input
    prediction = model.predict([features])

    # interpret and display the result
    if prediction[0] == 0:
        print("Real Audio")
    else:
        print("Fake Audio")


if __name__ == "__main__":
    # simple command-line usage example
    test_file = "dataset/archive/kaggle/real/sample.wav"
    predict_audio(test_file)

