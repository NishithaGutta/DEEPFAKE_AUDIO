"""
Prediction Module

This module loads a trained machine learning model and predicts whether
an input audio file is Real or Fake based on extracted audio features.
"""
# Standard library imports
import pickle
from pathlib import Path
# Local module import
from feature_extraction import extract_features
"""
Model Path Configuration
 Define the path to the trained model file
The model is stored inside the "models" directory of the project
"""

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "deepfake_model.pkl"
# Prediction Function
def predict_audio(file_path: str) -> dict:
    """
    Predict whether an audio file is Real or Fake.

    This function loads the trained model, extracts features from the
    given audio file, performs prediction, and returns the results.

    Args:
        file_path (str): Path to the input audio file.

    Returns:
        dict: A dictionary containing prediction results including:
              - verdict (Real Audio / Fake Audio)
              - confidence score
              - probability of fake audio
              - probability of real audio
              - input file name
    """
    # Check if the trained model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Please train the model first."
        )
    # Load the trained machine learning model
    with open(MODEL_PATH, "rb") as f
        model = pickle.load(f)
    # Extract audio features
    features = extract_features(file_path)

    # Reshape features to match the model input format (2D array)
    features_2d = features.reshape(1, -1)
    # Perform prediction
    prediction = model.predict(features_2d)[0]
    probabilities = model.predict_proba(features_2d)[0]
    # Extract class probabilities
    fake_prob = float(probabilities[1]) if len(probabilities) > 1 else 0.0
    real_prob = float(probabilities[0])
    # Determine final verdict
    verdict = "Fake Audio" if prediction == 1 else "Real Audio"
    # Select highest probability as confidence
    confidence = max(fake_prob, real_prob)
    # Return prediction results
    return {
        "verdict": verdict,
        "confidence": round(confidence * 100, 2),
        "fake_prob": round(fake_prob, 4),
        "real_prob": round(real_prob, 4),
        "file": file_path
    }
# Command Line Interface (CLI)
if __name__ == "__main__":
    import sys
  # Ensure an audio file path is provided as argument
    if len(sys.argv) < 2:
        print("Usage: python predict.py <audio_file>")
        sys.exit(1)

    audio_file = sys.argv[1]

    try:
        # Perform prediction
        result = predict_audio(audio_file)
        # Display results in formatted output
        print(f"\n{'─'*44}")
        print(f"  File       : {Path(result['file']).name}")
        print(f"  Verdict    : {result['verdict']}")
        print(f"  Confidence : {result['confidence']}%")
        print(f"  P(fake)    : {result['fake_prob']}")
        print(f"  P(real)    : {result['real_prob']}")
        print(f"{'─'*44}\n")
     except Exception as e:
        # Handle errors gracefully
        print(f"Error: {e}")
        sys.exit(1)

