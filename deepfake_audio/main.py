"""
Entry point for the deepfake audio demo.

This script imports the prediction helper and runs a single hard-coded
example. In a full application you'd replace the sample usage with command-
line argument parsing or a GUI.
"""

from src.predict import predict_audio


def main():
    # path to a demonstration audio file (adjust as needed)
    test_file = "dataset/archive/kaggle/real/sample.wav"

    # perform the prediction and display the result
    predict_audio(test_file)


if __name__ == "__main__":
    main()