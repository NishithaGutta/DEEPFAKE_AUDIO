from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import librosa
import pickle

app = Flask(__name__,
            template_folder='../frontend',
            static_folder='../frontend')

# Upload folder
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
MODEL_PATH = "../models/deepfake_model.pk1"

model = None
try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", e)
    model = None


# Feature extraction function
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled.reshape(1, -1)
    except Exception as e:
        print("Feature extraction error:", e)
        return None


# Home route - serve the HTML page
@app.route("/")
def home():
    return render_template("index.html")


# Detection API
@app.route("/detect", methods=["POST"])
def detect():

    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    file = request.files["audio"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    features = extract_features(file_path)

    if features is None:
        return jsonify({"error": "Feature extraction failed"}), 500

    try:
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        confidence = round(float(np.max(probability)) * 100, 2)

        result = "Real Audio" if prediction == 0 else "Fake Audio"

        return jsonify({
            "prediction": result,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
