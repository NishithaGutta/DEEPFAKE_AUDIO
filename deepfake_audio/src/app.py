from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import librosa
import pickle

app = Flask(__name__)

# Folder to store uploaded audio
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained Random Forest model
model = pickle.load(open("model.pkl", "rb"))


# Function to extract MFCC features
def extract_features(file_path):

    audio, sr = librosa.load(file_path, duration=3)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)

    mfcc_scaled = np.mean(mfcc.T, axis=0)

    return mfcc_scaled.reshape(1, -1)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Audio detection API
@app.route("/detect", methods=["POST"])
def detect():

    if "audio" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["audio"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # Extract features
    features = extract_features(path)

    # Prediction using Random Forest
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0]

    confidence = round(max(prob) * 100, 2)

    result = "Real Audio" if prediction == 0 else "Fake Audio"

    return jsonify({
        "prediction": result,
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=True)