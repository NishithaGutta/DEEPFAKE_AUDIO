"""
Audio Preprocessing Module

Provides functionality for loading, resampling, trimming silence, and
normalizing audio files before feature extraction.
"""

import librosa
import numpy as np


def preprocess_audio(file_path, target_sr=16000):
    """
    Preprocess an audio file for model training or inference.

    Steps performed:
        1. Load the audio file with its original sampling rate
        2. Resample to the target sampling rate (default 16 kHz)
        3. Trim leading/trailing silence
        4. Normalize amplitude to [-1, 1]

    Args:
        file_path (str): Path to the audio file to preprocess.
        target_sr (int): Desired sampling rate after resampling.

    Returns:
        tuple: (audio, sr) where audio is the processed waveform array and
               sr is the sampling rate (equal to target_sr).
    """

    # Load the audio at the original sample rate
    audio, sr = librosa.load(file_path, sr=None)

    # Resample to the target sample rate if necessary
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Remove leading and trailing silence from the audio signal
    audio, _ = librosa.effects.trim(audio)

    # Scale the audio to a [-1, 1] range for normalization
    audio = audio / np.max(np.abs(audio))

    return audio, sr