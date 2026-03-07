"""
Feature Extraction Module

This module handles extracting audio features (MFCCs) from input files
which are used for training and inference in the deepfake detection pipeline.
"""

import librosa
import numpy as np


def extract_features_from_audio(audio, sr):
    """
    Compute MFCC features from a preloaded audio signal.

    Args:
        audio (np.ndarray): Audio time series.
        sr (int): Sampling rate of `audio`.

    Returns:
        numpy.ndarray: 1D array containing the mean MFCC coefficients.
    """
    # Compute MFCC features (13 coefficients by default)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    # Take mean across time frames to get a fixed-size vector
    return np.mean(mfcc.T, axis=0)


def extract_features(file_path):
    """
    Read an audio file and compute its MFCC feature vector.

    This wrapper loads the file and defers to
    :func:`extract_features_from_audio` so that callers who already have the
    audio signal can skip the disk read.

    Args:
        file_path (str): Path to an audio file.

    Returns:
        numpy.ndarray: 1D array containing the mean MFCC coefficients.
    """
    audio, sr = librosa.load(file_path, sr=None)
    return extract_features_from_audio(audio, sr)