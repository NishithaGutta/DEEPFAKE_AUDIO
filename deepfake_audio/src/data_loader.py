"""
Data Loader Module

This module provides functionality for loading and processing protocol files
used in deepfake audio detection datasets.
"""

import os


def load_protocol(protocol_path, audio_folder):
    """
    Lazily iterate over a protocol file yielding file paths and labels.

    The function returns a generator rather than a list to reduce peak memory
    usage when the protocol contains many entries. Callers can iterate over the
    result and process each item on the fly.

    Args:
        protocol_path (str): Path to the protocol file containing filename and label pairs.
        audio_folder (str): Path to the folder containing the audio files.

    Yields:
        tuple: (filepath, label) for each line in the protocol file.
    """
    # read the protocol one line at a time
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            filename = parts[0] + ".flac"
            label = parts[1]
            filepath = os.path.join(audio_folder, filename)
            yield filepath, label