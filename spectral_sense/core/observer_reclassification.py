from collections import Counter

import numpy as np
from scipy.io import wavfile


WINDOW_SAMPLES = 2048
MAX_CLASSIFICATIONS = 5


def _wav_to_iq(data):
    data = np.asarray(data)

    if data.ndim == 1:
        i_samples = data
        q_samples = np.zeros(data.shape, dtype=data.dtype)
    elif data.ndim == 2 and data.shape[1] == 2:
        i_samples, q_samples = data[:, 0], data[:, 1]
    else:
        raise ValueError(f"Expected mono or two-channel IQ WAV data, got shape {data.shape}")

    if data.dtype.kind == "u":
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        i_samples = (i_samples.astype(np.float32) - midpoint) / midpoint
        q_samples = (q_samples.astype(np.float32) - midpoint) / midpoint
    elif data.dtype.kind == "i":
        scale = max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max)
        i_samples = i_samples.astype(np.float32) / scale
        q_samples = q_samples.astype(np.float32) / scale
    else:
        i_samples = i_samples.astype(np.float32)
        q_samples = q_samples.astype(np.float32)

    return (i_samples + 1j * q_samples).astype(np.complex64)


def classify_unknown_channels(manager, classify_window=None, is_cancelled=None):
    """Return majority labels, insufficient-sample count, and capture read issues."""
    if classify_window is None:
        from .classifier.infra import classify_window

    results = {}
    skipped = 0
    issues = []

    for channel in manager.get_channels():
        if is_cancelled is not None and is_cancelled():
            break
        if (channel.modulation or "").strip().lower() != "unknown":
            continue

        predictions = []
        pending = np.empty(0, dtype=np.complex64)

        try:
            captures = manager.get_captures(channel.id)
        except (OSError, KeyError, ValueError) as exc:
            issues.append(f"Channel {channel.id}: {exc}")
            skipped += 1
            continue

        for capture in captures:
            if is_cancelled is not None and is_cancelled():
                return results, skipped, issues

            try:
                _, data = wavfile.read(str(capture["path"]))
                iq = _wav_to_iq(data)
            except (OSError, KeyError, ValueError) as exc:
                issues.append(
                    f"Channel {channel.id}, {capture.get('capture_file', '?')}: {exc}"
                )
                continue

            pending = np.concatenate((pending, iq))
            while pending.size >= WINDOW_SAMPLES and len(predictions) < MAX_CLASSIFICATIONS:
                window = pending[:WINDOW_SAMPLES]
                pending = pending[WINDOW_SAMPLES:]
                label, _, _ = classify_window(window)
                predictions.append(str(label))

            if len(predictions) >= MAX_CLASSIFICATIONS:
                break

        if predictions:
            counts = Counter(predictions)
            results[channel.id] = max(predictions, key=counts.get)
        else:
            skipped += 1

    return results, skipped, issues
