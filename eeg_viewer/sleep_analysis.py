import numpy as np
from scipy.signal import welch


SLEEP_BANDS = (
    ("Delta", 0.5, 4.0),
    ("Theta", 4.0, 8.0),
    ("Alpha", 8.0, 12.0),
    ("Sigma", 12.0, 16.0),
    ("Beta", 16.0, 30.0),
)

SLEEP_TOTAL_BAND = (0.5, 30.0)
DEFAULT_SLEEP_EPOCH_SEC = 30.0


def _band_power(freq, power, low, high):
    mask = (freq >= low) & (freq < high)
    if np.count_nonzero(mask) < 2:
        return 0.0
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(power[mask], freq[mask]))
    return float(np.trapz(power[mask], freq[mask]))


def compute_sleep_band_summary(signal, fs, epoch_sec=DEFAULT_SLEEP_EPOCH_SEC):
    segment = np.asarray(signal, dtype=np.float64)
    if len(segment) < 8:
        return None
    if np.allclose(segment, segment[0], atol=1e-5):
        return None

    segment = segment - float(np.mean(segment))
    nperseg = min(len(segment), max(8, int(float(fs) * 4)))
    if nperseg < 8:
        return None

    freq, power = welch(segment, fs=float(fs), window="hann", nperseg=nperseg)
    power = np.maximum(power, 1e-18)
    total_power = _band_power(freq, power, *SLEEP_TOTAL_BAND)
    if total_power <= 1e-18:
        return None

    absolute = np.array([_band_power(freq, power, low, high) for _, low, high in SLEEP_BANDS], dtype=np.float32)
    relative = (absolute / max(total_power, 1e-18)).astype(np.float32, copy=False)
    dominant_idx = int(np.argmax(relative)) if len(relative) else 0
    band_names = [name for name, _, _ in SLEEP_BANDS]
    rel_by_name = {name: float(relative[i]) for i, name in enumerate(band_names)}

    return {
        "kind": "SleepBands",
        "bands": band_names,
        "ranges": [(low, high) for _, low, high in SLEEP_BANDS],
        "absolute_power": absolute,
        "relative_power": relative,
        "total_power": float(total_power),
        "dominant_band": band_names[dominant_idx],
        "theta_alpha_ratio": rel_by_name["Theta"] / max(rel_by_name["Alpha"], 1e-12),
        "delta_total_ratio": rel_by_name["Delta"],
        "alpha_total_ratio": rel_by_name["Alpha"],
        "epoch_sec": float(epoch_sec),
    }
