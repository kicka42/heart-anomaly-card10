"""
Signal Processing Module
========================
ECG signal processing utilities for filtering, R-peak detection,
and HRV (Heart Rate Variability) calculation.
"""
import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from typing import List, Optional, Dict, Tuple


def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    fs: int = 128,
    order: int = 4
) -> np.ndarray:
    """
    Apply bandpass filter to remove noise and baseline wander.

    Args:
        data: Input ECG signal
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        fs: Sample rate (Hz)
        order: Filter order

    Returns:
        Filtered signal
    """
    if len(data) < order * 3:
        return data

    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    # Clamp to valid range
    low = max(0.001, min(low, 0.99))
    high = max(low + 0.01, min(high, 0.99))

    b, a = signal.butter(order, [low, high], btype="band")

    # Use filtfilt for zero-phase filtering
    try:
        return signal.filtfilt(b, a, data)
    except ValueError:
        return data


def notch_filter(
    data: np.ndarray,
    freq: float = 50.0,
    fs: int = 128,
    q: float = 30.0
) -> np.ndarray:
    """
    Apply notch filter to remove powerline interference (50/60 Hz).

    Args:
        data: Input ECG signal
        freq: Notch frequency (Hz)
        fs: Sample rate (Hz)
        q: Quality factor

    Returns:
        Filtered signal
    """
    if len(data) < 10:
        return data

    nyq = 0.5 * fs
    w0 = freq / nyq

    if w0 >= 1.0:
        return data

    b, a = signal.iirnotch(w0, q)

    try:
        return signal.filtfilt(b, a, data)
    except ValueError:
        return data


def detect_r_peaks(
    ecg_signal: np.ndarray,
    fs: int = 128,
    min_distance: float = 0.4
) -> np.ndarray:
    """
    Detect R-peaks in ECG signal using peak detection.

    Args:
        ecg_signal: Filtered ECG signal
        fs: Sample rate (Hz)
        min_distance: Minimum distance between peaks (seconds)

    Returns:
        Array of R-peak indices
    """
    if len(ecg_signal) < fs:
        return np.array([])

    # Apply bandpass filter if not already filtered
    filtered = bandpass_filter(ecg_signal, fs=fs)

    # Calculate thresholds
    std = np.std(filtered)
    if std == 0:
        return np.array([])

    # Minimum samples between peaks
    min_samples = int(min_distance * fs)

    # Detect peaks
    peaks, properties = find_peaks(
        filtered,
        distance=min_samples,
        height=std * 0.5,
        prominence=std * 0.3
    )

    return peaks


def calculate_rr_intervals(r_peaks: np.ndarray, fs: int = 128) -> np.ndarray:
    """
    Calculate R-R intervals in milliseconds.

    Args:
        r_peaks: Array of R-peak indices
        fs: Sample rate (Hz)

    Returns:
        Array of R-R intervals in milliseconds
    """
    if len(r_peaks) < 2:
        return np.array([])

    rr_samples = np.diff(r_peaks)
    rr_ms = (rr_samples / fs) * 1000

    return rr_ms


def filter_rr_intervals(
    rr_intervals: np.ndarray,
    min_rr: float = 300,
    max_rr: float = 2000
) -> np.ndarray:
    """
    Filter out physiologically implausible R-R intervals.

    Args:
        rr_intervals: R-R intervals in milliseconds
        min_rr: Minimum valid R-R (ms) - corresponds to 200 BPM
        max_rr: Maximum valid R-R (ms) - corresponds to 30 BPM

    Returns:
        Filtered R-R intervals
    """
    if len(rr_intervals) == 0:
        return rr_intervals

    mask = (rr_intervals >= min_rr) & (rr_intervals <= max_rr)
    return rr_intervals[mask]


def calculate_hrv_metrics(rr_intervals: np.ndarray) -> Optional[Dict]:
    """
    Calculate HRV (Heart Rate Variability) metrics.

    Time-domain metrics:
    - SDNN: Standard deviation of NN intervals
    - RMSSD: Root mean square of successive differences
    - pNN50: Percentage of successive intervals > 50ms
    - Mean HR: Mean heart rate in BPM

    Args:
        rr_intervals: R-R intervals in milliseconds

    Returns:
        Dictionary of HRV metrics or None if insufficient data
    """
    if len(rr_intervals) < 2:
        return None

    rr = np.array(rr_intervals)

    # Filter outliers
    rr = filter_rr_intervals(rr)
    if len(rr) < 2:
        return None

    # SDNN - Standard deviation of NN intervals
    sdnn = np.std(rr, ddof=1)

    # RMSSD - Root mean square of successive differences
    successive_diff = np.diff(rr)
    rmssd = np.sqrt(np.mean(successive_diff ** 2))

    # pNN50 - Percentage of successive intervals differing by > 50ms
    nn50 = np.sum(np.abs(successive_diff) > 50)
    pnn50 = (nn50 / len(successive_diff)) * 100 if len(successive_diff) > 0 else 0

    # Mean heart rate
    mean_rr = np.mean(rr)
    mean_hr = 60000 / mean_rr if mean_rr > 0 else 0

    # Min/Max heart rate
    min_hr = 60000 / np.max(rr) if np.max(rr) > 0 else 0
    max_hr = 60000 / np.min(rr) if np.min(rr) > 0 else 0

    return {
        "sdnn": float(sdnn),
        "rmssd": float(rmssd),
        "pnn50": float(pnn50),
        "mean_hr": float(mean_hr),
        "min_hr": float(min_hr),
        "max_hr": float(max_hr),
        "mean_rr": float(mean_rr),
        "num_intervals": len(rr),
    }


def calculate_bpm_from_rr(rr_intervals: np.ndarray) -> float:
    """
    Calculate instantaneous BPM from recent R-R intervals.

    Args:
        rr_intervals: R-R intervals in milliseconds

    Returns:
        BPM value or 0 if cannot calculate
    """
    if len(rr_intervals) == 0:
        return 0

    # Use median of recent intervals for stability
    rr = filter_rr_intervals(np.array(rr_intervals))
    if len(rr) == 0:
        return 0

    median_rr = np.median(rr[-5:])  # Last 5 intervals
    if median_rr <= 0:
        return 0

    return 60000 / median_rr


def detect_premature_beats(
    rr_intervals: np.ndarray,
    threshold: float = 0.2
) -> List[int]:
    """
    Detect premature beats (PVCs/PACs) based on R-R interval shortening.

    A premature beat is detected when R-R interval is significantly shorter
    than the running average.

    Args:
        rr_intervals: R-R intervals in milliseconds
        threshold: Relative threshold for detection (0.2 = 20% shorter)

    Returns:
        List of indices where premature beats were detected
    """
    if len(rr_intervals) < 5:
        return []

    rr = np.array(rr_intervals)
    premature_indices = []

    # Use running average
    for i in range(4, len(rr)):
        avg_rr = np.mean(rr[i-4:i])
        if rr[i] < avg_rr * (1 - threshold):
            premature_indices.append(i)

    return premature_indices


def calculate_rr_variability(rr_intervals: np.ndarray) -> float:
    """
    Calculate coefficient of variation of R-R intervals.

    High variability may indicate irregular rhythm.

    Args:
        rr_intervals: R-R intervals in milliseconds

    Returns:
        Coefficient of variation (0-1 range typically)
    """
    if len(rr_intervals) < 2:
        return 0

    rr = filter_rr_intervals(np.array(rr_intervals))
    if len(rr) < 2:
        return 0

    mean_rr = np.mean(rr)
    if mean_rr == 0:
        return 0

    return float(np.std(rr) / mean_rr)


def process_ecg_window(
    ecg_signal: np.ndarray,
    fs: int = 128
) -> Dict:
    """
    Process a window of ECG data and extract all metrics.

    Args:
        ecg_signal: Raw ECG signal
        fs: Sample rate (Hz)

    Returns:
        Dictionary containing:
        - filtered: Filtered ECG signal
        - r_peaks: R-peak indices
        - rr_intervals: R-R intervals (ms)
        - hrv: HRV metrics dict
        - bpm: Current BPM estimate
        - variability: R-R variability coefficient
    """
    # Filter signal
    filtered = bandpass_filter(ecg_signal, fs=fs)

    # Detect R-peaks
    r_peaks = detect_r_peaks(filtered, fs=fs)

    # Calculate R-R intervals
    rr_intervals = calculate_rr_intervals(r_peaks, fs=fs)

    # Calculate metrics
    hrv = calculate_hrv_metrics(rr_intervals)
    bpm = calculate_bpm_from_rr(rr_intervals)
    variability = calculate_rr_variability(rr_intervals)

    return {
        "filtered": filtered,
        "r_peaks": r_peaks,
        "rr_intervals": rr_intervals,
        "hrv": hrv,
        "bpm": bpm,
        "variability": variability,
    }
