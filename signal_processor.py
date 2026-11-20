"""Чистые функции обработки ЭКГ; не зависят от веб-фреймворка."""
import numpy as np
from scipy.signal import butter, detrend, find_peaks, sosfiltfilt
import config as cfg


def validate_signal(data, fs):
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or not cfg.MIN_SAMPLES <= x.size <= cfg.MAX_SAMPLES:
        raise ValueError(f'Нужен одномерный сигнал длиной {cfg.MIN_SAMPLES}–{cfg.MAX_SAMPLES} отсчетов')
    if not np.all(np.isfinite(x)):
        raise ValueError('NaN и бесконечности запрещены')
    if not np.isfinite(fs) or fs <= 2 * cfg.CUTOFF_HZ:
        raise ValueError('fs должна быть конечной и больше 70 Гц')
    return x


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    x = validate_signal(raw_data, fs)
    # detrend поддерживает constant/linear; полином удаляется отдельно.
    linear_removed = detrend(x, type='linear')
    t = np.linspace(-1.0, 1.0, x.size)
    coeff = np.polynomial.polynomial.polyfit(t, linear_removed, cfg.POLYNOMIAL_DEGREE)
    baseline_removed = linear_removed - np.polynomial.polynomial.polyval(t, coeff)
    sos = butter(cfg.FILTER_ORDER, cfg.CUTOFF_HZ, fs=fs, btype='lowpass', output='sos')
    y = sosfiltfilt(sos, baseline_removed)
    if not np.all(np.isfinite(y)):
        raise ValueError('Численная ошибка фильтрации')
    return y


def detect_complexes(filtered_data: np.ndarray, fs: float) -> list:
    """R — положительный пик; Q/S — ближайшие строгие локальные минимумы."""
    y = np.asarray(filtered_data, dtype=float)
    span = float(np.ptp(y))
    if span <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(y)))):
        return []
    peaks, _ = find_peaks(y, distance=max(1, int(round(cfg.R_MIN_DISTANCE_SECONDS * fs))),
                          prominence=cfg.R_PROMINENCE_FRACTION * span)
    minima, _ = find_peaks(-y)
    window = max(1, int(round(cfg.QS_WINDOW_SECONDS * fs)))
    complexes = []
    for r in peaks:
        left = minima[(minima < r) & (minima >= r-window)]
        right = minima[(minima > r) & (minima <= r+window)]
        if not left.size or not right.size:
            continue
        q, s = int(left[-1]), int(right[0])
        if min(y[r]-y[q], y[r]-y[s]) < cfg.MIN_COMPLEX_AMPLITUDE_FRACTION * span:
            continue
        complexes.append({'q_index': q, 'r_index': int(r), 's_index': s})
    return complexes


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    return sorted({c[k] for c in detect_complexes(filtered_data, fs)
                   for k in ('q_index', 's_index')})


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    y = np.asarray(filtered_data, dtype=float)
    event_set = set(event_indices)
    complexes = [c for c in detect_complexes(y, fs)
                 if c['q_index'] in event_set and c['s_index'] in event_set]
    amplitudes, asymmetries = [], []
    for c in complexes:
        q, r, s = (c[k] for k in ('q_index', 'r_index', 's_index'))
        amplitudes.append(float(y[r] - (y[q]+y[s])/2))
        asymmetries.append(float(((r-q)-(s-r))/(s-q)))
    return {'complex_count': len(complexes),
            'mean_qrs_amplitude': float(np.mean(amplitudes)) if amplitudes else None,
            'mean_qrs_asymmetry_index': float(np.mean(asymmetries)) if asymmetries else None,
            'qrs_amplitudes': amplitudes, 'qrs_asymmetry_indices': asymmetries}


def process_biosignal(raw_signal_list: list, fs: float = cfg.DEFAULT_FS) -> dict:
    raw = validate_signal(raw_signal_list, fs)
    filtered = filter_signal(raw, fs)
    complexes = detect_complexes(filtered, fs)
    events = sorted({c[k] for c in complexes for k in ('q_index', 's_index')})
    return {'raw_signal': raw.tolist(), 'filtered_signal': filtered.tolist(),
            'detected_events': events, 'qrs_complexes': complexes,
            'calculated_features': extract_features(filtered, events, fs)}
