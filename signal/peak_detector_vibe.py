import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment

K = 5


def detect_peaks(signal, **kwargs):
    """Return a pulse train like axles/final: 1 at each detected peak, 0 elsewhere.

    kwargs are passed to scipy.signal.find_peaks (e.g. height, prominence, distance).
    """
    peaks, _ = find_peaks(signal, **kwargs)
    pulses = np.zeros_like(signal, dtype=np.float32)
    pulses[peaks] = 1
    return pulses


def truth(r):
    return np.flatnonzero(r['axles']['expert'])


def match_errors(pred, true, tolerance):
    """Match detected to true axles one-to-one (each used at most once), only pairs
    within +/- tolerance samples. Maximises the number of matches, then minimises
    the total error. Returns the absolute errors of the matched pairs."""
    if len(pred) == 0 or len(true) == 0:
        return []
    dist = np.abs(np.subtract.outer(pred, true))
    cost = np.where(dist <= tolerance, dist, (tolerance + 1) * len(true) + 1)
    rows, cols = linear_sum_assignment(cost)
    return [int(dist[i, j]) for i, j in zip(rows, cols) if dist[i, j] <= tolerance]


def scores(pairs, tolerance):
    """Metrics over a list of (predicted positions, true positions) pairs.
    MATE = mean absolute time error (in samples) over the matched axles."""
    errors = [e for p, t in pairs for e in match_errors(p, t, tolerance)]
    tp = len(errors)
    precision = tp / max(sum(len(p) for p, _ in pairs), 1)
    recall = tp / max(sum(len(t) for _, t in pairs), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    mate = np.mean(errors) if errors else np.nan
    return {'precision': precision, 'recall': recall, 'f1': f1, 'mate': mate}


def evaluate(records, tolerance, peak_distance, peak_prominence):
    return scores([(np.flatnonzero(detect_peaks(r['signal'], distance=peak_distance, prominence=peak_prominence)), truth(r))
                   for r in records], tolerance)


def report(name, results):
    print(f'{name}: ' + ', '.join(
        f'{m}={np.mean([s[m] for s in results]):.4f}±{np.std([s[m] for s in results]):.4f}' for m in results[0]))


def cross_validate(data, tolerance=3, peak_distance=10, peak_prominence=0.02):
    """K-fold evaluation on the expert-labelled records: scipy find_peaks with fixed
    parameters and the existing 'weighed' detector are scored on each fold. A detection
    is correct if it is within +/- tolerance samples of a true axle."""
    data = [r for r in data if r['manual_label']]
    idx = np.random.default_rng(0).permutation(len(data))
    results, baseline = [], []

    for test_idx in np.array_split(idx, K):
        test = [data[i] for i in test_idx]
        results.append(evaluate(test, tolerance, peak_distance, peak_prominence))
        baseline.append(scores([(np.flatnonzero(r['axles']['weighed']), truth(r)) for r in test], tolerance))

    print(f'Tolerance: +/-{tolerance} samples, peak_distance={peak_distance}, peak_prominence={peak_prominence}')
    report('scipy find_peaks', results)
    report('weighed (baseline)', baseline)