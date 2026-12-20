import numpy as np
import evaluation

METRICS = ('precision', 'recall', 'f1_score', 'mate')


def per_signal_counts(predictions, pulses, class_threshold=0.5, tolerance=3, filter_kernel_size=9):
    """Per-signal TP, FN, FP and summed timing error, shape (n_signals, 4).

    Uses the same pipeline as evaluation.evaluate_predictions, so summing the
    rows and passing them to metrics_from_counts reproduces its pooled metrics.
    """
    counts = np.zeros((len(predictions), 4), dtype=np.float64)

    for i, (pulse, prediction) in enumerate(zip(pulses, predictions)):
        prediction = prediction.flatten()
        pulse_indices = np.flatnonzero(pulse)

        if filter_kernel_size is not None and filter_kernel_size > 1:
            prediction = evaluation.max_filter(prediction, class_threshold, filter_kernel_size)

        detected_positions = np.where(prediction >= class_threshold)[0]
        tp, fn, fp, _, sum_mate = evaluation.prediction_metrics(pulse_indices, detected_positions, tolerance=tolerance)
        counts[i] = (tp, fn, fp, sum_mate)

    return counts


def metrics_from_counts(totals):
    """Pooled precision, recall, F1 and MATE from summed counts.

    `totals` has shape (..., 4) with columns TP, FN, FP, sum_mate, so it works
    on a single row or on a batch of bootstrap replicates at once.
    """
    tp, fn, fp, sum_mate = np.moveaxis(np.asarray(totals, dtype=np.float64), -1, 0)

    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1_score = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        mate = np.where(tp > 0, sum_mate / tp, 0.0)

    return {'precision': precision, 'recall': recall, 'f1_score': f1_score, 'mate': mate}


def paired_bootstrap(counts_a, counts_b, n_boot=10000, alpha=0.05, seed=0, chunk_size=1000):
    """Paired bootstrap of the difference (A - B) in pooled metrics.

    Signals are resampled with replacement; the same resampled signals are
    used for both models in every replicate, which makes the test paired.

    Returns a dict per metric with the observed difference, its percentile
    confidence interval, and a two-sided p-value for H0: difference == 0.
    """
    counts_a = np.asarray(counts_a, dtype=np.float64)
    counts_b = np.asarray(counts_b, dtype=np.float64)
    assert counts_a.shape == counts_b.shape, 'Both models must be evaluated on the same signals.'

    n = counts_a.shape[0]
    rng = np.random.default_rng(seed)

    observed_a = metrics_from_counts(counts_a.sum(axis=0))
    observed_b = metrics_from_counts(counts_b.sum(axis=0))

    deltas = {m: np.empty(n_boot) for m in METRICS}

    # Resampling with replacement == multinomial counts of how often each signal is drawn.
    # Chunked to keep the (chunk, n) weight matrix small.
    for start in range(0, n_boot, chunk_size):
        size = min(chunk_size, n_boot - start)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(np.float64)

        boot_a = metrics_from_counts(weights @ counts_a)
        boot_b = metrics_from_counts(weights @ counts_b)

        for m in METRICS:
            deltas[m][start:start + size] = boot_a[m] - boot_b[m]

    results = {}
    for m in METRICS:
        d = deltas[m]
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])

        # Two-sided p-value: how often the bootstrap distribution crosses zero.
        # The +1 terms avoid reporting p = 0 from a finite number of replicates.
        p_le = (np.sum(d <= 0) + 1) / (n_boot + 1)
        p_ge = (np.sum(d >= 0) + 1) / (n_boot + 1)
        p_value = min(1.0, 2 * min(p_le, p_ge))

        results[m] = {
            'a': float(observed_a[m]),
            'b': float(observed_b[m]),
            'delta': float(observed_a[m] - observed_b[m]),
            'ci_low': float(lo),
            'ci_high': float(hi),
            'p_value': float(p_value),
        }

    return results


def compare_predictions(predictions_a, predictions_b, truth, name_a='A', name_b='B',
                        class_threshold=0.5, tolerance=3, filter_kernel_size=9,
                        n_boot=10000, alpha=0.05, seed=0, verbose=True):
    """Paired bootstrap comparison of two sets of predictions against the same ground truth."""
    assert len(predictions_a) == len(predictions_b) == len(truth), 'Predictions and ground truth must be aligned per signal.'

    kwargs = dict(class_threshold=class_threshold, tolerance=tolerance, filter_kernel_size=filter_kernel_size)
    counts_a = per_signal_counts(predictions_a, truth, **kwargs)
    counts_b = per_signal_counts(predictions_b, truth, **kwargs)

    results = paired_bootstrap(counts_a, counts_b, n_boot=n_boot, alpha=alpha, seed=seed)

    if verbose:
        print_results(results, name_a, name_b, alpha=alpha, n_signals=len(truth), n_boot=n_boot)

    return results


def print_results(results, name_a='A', name_b='B', alpha=0.05, n_signals=None, n_boot=None):
    header = f'Paired bootstrap: {name_a} vs {name_b}'
    if n_signals is not None:
        header += f' ({n_signals} signals'
        header += f', {n_boot} replicates)' if n_boot is not None else ')'
    print(header)

    ci = int(round(100 * (1 - alpha)))
    print(f"{'metric':<10} {name_a:>10} {name_b:>10} {'delta':>10} {f'{ci}% CI':>22} {'p-value':>9}  {'significant':<11}  {'better':<10}")
    for m in METRICS:
        r = results[m]
        significant = r['p_value'] < alpha
        if significant:
            a_better = r['delta'] < 0 if m == 'mate' else r['delta'] > 0
            better = name_a if a_better else name_b
        else:
            better = '-'
        ci_str = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        print(f"{m:<10} {r['a']:>10.4f} {r['b']:>10.4f} {r['delta']:>+10.4f} {ci_str:>22} {r['p_value']:>9.4f}  {('yes' if significant else 'no'):<11}  {better:<10}")
    print(f'(significant: p < {alpha}; MATE: lower is better)')
    print()
