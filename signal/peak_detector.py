import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
import evaluation

def predict(data, peak_distance=10, peak_prominence=0.02):
    predictions = []

    for instance in data:
        signal = instance['signal']
        peaks, _ = find_peaks(signal, distance=peak_distance, prominence=peak_prominence)
        
        pulses = np.zeros_like(signal)
        pulses[peaks] = 1
        predictions.append(pulses)

    return predictions


def cross_validate(data, peak_distance=10, peak_prominence=0.02, K=5, tolerance=3):
    idx = np.random.default_rng(0).permutation(len(data))

    results = {
        'precision': [],
        'recall': [],
        'f1_score': [],
        'mate': []
    }

    for test_idx in np.array_split(idx, K):
        test_data = [data[i] for i in test_idx]
        
        predictions = []
        truth = []

        for instance in test_data:
            signal = instance['signal']
            peaks, _ = find_peaks(signal, distance=peak_distance, prominence=peak_prominence)
            
            pulses = np.zeros_like(signal)
            pulses[peaks] = 1

            predictions.append(pulses)
            truth.append(instance['axles']['expert'] if instance['manual_label'] else instance['axles']['final'])

        precision, recall, f1_score, mate, _, _, _, _ = evaluation.evaluate_predictions(predictions, truth, class_threshold=0.5, tolerance=tolerance, filter_kernel_size=0)

        results['precision'].append(precision)
        results['recall'].append(recall)
        results['f1_score'].append(f1_score)
        results['mate'].append(mate)

    print(f"Precision: {np.mean(results['precision']):.4f} ± {np.std(results['precision']):.4f}, Recall: {np.mean(results['recall']):.4f} ± {np.std(results['recall']):.4f}, F1-Score: {np.mean(results['f1_score']):.4f} ± {np.std(results['f1_score']):.4f}, MATE: {np.mean(results['mate']):.4f} ± {np.std(results['mate']):.4f}")
    print()