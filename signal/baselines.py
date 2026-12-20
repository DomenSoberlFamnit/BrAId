import numpy as np
import evaluation

def compare(data, key_predictions, key_truth, tolerance=3):
    predictions = [record['axles'][key_predictions] for record in data]
    truth = [record['axles'][key_truth] for record in data]
    
    precision, recall, f1_score, mate, _, _, _, _ = evaluation.evaluate_predictions(predictions, truth, class_threshold=0.5, tolerance=tolerance, filter_kernel_size=0, progress=False)
    
    print(f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1_score:.4f}, MATE: {mate:.4f}')
    
    print()