import numpy as np
import dataset
import baselines
import peak_detector
import statistics_paired_bootstrap

TOLERANCE = 3
KERNEL_FILTER_SIZE = 9

data = dataset.load()
data_expert = dataset.filter(data, {'manual_label': True})
truth = dataset.ground_truth(data_expert)

data_validation = dataset.filter(data, {'label_group': 'validation'})
validation_truth = dataset.ground_truth(data_validation)

# How good the generated labels are?

# Is weighed better than detected?
statistics_paired_bootstrap.compare_predictions(
    dataset.pulses_weighed(data_validation),
    dataset.pulses_detected(data_validation),
    validation_truth,
    name_a='weighed',
    name_b='detected',
    tolerance=TOLERANCE,
    filter_kernel_size=0
)

# Is final better than weighed?
statistics_paired_bootstrap.compare_predictions(
    dataset.pulses_final(data_validation),
    dataset.pulses_weighed(data_validation),
    validation_truth,
    name_a='final',
    name_b='weighted',
    tolerance=TOLERANCE,
    filter_kernel_size=0
)

# Is truth better than final?
statistics_paired_bootstrap.compare_predictions(
    validation_truth,
    dataset.pulses_final(data_validation),
    validation_truth,
    name_a='truth',
    name_b='final',
    tolerance=TOLERANCE,
    filter_kernel_size=0
)

# Is the truth better than weighed?
statistics_paired_bootstrap.compare_predictions(
    validation_truth,
    dataset.pulses_weighed(data_validation),
    validation_truth,
    name_a='truth',
    name_b='weighed',
    tolerance=TOLERANCE,
    filter_kernel_size=0
)

print("Baseline (detected vs expert)")
baselines.compare(data_validation, 'detected', 'expert', tolerance=TOLERANCE)

print("Baseline (weighed vs expert)")
baselines.compare(data_validation, 'weighed', 'expert', tolerance=TOLERANCE)

print("Baseline (final vs expert)")
baselines.compare(data_validation, 'final', 'expert', tolerance=TOLERANCE)

print("Peak detection (vs expert)")
peak_detector.cross_validate(data_validation, K=5, tolerance=TOLERANCE)

