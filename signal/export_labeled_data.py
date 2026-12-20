from datetime import datetime
import os
import json
import h5py
from progress.bar import Bar
import numpy as np

dir_braid = '/mnt/workspace/braid/workdir_single2/'
fname_signals = 'nn_normalised_all_signals.hdf5'
fname_pulses = 'nn_normalised_all_pulses.json'
fname_gtruth = 'ground_truth.json'

def load_vehicle_info(dir_braid):
    fpath_info = f'{dir_braid}data/vehicle_info.json'
    fpath_index = f'{dir_braid}data/vehicle_index.json'

    if os.path.exists(fpath_info):
        with open(fpath_info, 'r') as file:
            vehicle_info = json.load(file)
        file.close()
        return vehicle_info
    
    if not os.path.exists(fpath_index):
        return None

    with open(fpath_index, 'r') as file:
        vehicle_index = json.load(file)
    file.close()

    bar = Bar('Generating vehicle info', max=len(vehicle_index))
    vehicle_info = {}
    for vehicle in vehicle_index:
        vehicle_info[str(vehicle['ts_vehicle'])] = {
            'id': vehicle['id'],
            'photo': f'{dir_braid}camera/photos/{vehicle['file']}'
        }

        bar.next()
    bar.finish()

    with open(fpath_info, "w") as file:
        json.dump(vehicle_info, file)
    file.close()

    return vehicle_info


def signal_trim_back(signal, pulses):
    i = pulses[-1]
    
    while i < len(signal) and signal[i] >= 0:
        i += 1
    
    while i < len(signal) and signal[i] < 0:
        i += 1
    
    amount = 0
    while i < len(signal):
        amount += abs(signal[i])
        signal[i] = 0
        i += 1

    return amount


def align_signal(signal):
    signal_len = len(signal)
    offset = int((1280 - signal_len) / 2)
    offset = offset if offset >= 0 else 0

    aligned = np.zeros(1280)

    if signal_len <= 1280:
        aligned[offset:(offset + signal_len)] = np.array(signal)
    else:
        aligned[:] = np.array(signal)[:1280]
    
    return aligned, offset


def positions_to_pulses(positions, offset):
    pulses = np.zeros(1280)
    for position in positions:
        pulses[offset + position] = 1

    return pulses


def main(site):
    vehicle_info = load_vehicle_info(dir_braid)

    with open(f'{dir_braid}data/{fname_pulses}', 'r') as file:
        pulses_file = json.load(file)
        file.close()

    with open(f'{dir_braid}data/{fname_gtruth}', 'r') as file:
        ground_truth = json.load(file)
        file.close()

    data = []

    with h5py.File(f'{dir_braid}data/{fname_signals}', 'r') as signals:
        bar = Bar('Exporting instances', max=len(pulses_file))

        for pulse in pulses_file:
            ts = pulse['ts']
            ts_str = pulse['ts_str']
            ets = str(pulse['ets'])

            if not pulse['photo_match']:
                bar.next()
                continue

            if str(ts) not in vehicle_info:
                bar.next()
                continue

            id = vehicle_info[str(ts)]['id']
            
            date = datetime.fromtimestamp(ts)
            date_json = {
                'year': date.year,
                'month': date.month,
                'day': date.day
            }

            raw_signal = signals[ts_str]['11admp'][:]
            signal_trim_back(raw_signal, pulse['vehicle']['final']['axle_pulses'])

            signal, offset = align_signal(raw_signal)
            pulses_detected = positions_to_pulses(pulse['vehicle']['detected']['axle_pulses'], offset)
            pulses_weighed = positions_to_pulses(pulse['vehicle']['weighed']['axle_pulses'], offset)
            pulses_final = positions_to_pulses(pulse['vehicle']['final']['axle_pulses'], offset)

            fixed = bool(np.any(pulses_weighed != pulses_final))

            if str(id) in ground_truth:
                manual_label = True
                label_group = ground_truth[str(id)]['database']

                # Offset difference: 1300 (old format) - 1280 (new format) = -10
                # Offset -80 is a fixed offset from the web application, where ground truth was recorded.
                # Adjusted pulses are adjusted algorithmically, as proposed by Jan.
                if ground_truth[str(id)]['adjusted']:
                    pulses_expert = positions_to_pulses(ground_truth[str(id)]['adjusted_pulses'], -90)
                else:
                    pulses_expert = positions_to_pulses(ground_truth[str(id)]['expert_pulses'], -90)

            else:
                manual_label = False
                label_group = ''
                pulses_expert = np.array([])

            data.append({
                'id': id,
                'site': site,
                'timestamp': pulse['ts'],
                'date': date_json,
                'manual_label': manual_label,
                'label_group': label_group,
                'fixed': fixed,
                'signal': signal.tolist(),
                'axles': {
                    'detected': pulses_detected.tolist(),
                    'weighed': pulses_weighed.tolist(),
                    'final': pulses_final.tolist(),
                    'expert': pulses_expert.tolist()
                },
                'axle_distances': {
                    'detected': pulse['vehicle']['detected']['axle_distance'],
                    'weighed': pulse['vehicle']['weighed']['axle_distance'],
                    'final': pulse['vehicle']['final']['axle_distance']
                },
                'axle_groups': {
                    'detected': pulse['vehicle']['detected']['axle_groups'],
                    'weighed': pulse['vehicle']['weighed']['axle_groups'],
                    'final': pulse['vehicle']['final']['axle_groups']
                }
            })

            bar.next()
        
        bar.finish()

    print(f'Records: {len(data)}')

    with open('axle_data.json', 'w') as file:
        json.dump(data, file, indent=4)   


if __name__ == "__main__":
    main(site='Šentvid')