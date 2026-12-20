from operator import truth
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

dir_braid = '/mnt/workspace/braid/workdir/'


def load():
    with open(f'{dir_braid}data/axle_data.json', 'r') as file:
        s = file.read()

    # Parse the top-level list one record at a time to show progress.
    decoder = json.JSONDecoder()
    data = []
    i = s.index('[') + 1
    with tqdm(total=len(s), unit='B', unit_scale=True, desc='Loading dataset') as bar:
        while True:
            while s[i] in ' \t\r\n,':
                i += 1
            if s[i] == ']':
                bar.update(len(s) - bar.n)
                break
            r, j = decoder.raw_decode(s, i)
            r['signal'] = np.array(r['signal'], dtype=np.float32)
            for k in r['axles']:
                r['axles'][k] = np.array(r['axles'][k], dtype=np.float32)
            data.append(r)
            bar.update(j - i)
            i = j

    return data


def filter(data, conditions):
    filtered_data = []
    for record in data:
        keep = True
        for key, value in conditions.items():
            if key not in record or record[key] != value:
                keep = False
                break
        if keep:
            filtered_data.append(record)
    return filtered_data


def ground_truth(data):
    truth = []
    for record in data:
        if 'manual_label' in record and record['manual_label']:
            truth.append(record['axles']['expert'])
        else:
            truth.append(record['axles']['final'])

    return truth


def pulses_detected(data):
    detected = []
    for record in data:
        detected.append(record['axles']['detected'])
    return detected

def pulses_weighed(data):
    weighed = []
    for record in data:
        weighed.append(record['axles']['weighed'])
    return weighed


def pulses_final(data):
    final = []
    for record in data:
        final.append(record['axles']['final'])
    return final


def plot_instance(r):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(r['signal'], color='#2a6fdb', linewidth=1.5, label='signal')
    for i, x in enumerate(np.flatnonzero(r['axles']['weighed'])):
        ax.axvline(x, color='#e8710a', linewidth=2, label='weighed axles' if i == 0 else None)
    for i, x in enumerate(np.flatnonzero(r['axles']['expert'])):
        ax.axvline(x, color='#1a9e5c', linewidth=2, linestyle='--', label='expert axles' if i == 0 else None)
    ax.set_title(f"Vehicle {r['id']} ({r['axle_groups']['weighed']})")
    ax.set_xlabel('sample')
    ax.grid(alpha=0.3)
    ax.legend()
    os.makedirs(f'{dir_braid}plots', exist_ok=True)
    fig.savefig(f"{dir_braid}plots/plot_{r['id']}.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
