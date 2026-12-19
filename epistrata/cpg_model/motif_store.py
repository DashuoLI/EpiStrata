"""
Reader for the compact motif files (per donor, uint8), written 2026-10-09.

    file            (n_donors, n_bins, 711) uint8        code = round(score / scale), 0 stays 0
    file.meta.json  donors, samples (order of usable_samples_annot.txt), sample_to_donor, scale

MotifStore(file)[sample_row, bin0:bin1] returns float16 scores (code * scale) for that SAMPLE, exactly what the old
per-sample float16 arrays returned up to rounding (<= scale / 2 = 0.0625). Index it only as [row, bins].
Never np.load these files directly as motif scores: row = donor there, and the values are codes.
"""
import json
import os

import numpy as np


class MotifStore:
    def __init__(self, path):
        meta = json.load(open(path + '.meta.json'))
        if meta.get('layout') != 'per_donor_uint8':
            raise ValueError('MOTIF_STORE: %s.meta.json is not a per_donor_uint8 store' % path)
        self.arr = np.load(path, mmap_mode='r')
        self.scale = np.float16(meta['scale'])
        self.sample_to_donor = np.asarray(meta['sample_to_donor'], dtype=np.int64)
        self.samples = meta['samples']
        if self.arr.dtype != np.uint8 or self.arr.ndim != 3 or self.arr.shape[0] != len(meta['donors']):
            raise ValueError('MOTIF_STORE: %s has shape %s %s, expected (%d, n_bins, n_tf) uint8'
                             % (path, self.arr.shape, self.arr.dtype, len(meta['donors'])))
        if self.sample_to_donor.max() >= self.arr.shape[0]:
            raise ValueError('MOTIF_STORE: sample_to_donor points past the last donor row')
        self.shape = (len(self.samples),) + tuple(self.arr.shape[1:])
        self.dtype = np.dtype(np.float16)

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) < 2:
            raise IndexError('MotifStore is indexed as [sample_row, bins]')
        row = int(key[0])
        if not 0 <= row < len(self.sample_to_donor):
            raise IndexError('sample row %d outside 0..%d' % (row, len(self.sample_to_donor) - 1))
        codes = self.arr[(int(self.sample_to_donor[row]),) + tuple(key[1:])]
        return codes.astype(np.float16) * self.scale


def open_motif(default_path, env=os.environ):
    """MOTIF_STORE=<compact file> wins; else the per-sample float16 array at default_path."""
    store = env.get('MOTIF_STORE', '')
    if store:
        m = MotifStore(store)
        print('MOTIF_STORE: motif scores from %s  (%d donors -> %d samples, uint8 x %g)'
              % (store, m.arr.shape[0], m.shape[0], float(m.scale)))
        return m
    return None
