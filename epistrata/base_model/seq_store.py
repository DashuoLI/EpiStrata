"""
Reader for the compact personal-sequence files (per donor, uint8 ASCII), written 2026-10-14
(training_data/prepare_long248_data/build_long248.py).

    file            (n_donors, n_regions, 128000) uint8      ASCII codes of the donor's sequence
    file.meta.json  donors, samples (row order of the dataset's other arrays), sample_to_donor

SeqStore(file)[sample_row, region_idx] returns the region's sequence as a str for that SAMPLE, exactly what the old
per-sample '<U128000' arrays returned. Index it only as [row, region].
Never np.load these files directly as sequences: row = donor there.
"""
import json
import os

import numpy as np


class SeqStore:
    def __init__(self, path):
        meta = json.load(open(path + '.meta.json'))
        if meta.get('layout') != 'per_donor_uint8_seq':
            raise ValueError('SEQ_STORE: %s.meta.json is not a per_donor_uint8_seq store' % path)
        self.arr = np.load(path, mmap_mode='r')
        self.sample_to_donor = np.asarray(meta['sample_to_donor'], dtype=np.int64)
        self.samples = meta['samples']
        if self.arr.dtype != np.uint8 or self.arr.ndim != 3 or self.arr.shape[0] != len(meta['donors']):
            raise ValueError('SEQ_STORE: %s has shape %s %s, expected (%d, n_regions, 128000) uint8'
                             % (path, self.arr.shape, self.arr.dtype, len(meta['donors'])))
        if self.sample_to_donor.max() >= self.arr.shape[0]:
            raise ValueError('SEQ_STORE: sample_to_donor points past the last donor row')
        self.shape = (len(self.samples), self.arr.shape[1])

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError('SeqStore is indexed as [sample_row, region_idx]')
        row = int(key[0])
        if not 0 <= row < len(self.sample_to_donor):
            raise IndexError('sample row %d outside 0..%d' % (row, len(self.sample_to_donor) - 1))
        return self.arr[int(self.sample_to_donor[row]), int(key[1])].tobytes().decode('ascii')


def open_seq(default_path, env=os.environ):
    """SEQ_STORE=<compact file> wins; else the per-sample '<U128000' array at default_path."""
    store = env.get('SEQ_STORE', '')
    if store:
        s = SeqStore(store)
        print('SEQ_STORE: sequences from %s  (%d donors -> %d samples, %d regions)'
              % (store, s.arr.shape[0], s.shape[0], s.shape[1]))
        return s
    return np.load(default_path, mmap_mode='r')
