import os
import numpy as np
import torch
torch.set_default_tensor_type(torch.FloatTensor)
from torch.utils.data import Dataset,Sampler
from collections import defaultdict
from pyfasta import Fasta
from epistrata.cpg_model.config import *
import random
import pandas as pd
import sys
from tqdm import tqdm
import os

acgt2num = {'A': 0,
            'C': 1,
            'G': 2,
            'T': 3}



class _SharedMotif:
    """One motif table shared by all samples: [sample, bins] reads [0, bins] of a (1, n_bins, n_tf) array."""

    def __init__(self, arr):
        if arr.ndim != 3 or arr.shape[0] != 1:
            raise ValueError('CPG4_MOTIF_SHARED: shape %s, expected (1, n_bins, n_tf)' % (arr.shape,))
        self.arr = arr
        self.shape = tuple(arr.shape)                 # first axis is 1: every sample index reads row 0
        self.dtype = arr.dtype

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        return self.arr[(0,) + tuple(key[1:])]


class GenomicData(Dataset):
    """
    CpG-indexed genomic dataset.

    Each training instance corresponds to:
        (region_idx, cpg_pos, cellline_idx) -> CpG methylation
    """

    def __init__(
        self,
        train_idx,
        path='EpiGePT',
        local_window=256,
        quantile_norm=False,
        drop_nan=True,
	disable_random = False
    ):
        print('Loading genomic data...')
        self.geno_path = path
        self.local_window = local_window
        self.half_window = local_window // 2

        # -----------------------------
        # Region-level data (UNCHANGED)
        # -----------------------------
        # SEQ_STORE=<compact per-donor uint8 file> (model_hg38/seq_store.py, 2026-10-19, from the eval repo): used for
        # long248x. Unset = the per-sample seq_v1.npy as before.
        from epistrata.cpg_model.seq_store import open_seq as _open_seq
        self.seq = _open_seq(f'{path}/data/encode/seq_v1.npy')

        print('loading motifscore...')
        # CPG4_MOTIF_FILE=<file.npy>: read the motif scores from this file instead of data/encode/motifscore_v1.npy
        # (same shape and bin order). Added 2026-10-09 for the rebuilt long-set file (status note 10.9).
        _motif_file = os.environ.get('CPG4_MOTIF_FILE', '') or f'{path}/data/encode/motifscore_v1.npy'
        _shared = os.environ.get('CPG4_MOTIF_SHARED', '')
        if not _shared and not os.environ.get('MOTIF_STORE', ''):   # the per-sample file is not opened in shared / store mode
            self.np_tf_bs = np.load(_motif_file, mmap_mode='r')
            if os.environ.get('CPG4_MOTIF_FILE', ''):
                print('CPG4_MOTIF_FILE: motif scores from %s %s' % (_motif_file, self.np_tf_bs.shape))
        # CPG4_MOTIF_SHARED=<file.npy of shape (1, n_bins, n_tf)>: every sample reads this ONE motif table (e.g. the
        # reference genome's) instead of its own row of motifscore_v1.npy. Added 2026-10-08: a third of the personal
        # motif rows hold the scores of a wrong genomic location (status note 10.4-10.8).
        if _shared:
            self.np_tf_bs = _SharedMotif(np.load(_shared, mmap_mode='r'))
            print('CPG4_MOTIF_SHARED: all samples read the motif scores of %s %s' % (_shared, self.np_tf_bs.shape))
        # MOTIF_STORE=<compact per-donor uint8 file> (model_hg38/motif_store.py, 2026-10-09): used for the rebuilt large /
        # sparse / small sets. Takes precedence over the two settings above.
        from epistrata.cpg_model.motif_store import open_motif as _open_motif
        _store = _open_motif(_motif_file)
        if _store is not None:
            self.np_tf_bs = _store
        # CPG_TF_EXPR_FILE (2026-12-06, default off): another TF-expression table with the SAME sample columns in the
        # same order (e.g. each sample's column replaced by its tissue's average); the default file is unchanged.
        _tf_file = os.environ.get('CPG_TF_EXPR_FILE', '') or f'{path}/data/encode/aggregated_tf_expr.csv'
        if os.environ.get('CPG_TF_EXPR_FILE', ''):
            _ref_cols = pd.read_csv(f'{path}/data/encode/aggregated_tf_expr.csv', header=0, sep='\t', index_col=[0], nrows=1).columns
            _new_cols = pd.read_csv(_tf_file, header=0, sep='\t', index_col=[0], nrows=1).columns
            if list(_ref_cols) != list(_new_cols):
                raise ValueError('CPG_TF_EXPR_FILE %s: sample columns differ from %s/data/encode/aggregated_tf_expr.csv' % (_tf_file, path))
            print('CPG_TF_EXPR_FILE: TF expression from %s' % _tf_file, flush=True)
        pd_tf_gexp = pd.read_csv(
            _tf_file,
            header=0, sep='\t', index_col=[0]
        ).T

        if quantile_norm:
            pd_tf_gexp = pd.DataFrame.transpose(
                self.quantile_norm_trans(pd.DataFrame.transpose(pd_tf_gexp))
            )

        self.pd_tf_gexp = np.log(pd_tf_gexp + 1)

        # The per-donor stores index rows by SAMPLE through their meta.json: that list must be the TF table's order.
        for _name, _st in (('SEQ_STORE', self.seq), ('MOTIF_STORE', getattr(self, 'np_tf_bs', None))):
            _ss = getattr(_st, 'samples', None)
            if _ss is not None and list(_ss) != [str(x) for x in self.pd_tf_gexp.index]:
                _bad = next((i for i, (u, v) in enumerate(zip(_ss, self.pd_tf_gexp.index)) if u != str(v)), None)
                raise ValueError('%s: sample rows differ from aggregated_tf_expr.csv (%d vs %d samples, first '
                                 'difference at row %s)' % (_name, len(_ss), len(self.pd_tf_gexp.index), _bad))

        print('loading targets...')
        self.signals = np.load(
            f'{path}/data/encode/targets_data_v1.npy',
            mmap_mode='r'
        )

        print('loading mask...')
        self.mask_mat = np.load(
            f'{path}/data/encode/targets_mask_v1.npy',
            mmap_mode='r'
        )

        # -----------------------------
        # Region metadata
        # -----------------------------
        print('loading bin data...')
        self.regions = []
        with open(f"{path}/data/encode/overlap_count_gt50.128k.bin", "rb") as f:
            for line in f:
                self.regions.append(line.decode('utf-8').split('\t')[:3])

        # -----------------------------
        # Celllines
        # -----------------------------
        print('loading encode data...')
        self.train_idx = np.array(train_idx)
        self.celllines = self.pd_tf_gexp.index.values[self.train_idx]
        self.n_celllines = len(self.celllines)

        # -----------------------------
        # CpG-level data (NEW)
        # -----------------------------
        print('loading cpg data...')
        self.cpg_table = pd.read_csv(f'{path}/data/encode/cpg_table.txt', sep="\t")
        methylation_matrix = np.load(f'{path}/data/encode/methylation_matrix.npy')
        if isinstance(methylation_matrix, torch.Tensor):
            self.meth = methylation_matrix.cpu().numpy()
        else:
            self.meth = methylation_matrix

        self.n_cpg = len(self.cpg_table)

        print("building CpG region/bin index...")

        self.cpg_region = self.cpg_table["region_idx"].astype(int).values
        self.cpg_pos = self.cpg_table["cpg_pos"].astype(int).values
        self.cpg_bin = (self.cpg_pos // 128).astype(int)



    # --------------------------------------------------
    # Utilities
    # --------------------------------------------------

    def quantile_norm_trans(self, matrix):
        rank_mean = matrix.stack().groupby(
            matrix.rank(method='first').stack().astype(int)
        ).mean()
        return matrix.rank(method='min').stack().astype(int).map(rank_mean).unstack()

    def seq2mat(self, seq):
        seq = seq.upper()
        mat = np.zeros((4, len(seq)), dtype=np.float32)
        for i, base in enumerate(seq):
            if base != 'N':
                mat[acgt2num[base], i] = 1.0
        return mat

    # --------------------------------------------------
    # Feature accessors (mostly unchanged)
    # --------------------------------------------------

    def get_tf_state(self, region_idx, cellline_idx):
        tf_gexp_vec = self.pd_tf_gexp.loc[str(self.celllines[cellline_idx])].values
        tf_gexp_feat = np.tile(tf_gexp_vec, (1000, 1))

        tf_bs_feat = self.np_tf_bs[
            self.train_idx[cellline_idx],
            region_idx * 1000:(region_idx + 1) * 1000
        ]

        tf_feats = tf_bs_feat * tf_gexp_feat
        return np.nan_to_num(tf_feats, nan=0.0).astype(np.float32)

    def get_signals(self, region_idx, cellline_idx):
        start = region_idx * 1000
        end = (region_idx + 1) * 1000

        signals = self.signals[self.train_idx[cellline_idx], start:end, :]
        mask = self.mask_mat[self.train_idx[cellline_idx], start:end, :]

        return (
            np.nan_to_num(signals, nan=0.0).astype(np.float32),
            mask.astype(np.float32)
        )

    # --------------------------------------------------
    # PyTorch Dataset API (CHANGED)
    # --------------------------------------------------

    def __len__(self):
        return self.n_cpg * self.n_celllines

    def __getitem__(self, idx):
        #cpg_id, cellline_idx = self.index_map[idx]
        cellline_idx = idx // self.n_cpg
        cpg_id = idx % self.n_cpg

        row = self.cpg_table.iloc[cpg_id]
        region_idx = int(row.region_idx)
        cpg_pos = int(row.cpg_pos)

        # ---- Target ----
        cpg_meth = self.meth[self.train_idx[cellline_idx], cpg_id]
        cpg_meth = torch.tensor(cpg_meth, dtype=torch.float32)

        # ---- Region-level inputs ----
        seq = self.seq[self.train_idx[cellline_idx], region_idx]
        region_seq_embeds = torch.from_numpy(self.seq2mat(seq)).float()
        tf_feats = self.get_tf_state(region_idx,cellline_idx)
        tf_feats = np.pad(tf_feats,((0, 0), (0, 1)),'constant',constant_values = (0,0))
        tf_feats = torch.from_numpy(np.array(tf_feats,dtype='float16')).float()

        epi_feats, epi_mask = self.get_signals(region_idx, cellline_idx)
        epi_feats = torch.from_numpy(epi_feats).float()
        epi_mask = torch.from_numpy(epi_mask).float()

        # ---- Local CpG sequence ----
        seq_len = region_seq_embeds.shape[1]
        start = max(0, cpg_pos - self.half_window)
        end = min(seq_len, cpg_pos + self.half_window)

        local_seq_embeds = region_seq_embeds[:, start:end]

        # ---- CpG bin index ----
        cpg_bin = torch.tensor(cpg_pos // 128, dtype=torch.long)

#        return {
#            "region_seq": region_seq,   # EpiGePT
#            "tf_feats": tf_feats,       # EpiGePT
#            "epi_feats": epi_feats,     # optional EpiGePT
#            "epi_mask": epi_mask,
#
#            "local_seq": local_seq,     # local encoder
#            "cpg_bin": cpg_bin,         # bin alignment
#            "y": y,                     # CpG methylation
#
#            # metadata (optional)
#            "region_idx": region_idx,
#            "cellline_idx": cellline_idx,
#            "cpg_pos": cpg_pos
#        }
        return (region_seq_embeds, tf_feats, epi_feats, epi_mask, local_seq_embeds, cpg_bin, cpg_meth)



class CpGBlockSampler(Sampler):
    """
    CpG-aware block sampler with optional neighbor bins.
    Supports full GenomicData or torch.utils.data.Subset.

    Yields batches of CpG indices (local to dataset passed to DataLoader).
    """

    def __init__(
        self,
        dataset,
        neighbor_bins=2,
        max_cpgs_per_batch=256,
        shuffle=True
    ):
        self.neighbor_bins = neighbor_bins
        self.max_cpgs = max_cpgs_per_batch
        self.shuffle = shuffle

        # --------------------------------
        # Handle Subset transparently
        # --------------------------------
        if isinstance(dataset, torch.utils.data.Subset):
            self.subset = dataset
            self.dataset = dataset.dataset      # GenomicData
            # Map local_idx (0..len(subset)-1) -> global_idx
            self.local_to_global = {
                i: g for i, g in enumerate(dataset.indices)
            }
        else:
            self.subset = None
            self.dataset = dataset
            self.local_to_global = None

        self.n_cpg = self.dataset.n_cpg
        self.n_celllines = self.dataset.n_celllines

        # --------------------------------
        # Build (cellline, region, bin) → subset-local indices
        # --------------------------------
        self.index = defaultdict(list)

        if self.subset:
            # Only include CpGs in subset
            for local_idx, global_idx in self.local_to_global.items():
                cellline_idx = global_idx // self.n_cpg
                cpg_id = global_idx % self.n_cpg
                region = self.dataset.cpg_region[cpg_id]
                bin_idx = self.dataset.cpg_bin[cpg_id]
                self.index[(cellline_idx, region, bin_idx)].append(local_idx)
        else:
            for cellline_idx in range(self.n_celllines):
                base = cellline_idx * self.n_cpg
                for cpg_id in range(self.n_cpg):
                    region = self.dataset.cpg_region[cpg_id]
                    bin_idx = self.dataset.cpg_bin[cpg_id]
                    global_idx = base + cpg_id
                    self.index[(cellline_idx, region, bin_idx)].append(global_idx)

        self.keys = list(self.index.keys())

    def __iter__(self):
        keys = self.keys.copy()
        if self.shuffle:
            random.shuffle(keys)

        for (cellline, region, center_bin) in keys:
            batch = []

            # Collect neighbor bins
            for b in range(center_bin - self.neighbor_bins,
                           center_bin + self.neighbor_bins + 1):
                batch.extend(
                    self.index.get((cellline, region, b), [])
                )

            if len(batch) == 0:
                continue

            # Limit batch size
            if len(batch) > self.max_cpgs:
                batch = random.sample(batch, self.max_cpgs)

            yield batch

    def __len__(self):
        return len(self.keys)




