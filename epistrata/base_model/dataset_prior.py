"""
GenomicData + the context-independent methylation prior mu(bin).

Copy of model_hg38/dataset.py. The ONLY behavioural change is a 5th returned tensor,
`prior` [n_bins, 2] = (mu, ok):

    mu  -- mean beta at that bin over an EXTERNAL reference panel. EpiStrata uses the Roadmap
           WGBS prior, averaged within tissue then across the 17 tissues, built by
           1_data_preparation/08_roadmap_prior/build_roadmap_prior.py. The reader below also
           accepts a prior built over the TRAINING CELLS, which is what the leave-one-out
           path exists for; EpiStrata does not use one (see LEAVE-ONE-OUT)
    ok  -- 1.0 where mu is defined, else 0.0 (the model masks these bins out of the loss)

NO LEAVE-ONE-OUT. An earlier form of this reader supported a prior built FROM the training
cells, where sample i's own beta had to be subtracted from mu before it could be used as
sample i's input:

    mu_loo(i, b) = (sum(b) - beta_i(b)) / (cnt(b) - 1)

EpiStrata does not use such a prior, so that path is gone (2026-12-18). The Roadmap panel is
external -- its donors are unrelated to our samples -- so no sample's beta was ever in mu and
there is nothing to leave out. `prior_loo=True` is now refused in the constructor rather than
silently honoured, and a prior whose metadata lists any of this split's cells is refused too.

With prior_path=None this class is byte-for-byte equivalent to the original GenomicData
except that it returns a zero `prior` tensor with ok=0.
"""

import json
import numpy as np
import torch
torch.set_default_tensor_type(torch.FloatTensor)
from torch.utils.data import Dataset
from epistrata.base_model.config import *
import random
import pandas as pd
import sys
import os

acgt2num = {'A': 0,
            'C': 1,
            'G': 2,
            'T': 3}

METH_CHANNEL = 8      # targets = [8 epi marks, methylation]


class GenomicData(Dataset):
    def __init__(self,train_idx,path = 'EpiGePT',quantile_norm=False,isTrain = True, disable_random = False,
                 prior_path=None, prior_loo=False, meth_channel=METH_CHANNEL):
        # The released base model (RM6sub24) uses the defaults for isTrain / disable_random and
        # prior_loo=False. The other values selected code paths that are no longer in this file,
        # so refuse them rather than ignore them.
        if not isTrain or disable_random:
            raise ValueError('isTrain=False / disable_random=True selected the held-out-region split '
                             'that this reader no longer implements (the model makes the split in '
                             'setup()); use the working-tree dataset for them')
        if prior_loo:
            raise ValueError('prior_loo=True is not supported: EpiStrata uses an EXTERNAL prior with '
                             'no sample to leave out (see the module docstring)')
        print('loading genome data...')
        self.geno_path = path
        # SEQ_STORE=<compact per-donor uint8 sequence file> (model_hg38/seq_store.py, 2026-10-14) takes precedence over
        # data/encode/seq_v1.npy; indexed the same way, [sample_row, region_idx] -> str.
        from epistrata.base_model.seq_store import open_seq as _open_seq
        self.seq = _open_seq('%s/data/encode/seq_v1.npy' % path)

        print('loading encode data...')
        self.train_idx = train_idx

        print('loading motifscore...')
        # MOTIF_FILE=<file.npy>: read the motif scores from this file instead of data/encode/motifscore_v1.npy (same
        # shape and bin order). Added 2026-10-09: the original long-set file has ~31% of rows from a wrong genomic
        # location; the rebuilt one is training_data/prepare_long_data/motifscore_128k_128b_hg19__long__fixed2026_10.npy
        import os as _os
        _motif_file = _os.environ.get('MOTIF_FILE', '') or '%s/data/encode/motifscore_v1.npy' % path
        # MOTIF_STORE=<compact per-donor uint8 file> (model_hg38/motif_store.py, 2026-10-09) takes precedence.
        from epistrata.base_model.motif_store import open_motif as _open_motif
        self.np_tf_bs = _open_motif(_motif_file)
        if self.np_tf_bs is None:
            # MOTIF_STORE is required: the per-donor store is the only motif input the released model
            # was trained on, and a per-sample .npy read in its place would be silently wrong
            # (env_long248x.sh keeps motifscore_v1.npy out of data/encode for exactly this reason).
            raise ValueError('MOTIF_STORE is not set: the per-donor motif store is required. '
                             'Set it as 2_training/base_model_RM6sub24/env_long248x.sh does.')

        pd_tf_gexp = pd.read_csv('%s/data/encode/aggregated_tf_expr.csv'%path,header=0,sep='\t',index_col=[0])
        pd_tf_gexp = pd_tf_gexp.T
        if quantile_norm:
            pd_tf_gexp = pd.DataFrame.transpose(self.quantile_norm_trans(pd.DataFrame.transpose(pd_tf_gexp)))
        self.pd_tf_gexp = np.log(pd_tf_gexp+1)
        
        print('loading targets...')
        self.signals = np.load(f'{path}/data/encode/targets_data_v1.npy', mmap_mode='r+')

        print('loading mask...')
        self.mask_mat = np.load(f'{path}/data/encode/targets_mask_v1.npy', mmap_mode='r+')

        self.regions = []
        print('loading bin data...')
        with open("%s/data/encode/overlap_count_gt50.128k.bin"%path, "rb") as file:
            lines = file.readlines()
        for line in lines:
            self.regions.append(line.decode('utf-8').split('\t')[:3])
            
        np.random.seed(1234)

        # Two draws, in this order, under seed 1234: both are full permutations (size == len(regions),
        # replace=False), so together they only SHUFFLE the regions -- no region is held out here. The
        # train/validation split is made by the model's setup() (VAL_REGION_FILE / the seeded region
        # draw). Keep both calls, and their order: they fix the region order a retrained model sees.
        region_idx_subset = np.random.choice(np.arange(len(self.regions)),size=len(self.regions),replace=False)
        train_region_idx = np.random.choice(np.arange(len(region_idx_subset)),size=len(self.regions),replace=False)
        self.region_idx_subset = region_idx_subset[train_region_idx]
        self.celllines = self.pd_tf_gexp.index.values[train_idx]
        self.train_idx = train_idx

        # ------------------------------------------------ context-independent meth prior
        self.meth_channel = int(meth_channel)
        self.prior_loo = bool(prior_loo)
        self.prior_sum = None
        self.prior_cnt = None
        self.prior_meta = None
        if prior_path:
            self.prior_sum = np.load(os.path.join(prior_path, 'sum.npy'), mmap_mode='r')
            self.prior_cnt = np.load(os.path.join(prior_path, 'cnt.npy'), mmap_mode='r')
            with open(os.path.join(prior_path, 'meta.json')) as fh:
                self.prior_meta = json.load(fh)
            if self.prior_sum.shape[0] != self.signals.shape[1]:
                raise ValueError(
                    "prior has %d bins but targets have %d -- the prior was built against a "
                    "different targets array. Re-build it with "
                    "1_data_preparation/08_roadmap_prior/build_roadmap_prior.py."
                    % (self.prior_sum.shape[0], self.signals.shape[1]))
            # The prior must be EXTERNAL. If any of this split's cells contributed to it, every
            # sample would see a 1/n_cells shadow of its own label in its own input, and the only
            # cure -- leave-one-out -- is not implemented here. Verify, do not trust the caller.
            pc = set(self.prior_meta.get('train_cells', []))
            mine = set(int(i) for i in np.asarray(train_idx).ravel().tolist())
            inter = mine & pc
            if inter:
                raise ValueError(
                    "%d of this dataset's cells contributed to the prior -- that leaks each "
                    "sample's own label into its own input. EpiStrata requires an external prior "
                    "(Roadmap); leave-one-out is not implemented." % len(inter))
            print('[prior] loaded %s (external, %d reference samples over %d tissues)'
                  % (prior_path, self.prior_meta.get('n_wgbs_samples', -1),
                     self.prior_meta.get('n_tissues', -1)))

    def get_prior(self, region_idx, cellline_idx, n_bins=1000):
        """Return (mu, ok) float32 [n_bins, 1] each. mu = mean beta at this bin over the EXTERNAL
        reference panel (Roadmap: mean within tissue, then across tissues), so it is the same for
        every sample; ok = 0 where no reference sample covered the bin."""
        if self.prior_sum is None:
            z = np.zeros((n_bins, 1), dtype='float32')
            return z, z.copy()

        lo = region_idx * n_bins
        hi = lo + n_bins
        s = np.asarray(self.prior_sum[lo:hi], dtype='float64')
        c = np.asarray(self.prior_cnt[lo:hi], dtype='float64')

        ok = (c >= 1.0)
        mu = np.where(ok, s / np.maximum(c, 1.0), 0.0)
        mu = np.clip(mu, 0.0, 1.0)
        return (mu.astype('float32').reshape(n_bins, 1),
                ok.astype('float32').reshape(n_bins, 1))

    def quantile_norm_trans(self, matrix):
        rank_mean = matrix.stack().groupby(matrix.rank(method='first').stack().astype(int)).mean()
        return matrix.rank(method='min').stack().astype(int).map(rank_mean).unstack()

    def get_seq(self,region_idx, cellline_idx):
        seq = self.seq[self.train_idx[cellline_idx], region_idx]
        return seq

    def seq2mat(self,seq):
        seq = seq.upper()
        h = 4
        w = len(seq)
        mat = np.zeros((h, w), dtype=bool)  # True or false in mat
        for i in range(w):
            if seq[i] != 'N':
                mat[acgt2num[seq[i]], i] = 1.
        return mat

    def get_signals(self,region_idx,cellline_idx):
        signals = self.signals[self.train_idx[cellline_idx],region_idx * 1000 : (region_idx + 1)*1000 ,:]
        signals = np.nan_to_num(signals, nan=0.0)
        mask = self.mask_mat[self.train_idx[cellline_idx],region_idx * 1000 : (region_idx + 1)*1000 ,:]
        return signals,mask
    
    def get_tf_state(self,region_idx,cellline_idx):
        tf_gexp_vec = self.pd_tf_gexp.loc[str(self.celllines[cellline_idx])].values 
        tf_gexp_feat = np.tile(tf_gexp_vec,(1000,1))
        tf_gexp_feat = np.nan_to_num(tf_gexp_feat, nan=0.0)

        tf_bs_feat = self.np_tf_bs[self.train_idx[cellline_idx], region_idx*1000:(region_idx+1)*1000]  
        tf_bs_feat = np.nan_to_num(tf_bs_feat, nan=0.0)
        return tf_bs_feat*tf_gexp_feat
    
        
    def __getitem__(self, index):
        region_idx = self.region_idx_subset[int(index // len(self.celllines))]
        cellline_idx = index % len(self.celllines) 
        seq = self.get_seq(region_idx, cellline_idx)   # per donor; the hg38 Fasta path is gone
        seq_embeds = self.seq2mat(seq)
        tf_feats = self.get_tf_state(region_idx,cellline_idx)
    

        targets_label,targets_mask = self.get_signals(region_idx,cellline_idx)
        prior_mu, prior_ok = self.get_prior(region_idx, cellline_idx, targets_label.shape[0])

        tf_feats = np.pad(tf_feats,((0, 0), (0, 1)),'constant',constant_values = (0,0))
        tf_feats = np.array(tf_feats,dtype='float16')
        
        seq_embeds = np.array(seq_embeds,dtype='float16')
        seq_embeds = torch.from_numpy(seq_embeds)
        tf_feats = torch.from_numpy(tf_feats)
        targets_label = torch.from_numpy(targets_label)
        targets_mask = torch.from_numpy(targets_mask)
        prior = np.concatenate([prior_mu, prior_ok], axis=-1)      # [n_bins, 2]; the model reads both
        prior = torch.from_numpy(prior)

        seq_embeds = seq_embeds.type(torch.FloatTensor)
        tf_feats = tf_feats.type(torch.FloatTensor)
        targets_label = targets_label.type(torch.FloatTensor)
        targets_mask = targets_mask.type(torch.FloatTensor)
        prior = prior.type(torch.FloatTensor)
        return (seq_embeds, tf_feats,targets_label,targets_mask,prior)

    def __len__(self):
        return len(self.celllines)*len(self.region_idx_subset)
