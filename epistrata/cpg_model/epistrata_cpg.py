"""
EpiStrata CpG model: methylation at a single CpG, from personal sequence, on top of the frozen
bin-level base model.

Flattened on 2026-12-18 from the five-class chain

    ExtendedEpiGePT(pl.LightningModule)   ..._cpg_loadOld_frozen.py      frozen base + CpG head
      -> ..._crossregion.py               held-out-chromosome split
      -> ..._crossregion_fast.py          one base forward per batch
      -> ..._crossregion_v3.py            wide branch + low-methylation aux (both OFF)
      -> ..._crossregion_v4.py            the SeqTower

in which each level overrode a few methods of the one below, selected by ~130 CPG4_* environment
switches. Only the configuration that trained the RELEASED checkpoint is kept:

    checkpoints_2026-10-06_stage2_c21L248x_noLocal_priorDev_none_s2only_gnnobincpgattnL_diag_20261023_134555/
    fa_classifier_2026-10-23_step=120000.ckpt

i.e. launch10.sh arm `c21L248x_noLocal_priorDev_none_s2only` + option `gnnobincpgattnL`, over the
defaults in stage1_arms/prB60k.env and the data paths in stage1_arms/l248x_cpg.env.

THE MODEL
    pred = sigmoid( delta_head( SeqTower(segment, FiLM[base bins]) + CpGAttention )  +  logit(mu) )

  base        frozen RM6sub24 (CPG4_BASE_CKPT): convmodule -> 12-layer encoder -> fc1 -> seq_embed,
              and fc_epigenetic -> the nine predicted marks per 128 bp bin. No gradient enters it.
  SeqTower    raw one-hot of SEG_BINS x 128 bp cut from the base's own region_seq:
              stem k15 -> ResBlocks at 1 bp -> /4 -> /4 -> /8 -> 128 bp bottleneck, aligned with
              the base's bins -> FiLM per bin from [seq_embed_b, epi_b, in-region flag]
              (zero-initialised = identity at the start) -> dilated ResBlocks (1,2,4,8,16,
              ~+-4.4 kb) -> upsample with skips back to 1 bp -> read out at cpg_pos + (-1,0,1)
              -> Linear -> z_v4
  CpGAttention  THE ARM'S ONE CHANGE (CPG4_CPG_ATTN=1). Each read-out CpG attends to the decoder's
              base-pair features at every OTHER CG of the segment within +-1 kb. CG positions come
              from the input sequence itself (C at i, G at i+1), so train and validation see the
              same keys and NO MEASURED METHYLATION ENTERS. Learned per-head bias on signed log2
              distance, a learned null key, output through a ZERO-initialised projection.
  delta_head  MLP over z_v4 ALONE (CPG4_HEAD_BIN=off). The base's bin features reach the model only
              through the tower's bottleneck FiLM, not a second time through the head.
  prior       sigmoid(... + g * logit(mu) + h * [mu missing]), g FIXED at 1 (CPG4_PRIOR_FIXED), so
              the model predicts the DEVIATION from the per-CpG Roadmap prior. Same construction as
              the base model's Roadmap offset.

TRAINING
  * 4 samples at one key in ONE graph (CPG4_TRAIN_CELLS_PER_KEY=4), so the across-sample term is
    differentiable inside the batch. Costs 4 base forwards per step: the personal genome differs
    per sample, so they cannot be shared, and accumulation is not an alternative.
  * loss = per-cell MSE over every CpG in the batch (sampler's + dense extras)
           + 1.0 * pairwise-difference loss on tissue-variable CpGs (CPG4_PAIRDIFF_*)
  * DEV_INIT zeroes delta_head's last layer after construction, so step 0 predicts the prior alone.
  * chr8 + chr18 held out; validation on the 24 long-set samples.

KEPT BUT NOT USED BY forward()
These four are built by the chain unconditionally, so they are IN the released checkpoint and
load_state_dict(strict=True) needs them. They are dead weight at inference and are kept only so the
released checkpoint loads:
    local_encoder   LocalCpGEncoderV3, the +-49 bp path the tower replaced   (CPG4_RESIDUAL=0)
    fc_cpg_meth     the v3 local head, LayerNorm(264) -> Linear(264, 1) -> Sigmoid
    ln_v4_region    LayerNorm(21 * 128), ln_v4_epi LayerNorm(21 * 8)         (CPG4_HEAD_BIN=off)
    fc_bin_meth     the base's frozen methylation head; never evaluated (its output never reaches
                    the loss, and only pred_bin_epi is needed, for z_epi)

DROPPED, each with the released setting that pins it
    TF path, all of it       CPG4_TF_ATTN / TF_ATTN_LOCAL / FILM_TF / TFDIFF unset, TF_LOCAL=0
                             (TFCrossAttention, the tf_* branches, the opt1/opt2/opt5 arms). TF
                             reaches the CpG model only through the frozen base.
    local/residual path      CPG4_RESIDUAL=0 -- the head reads the tower alone (the module stays,
                             see above, but logit_old is never computed)
    the v3 wide branch       CPG3_WIDE=0 (WideContext); the aux objective CPG3_AUX=0
    bin features in the head CPG4_HEAD_BIN=off
    mean / track / mix heads CPG4_MEAN_HEAD=0, TRACK_HEAD=0, MIX_HEAD=0, FACTORIZE=0
    spread + r_between terms CPG4_SD_WEIGHT=0, RBETWEEN_WEIGHT=0
    resampling, CpG dropping CPG4_RESAMPLE=off, DROP_FRAC=0
    the bp-local tower       CPG4_TOWER_ARCH=unet (BpLocalTower)
    tower warm start         CPG4_TOWER_INIT="" (load_tower_weights); concat5_tile_from, which the
                             entry point calls only when INIT != NONE, and this arm is INIT=NONE
    the wide tap             CPG4_TAP=0
    local FiLM               CPG4_LOCAL_FILM=0
    GroupNorm alternatives   CPG4_TOWER_NORM=gn (ChannelLayerNorm, TOWER_LEVEL)
    base unfreezing          CPG4_UNFREEZE_LAYERS=0, UNFREEZE_CONV=0, FC1_TRAINABLE=0, TF_ONLY=0
    stratified validation    CPG4_VAL_STRATIFY=0
    tissue mixing / LTO      CPG_TISSUE_MIX=0, CPG_TRAIN_CELLS_EXCLUDE unset (the 2026-12 arms)
    the inherited forward()  L1's 4-argument forward ran the LOCAL path; on this model it would
                             silently return a prediction with no tower and no prior. It now raises.

Everything above the frozen base is new work; the base is EpiGePT (Zeng lab) -- cite it alongside
this repository.
"""

import hashlib
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from epistrata.cpg_model.config import *                                    # noqa: F401,F403
from epistrata.cpg_model.config_crossregion import (VAL_SPLIT_MODE, VAL_CHROMS, VAL_REGION_FRAC, VAL_SEED,
                                           VAL_CELL_SUBSAMPLE, VAL_MAX_BATCHES, INREGION_VAL_FRAC)
from epistrata.cpg_model.dataset_cpg import (BINS_PER_REGION, BIN_BP, GenomicData, FastGenomicData,
                                     FastGenomicDataV4, CrossRegionCpGBlockSampler,
                                     identity_collate, cross_region_split, holdout_fraction,
                                     valid_target_mask, acgt2num)

import pytorch_lightning as pl

# One-hot row indices for C and G, used to find CG dinucleotides in a segment (the CpG attention's
# keys and the _cg_count metric). acgt2num is defined in dataset.py, NOT in config.py -- assuming
# the `from config import *` above supplied it is what broke job 5606903.
_C = acgt2num['C']
_G = acgt2num['G']

# --------------------------------------------------------------------------- released constants
# Every value below is the one the released checkpoint was ACTUALLY trained with, read from the
# run's own log -- not from a launcher default, which only says what a switch falls back to:
#
#   EpiGePT_appendlayer_personaldata_cpg_Resplit/logs/v4_interactive/
#   2026-10-06_stage2_c21L248x_noLocal_priorDev_none_s2only_gnnobincpgattnL.diag.20261023_134555.log
#
# Its header dumps every CPG3_*/CPG4_*/CPG_* the run resolved, and the model then prints the
# geometry it built. Two values in an earlier draft of this file were wrong because they were taken
# from a launcher default instead: CPG3_VAL_MAX_BATCHES (4800, not uncapped) and CPG3_LOWDENS_MAX_CG
# (20, not 10). Check that log, not a loop__*.sh, before changing anything here.
#
# A switch absent from the log's dump was unset and took its module default; the two that matter are
# TF_EXPR_IN_PAD = FILM_TF or TF_ATTN or TF_ATTN_LOCAL = False (so no TF rides in region_tf's padding
# column) and CPG4_MSE_MASKED_ONLY = 0.
#
# Paths stay configurable (further down) because they are machine-specific; the architecture does
# not, because changing it makes the released checkpoint unloadable.
#
# Also fixed by the run, and asserted nowhere in this file because the trainer owns them:
# precision 16 (AMP, min loss scale 1.0), gradient clipping off, 120,001 steps, validation every
# 10,000, checkpoint every 10,000, CPG4_LR_SCHED=const (so configure_optimizers returns a bare
# optimiser and no scheduler is saved).

# tower geometry
SEG_BINS = 72                       # CPG4_SEG_BINS      72 x 128 bp = 9.2 kb segment
CHANNELS = (128, 128, 192, 256)     # CPG4_CHANNELS
STRIDES = (4, 4, 8)                 # 1 bp -> 4 -> 16 -> 128 bp, the base's bin size
ENC_BLOCKS = 2                      # CPG4_ENC_BLOCKS
DEC_BLOCKS = 1                      # CPG4_DEC_BLOCKS
BOTTLENECK_DILATIONS = (1, 2, 4, 8, 16)   # CPG4_BOTTLENECK_DILATIONS, ~+-4.4 kb
FILM = True                         # CPG4_FILM          conditioning on the base's bins
SKIP_FINE = True                    # CPG4_SKIP_FINE     1 bp / 4 bp skip connections
READOUT_OFFSETS = (-1, 0, 1)        # CPG4_READOUT_OFFSETS; cpg_pos is the C, cpg_pos + 1 the G
Z_DIM = 128                         # CPG4_Z_DIM
TOWER_NORM = 'gn'                   # CPG4_TOWER_NORM    GroupNorm(1, ch) -- the "gn" of the arm name

# the CpG-to-CpG attention, this arm's one change
CPG_ATTN = True                     # CPG4_CPG_ATTN=1
CPG_ATTN_RADIUS = 1000              # CPG4_CPG_ATTN_RADIUS
CPG_ATTN_HEADS = 4                  # CPG4_CPG_ATTN_HEADS
CPG_ATTN_DIM = 16                   # CPG4_CPG_ATTN_DIM  per head

# head
HEAD_BIN = 'off'                    # CPG4_HEAD_BIN=off  the head reads z_v4 alone
CONCAT5 = True                      # CPG4_CONCAT5=1
CONCAT_N = 10                       # CPG4_CONCAT_N=10   2N+1 = 21 bins pooled into z_region/z_epi
DELTA_HIDDEN = 128                  # CPG4_DELTA_HIDDEN
Z_LN = False                        # CPG4_Z_LN=0        ln_v4 is Identity: the readout's scale is learned
RESIDUAL = False                    # CPG4_RESIDUAL=0    standalone tower, no local path
LOCAL_WINDOW = 1024                 # CPG3_LOCAL_WINDOW  local_encoder's window (structural only)
LOCAL_TAU = 30                      # CPG3_LOCAL_TAU
CENTER_POOL_BP = 32                 # CPG3_CENTER_POOL_BP

# prior
PRIOR = True                        # CPG4_PRIOR_DIR is set
PRIOR_FIXED = True                  # CPG4_PRIOR_FIXED=1 g = 1, frozen
DEV_INIT = True                     # CPG4_DEV_INIT=1    zero the head so step 0 = the prior
PRIOR_EPS = 1e-3

# dense supervision
DENSE = True                        # CPG4_DENSE=1
DENSE_CONTEXT_BINS = 16             # CPG4_DENSE_CONTEXT_BINS
DENSE_MAX = 96                      # CPG4_DENSE_MAX

# batching and loss
MULTICELL = 4                       # CPG4_TRAIN_CELLS_PER_KEY=4
PAIRDIFF_WEIGHT = 1.0               # CPG4_PAIRDIFF_WEIGHT=1
PAIRDIFF_KEYS = True                # CPG4_PAIRDIFF_KEYS=1  batches centred on tissue-variable CpGs
LOSS = 'mse'                        # CPG4_LOSS
LOW_WEIGHT = 1.0                    # CPG4_LOW_WEIGHT=1 -> _train_loss is the plain MSE
LOW_THRESH = 0.5                    # CPG4_LOW_THRESH   (metrics only at LOW_WEIGHT == 1)
LOW_MAXCG = 0                       # CPG4_LOW_MAXCG=0: the low-mask puts no CpG-count ceiling on a site
LOWDENS_MAX_CG = 20                 # CPG3_LOWDENS_MAX_CG default (unset in the run): CpGs in the
                                    # local window below which val_lowdens_* is reported
TRAIN_MAX_CPGS = 32                 # CPG_TRAIN_MAX_CPGS
TRAIN_NEIGHBOR_BINS = 4             # CPG_TRAIN_NEIGHBOR_BINS

# validation
VAL_EXTRA = True                    # CPG4_VAL_EXTRA=1
VAL_ALLCELLS = True                 # CPG4_VAL_ALLCELLS=1  keys x ALL cells, so r_between is real
VAL_MAX_CPGS_V4 = 32                # CPG4_VAL_MAX_CPGS
VAL_NEIGHBOR_BINS_V4 = 4            # CPG4_VAL_NEIGHBOR_BINS
VAL_MIN_SAMPLES = 2                 # r_between needs >= this many samples per CpG
VAL_MAX_CPGS = 16                   # CPG_VAL_MAX_CPGS   -- the v3-level pair, distinct from the
VAL_NEIGHBOR_BINS = 1               # CPG_VAL_NEIGHBOR_BINS  CPG4_* ones above (32 / 4)
V3_VAL_MAX_BATCHES = 4800           # CPG3_VAL_MAX_BATCHES -- NOT the config's 1000; the run logs
                                    # 'validation truncated to 4800 batches (config 1000): val_loss is
                                    # NOT comparable', so this number is part of what the metrics mean
VAL_VAR_BATCHES = 4800              # CPG4_VAL_VAR_BATCHES
SPARSE_CELLS = (10, 11, 12, 15, 16, 17)   # the sparse strata of CPG4_VAL_CLS
FREEZE_EVAL = True                  # CPG_FREEZE_EVAL   keep the frozen base in eval() mode

# optimiser (from the s2only arm: stage 2 directly, with stage-1's from-scratch rates)
LR_OLD_CONV = 1e-4                  # CPG4_LR_OLD_CONV
LR_OLD_HEAD = 2e-4                  # CPG4_LR_OLD_HEAD
LR_TOWER = 5e-4                     # CPG4_LR_TOWER
LR_NEW = 5e-4                       # CPG4_LR_NEW
PRIOR_LR = 1e-3                     # CPG4_PRIOR_LR     h only, no weight decay
WEIGHT_DECAY = 1e-4                 # CPG4_WEIGHT_DECAY
WD_TOWER = 0.05                     # CPG4_WD_TOWER     the tower's conv/linear weights
OLD_TRAINABLE = True                # CPG4_OLD_TRAINABLE=1 (no effect at RESIDUAL=0)

# --------------------------------------------------------------- machine-specific, still from env
PRIOR_DIR = os.environ.get('CPG4_PRIOR_DIR', '')          # per-CpG Roadmap prior (mu.npy)
PAIRDIFF_MASK = os.environ.get('CPG4_PAIRDIFF_MASK', '')  # bool[n_cpg], the tissue-variable CpGs
VAL_VAR_MASK = os.environ.get('CPG4_VAL_VAR_MASK', '') or PAIRDIFF_MASK
VAL_CLS = os.environ.get('CPG4_VAL_CLS', '')              # int[n_cpg], CGI x density strata
NUM_WORKERS = int(os.environ.get('CPG_NUM_WORKERS', '4'))
PREFETCH_FACTOR = int(os.environ.get('CPG_PREFETCH_FACTOR', '2'))
PERSISTENT_WORKERS = NUM_WORKERS > 0

if not PRIOR_DIR and os.environ.get('CPG4_PRIOR', '0') != '1':
    raise ImportError(
        'The released CpG model predicts a DEVIATION from the per-CpG Roadmap prior, so the prior '
        'is not optional: set CPG4_PRIOR_DIR for training (l248x_cpg.env does), or CPG4_PRIOR=1 '
        'for inference, where the sparse table\'s prior is handed to v4_grouped_infer.predict() '
        'directly. Without it every prediction would be missing the logit(mu) term.')


def _gn(ch):
    """The tower's normalisation: CPG4_TOWER_NORM=gn, the 'gn' of the released arm's name.

    GroupNorm(1, ch) normalises each segment on its own, which is what lets v4_grouped_infer batch
    segments and get the same features as one at a time. The CPG4_TOWER_NORM=none and =ln ablations
    (nn.Identity and a per-base-pair ChannelLayerNorm) are not in the released model.
    """
    return nn.GroupNorm(1, ch)

class ResBlock1d(nn.Module):
    """MELODY-style residual block: conv k -> GN -> GELU -> conv 1 -> GN, added to the input."""

    def __init__(self, ch, kernel=9, dilation=1, expand=2):
        super().__init__()
        hid = ch * expand
        self.body = nn.Sequential(
            nn.Conv1d(ch, hid, kernel, padding=dilation * (kernel // 2), dilation=dilation, bias=False),
            _gn(hid), nn.GELU(),
            nn.Conv1d(hid, ch, 1, bias=False), _gn(ch),
        )

    def forward(self, x):
        return x + self.body(x)

class Down1d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, 2 * stride + 1, stride=stride, padding=stride)
        self.norm = _gn(cout)

    def forward(self, x):
        return self.norm(self.conv(x))

class Up1d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.up = nn.Upsample(scale_factor=stride, mode='nearest')
        self.conv = nn.Conv1d(cin, cout, 9, padding=4)
        self.norm = _gn(cout)

    def forward(self, x):
        return self.norm(self.conv(self.up(x)))

class CpGAttention(nn.Module):
    """CPG4_CPG_ATTN (see the setting). x (c0, S) decoder features, seg (4, S) one-hot, offsets (K,) query positions
    -> (K, z_dim), zero at init."""
    SIDE = 12                                              # log2 distance buckets per side: 2..3, 4..7, ..., >= 4096

    def __init__(self, c0, z_dim, heads, dim, radius):
        super().__init__()
        self.h, self.d, self.radius = heads, dim, radius
        self.ln = nn.LayerNorm(c0)
        self.q = nn.Linear(c0, heads * dim)
        self.k = nn.Linear(c0, heads * dim)
        self.v = nn.Linear(c0, heads * dim)
        self.dist = nn.Embedding(2 * self.SIDE + 1, heads)
        nn.init.zeros_(self.dist.weight)
        self.k_null = nn.Parameter(torch.zeros(heads * dim))
        self.v_null = nn.Parameter(torch.zeros(heads * dim))
        self.out = nn.Linear(heads * dim, z_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def bucket(self, rel):
        b = torch.floor(torch.log2(rel.abs().clamp_min(1).float())).long().clamp(0, self.SIDE - 1) + 1
        return self.SIDE + torch.sign(rel) * b

    def forward(self, x, seg, offsets):
        S = x.size(-1)
        H, D = self.h, self.d
        offsets = offsets.long().clamp(0, S - 1)
        K = offsets.numel()
        pos = torch.nonzero((seg[1, :-1] > 0.5) & (seg[2, 1:] > 0.5), as_tuple=False).view(-1)   # C of every CG
        idx = torch.cat([offsets, pos])
        f = self.ln(x[:, idx].t().float())                 # (K + M, c0), fp32
        q = self.q(f[:K]).view(K, H, D)
        null = (q * self.k_null.view(1, H, D)).sum(-1, keepdim=True) / math.sqrt(D)          # (K, H, 1)
        if pos.numel():
            k = self.k(f[K:]).view(-1, H, D)
            v = self.v(f[K:]).view(-1, H, D)
            rel = pos.view(1, -1) - offsets.view(-1, 1)                                     # (K, M)
            ok = (rel.abs() > 1) & (rel.abs() <= self.radius)                               # not itself, in range
            lg = torch.einsum('khd,mhd->khm', q, k) / math.sqrt(D) + self.dist(self.bucket(rel)).permute(0, 2, 1)
            lg = lg.masked_fill(~ok.unsqueeze(1), float('-inf'))
            w = torch.softmax(torch.cat([null, lg], dim=-1), dim=-1)                       # null key never masked
            o = w[..., :1] * self.v_null.view(1, H, D) + torch.einsum('khm,mhd->khd', w[..., 1:], v)
        else:
            o = self.v_null.view(1, H, D).expand(K, H, D)
        return self.out(o.reshape(K, H * D))

def _ids_to_numpy(x):
    """CpG ids as a numpy array. Lightning moves the whole batch to the training device, so these arrive as CUDA
    tensors and np.asarray on one raises 'can't convert cuda:0 device type tensor to numpy' (hit on GPU
    2026-09-15; CPU tests cannot see it because there every tensor is already on the host)."""
    if hasattr(x, 'detach'):
        x = x.detach()
    if hasattr(x, 'cpu'):
        x = x.cpu()
    return np.asarray(x)

def load_prior_logit(prior_dir, n_cpg):
    """CPG4_PRIOR_DIR -> (logit(mu), missing indicator): float32 CPU tensors, one row per CpG of the table.
    logit(mu) is 0 where mu is missing (so only h * missing acts there); mu is clipped to [PRIOR_EPS, 1-PRIOR_EPS]."""
    mu = np.load(os.path.join(prior_dir, 'mu.npy')).astype(np.float32)
    if mu.shape != (n_cpg,):
        raise ValueError('prior %s has %s rows but the CpG table has %d -- wrong table (long vs sparse)?'
                         % (prior_dir, mu.shape, n_cpg))
    miss = ~np.isfinite(mu)
    m = np.clip(np.where(miss, 0.5, mu), PRIOR_EPS, 1.0 - PRIOR_EPS)
    lg = np.where(miss, 0.0, np.log(m / (1.0 - m))).astype(np.float32)
    return torch.from_numpy(lg), torch.from_numpy(miss.astype(np.float32))

class MultiCellView:
    """One item = k single-cell batches. Everything else is the wrapped dataset."""

    def __init__(self, base):
        object.__setattr__(self, '_base', base)

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __len__(self):
        return len(self._base)

    def __getitem__(self, groups):
        return tuple(self._base[g] for g in groups)


class SeqTower(nn.Module):
    """
    seg (1, 4, S) one-hot | cond (1, S/128, cond_dim) | offsets (K,) CpG position inside the
    segment  ->  (K, z_dim).

    Flattened to the released geometry: the CPG4_TAP wide branch, the CPG4_FILM_TF / CPG4_TF_ATTN
    TF branches and the CPG4_TOWER_LEVEL projection are gone (all off, see the module docstring), so
    _film takes `cond` alone and there is no branch-mismatch check left to make.

    forward_batched is gone too. It pushed several segments through in one pass, but never
    implemented the cross-CpG pass, so it raised on a CPG4_CPG_ATTN tower -- which this always is.
    Inference does not need it: v4_grouped_infer.tower_batched routes a CpG-attention tower to its
    own tower_batched_cpgattn, which applies the attention per segment exactly as forward() does.
    The attribute names forward() uses (stem, enc0, down1, film, bottleneck, dec2, up2, readout,
    cpg_attn, skip_fine, readout_offsets) are part of that contract: v4_grouped_infer reads them
    directly, so renaming one breaks inference silently.
    """

    def __init__(self, cond_dim, channels=CHANNELS, strides=STRIDES, enc_blocks=ENC_BLOCKS,
                 dec_blocks=DEC_BLOCKS, dilations=BOTTLENECK_DILATIONS, film=FILM,
                 readout_offsets=READOUT_OFFSETS, z_dim=Z_DIM, skip_fine=SKIP_FINE,
                 cpg_attn=CPG_ATTN):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.skip_fine = bool(skip_fine)

        def blocks(ch, n, kernel=9):
            return nn.Sequential(*[ResBlock1d(ch, kernel) for _ in range(n)])

        self.stem = nn.Sequential(nn.Conv1d(4, c0, 15, padding=7), _gn(c0))
        self.enc0 = blocks(c0, enc_blocks)
        self.down1 = Down1d(c0, c1, strides[0])
        self.enc1 = blocks(c1, enc_blocks)
        self.down2 = Down1d(c1, c2, strides[1])
        self.enc2 = blocks(c2, enc_blocks)
        self.down3 = Down1d(c2, c3, strides[2])
        if film:
            self.film = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, 256), nn.GELU(),
                                      nn.Linear(256, 2 * c3))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        else:
            self.film = None
        self.bottleneck = nn.Sequential(*[ResBlock1d(c3, kernel=3, dilation=d) for d in dilations])
        self.up2 = Up1d(c3, c2, strides[2])
        self.dec2 = blocks(c2, dec_blocks)
        self.up1 = Up1d(c2, c1, strides[1])
        self.dec1 = blocks(c1, dec_blocks)
        self.up0 = Up1d(c1, c0, strides[0])
        self.dec0 = blocks(c0, dec_blocks)
        self.register_buffer('readout_offsets', torch.tensor(readout_offsets, dtype=torch.long),
                             persistent=False)
        self.readout = nn.Linear(c0 * len(readout_offsets), z_dim)
        self.cpg_attn = (CpGAttention(c0, z_dim, CPG_ATTN_HEADS, CPG_ATTN_DIM, CPG_ATTN_RADIUS)
                         if cpg_attn else None)

    def forward(self, seg, cond, offsets):
        h0 = self.enc0(self.stem(seg))
        h1 = self.enc1(self.down1(h0))
        h2 = self.enc2(self.down2(h1))
        h3 = self.down3(h2)
        if self.film is not None:
            gb = self.film(cond.float()).transpose(1, 2)          # (1, 2*c3, bins)
            gamma, beta = gb.chunk(2, dim=1)
            h3 = h3 * (1 + gamma.to(h3.dtype)) + beta.to(h3.dtype)
        h3 = self.bottleneck(h3)
        x = self.dec2(self.up2(h3) + h2)
        x = self.up1(x)
        x = self.dec1(x + h1 if self.skip_fine else x)
        x = self.up0(x)
        x = self.dec0(x + h0 if self.skip_fine else x)            # (1, c0, S)
        idx = (offsets.view(-1, 1) + self.readout_offsets.view(1, -1)).clamp(0, x.size(-1) - 1)
        g = x[0][:, idx]                                          # (c0, K, R)
        g = g.permute(1, 0, 2).reshape(idx.size(0), -1)
        z = self.readout(g)
        if self.cpg_attn is not None:
            z = z + self.cpg_attn(x[0], seg[0], offsets).to(z.dtype)
        return z


def load_weights_warmstart(model, path):
    """
    Load every tensor whose name AND shape match; report the rest.
    Same logic as the v2 entry point's function of the same name (copied, because
    importing that script would run its module-level training setup).
    """
    ckpt = torch.load(path, map_location='cpu')['state_dict']
    own = model.state_dict()
    keep, reshaped, unknown = {}, [], []
    for k, v in ckpt.items():
        if k not in own:
            unknown.append(k)
        elif own[k].shape != v.shape:
            reshaped.append('%s %s -> %s' % (k, tuple(v.shape), tuple(own[k].shape)))
        else:
            keep[k] = v
    model.load_state_dict(keep, strict=False)
    print('[warm start] %s' % path)
    print('  loaded from checkpoint : %d/%d tensors' % (len(keep), len(own)))
    if reshaped:
        print('  re-initialised (shape changed):')
        for line in reshaped:
            print('    %s' % line)
    if unknown:
        print('  in checkpoint but not in this model: %s' % unknown)
    fresh = [k for k in own if k not in keep and not any(k == r.split()[0] for r in reshaped)]
    if fresh:
        print('  new in this model, initialised fresh: %d tensors (%s ...)' % (len(fresh), ', '.join(fresh[:6])))
    return model.cuda() if torch.cuda.is_available() else model

def _avg_rank(x):
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    cut = np.flatnonzero(np.diff(xs) != 0) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(x)]])
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) / 2.0 + 1.0, ends - starts)
    return ranks

def auc_score(score, positive):
    """Mann-Whitney AUC, ties counted half. score: higher = more likely positive."""
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    r = _avg_rank(np.asarray(score, dtype=np.float64))
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

class LocalCpGEncoderV3(nn.Module):
    """
    The +-512 bp local path the SeqTower replaced. KEPT BUT NEVER CALLED: v3 builds it
    unconditionally, so conv1/conv2/conv3 are in the released checkpoint and strict=True needs
    them. CPG4_RESIDUAL=0 means forward() never reaches it, and _finish_init freezes it.

    The CPG3_WIDE branch (WideContext, the dilated +-4 kb stack) is gone: wide=False in the
    released run, so it was never constructed and contributes no parameter. With it went
    forward_parts, whose only job was to return the wide output separately for CPG3_WIDE_TO_HEAD.
    What remains is LocalCpGEncoderV2 at pool 1/1 -- the same conv shapes, the same state_dict
    names and the same centre pool as the released checkpoint holds.

    Input  (K, 4, seq_len) DNA one-hot, CpG at seq_len // 2
    Output (K, embed_dim)
    """

    def __init__(self, seq_len=LOCAL_WINDOW, embed_dim=128, tau=float(LOCAL_TAU),
                 center_pool_bp=CENTER_POOL_BP):
        super().__init__()
        self.seq_len = seq_len
        self.center = seq_len // 2
        self.center_half = center_pool_bp
        self.conv1 = nn.Conv1d(5, 64, kernel_size=15, padding=7)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=15, padding=7)
        self.conv3 = nn.Conv1d(128, embed_dim, kernel_size=7, padding=3)
        self.relu = nn.ReLU()
        pos = torch.arange(seq_len).float()
        pos = torch.exp(-torch.abs(pos - self.center) / float(tau))
        self.register_buffer("positional_channel", pos.view(1, 1, -1))

    def forward(self, x):
        K, _, L = x.shape
        assert L == self.seq_len, f"Expected seq_len={self.seq_len}, got {L}"
        x = torch.cat([x, self.positional_channel.expand(K, -1, -1)], dim=1)
        h = self.relu(self.conv1(x))
        h = self.relu(self.conv2(h))
        h = self.relu(self.conv3(h))                   # (K, embed_dim, L)
        return h[:, :, self.center - self.center_half:self.center + self.center_half].mean(dim=-1)

class AllCellsKeySampler(CrossRegionCpGBlockSampler):
    """CPG4_VAL_ALLCELLS: score every cell line on the SAME CpGs, so r_between gets real per-CpG means.

    The parent draws max_batches uniformly from the (key, cell) cross product (`total = n_keys * n_cells`), which is
    right for val_loss -- it spreads the budget over as many distinct loci as possible -- but starves r_between: a
    (region, bin) block is then almost never drawn twice, so almost no CpG reaches VAL_MIN_SAMPLES. Measured on
    version_11083 (1000 batches, 24 cells): val_rbetween_n was 572 CpGs at ~32 CpGs per batch, i.e. only ~19 blocks
    drawn >= 2 times, so val_rbetween_sparse rested on ~2 samples per CpG over ~19 loci. A 2-sample per-CpG mean is
    also attenuated -- within-CpG variance is 0.335 of the total, so reliability is 0.80 at k=2 against 0.988 at
    k=41, shrinking r by ~sqrt(0.80) -- which is why that run read 0.45 where the 41-sample benchmark reads 0.607.

    Here the same budget buys whole keys instead: 1000 batches = ~42 keys x 24 cells, every CpG with all 24 samples.
    The GPU cost is identical, one region forward per (key, cell) either way. Keys are taken whole, so no CpG is
    left with a partial sample set.

    The max_cpgs cap MUST be applied per key rather than per batch. The parent draws `rng.choice(cpgs, max_cpgs)`
    from a shared, advancing rng, so each cell of one key would keep a DIFFERENT random subset and the CpGs still
    would not line up across samples -- the enumeration alone would not fix anything. Here the subset is drawn from
    a key-seeded rng BEFORE the per-cell missing-target filter, so every cell scores the same CpGs except for its
    own missing values.
    """

    def __init__(self, dataset, max_batches=None, val_cls=None, **kw):
        if max_batches is None:
            raise ValueError('AllCellsKeySampler needs max_batches; it is the fixed validation sampler')
        if kw.get('shuffle', True):
            raise ValueError('AllCellsKeySampler is for the unshuffled validation loader')
        # dropped: the CPG4_VAL_STRATIFY check that val_cls must be supplied; strata are not used
        self._val_cls_arr = val_cls
        super().__init__(dataset, max_batches=None, **kw)   # build the groups, skip the parent's key x cell draw
        self._key_cpgs = {}
        self._key_seed = 0 if self.seed is None else int(self.seed)
        self._fixed = self._pick_keys(int(max_batches))
        self._n_batches = len(self._fixed)

    def _key_cpgs_for(self, j):
        """CpGs of key j and its neighbour bins, capped, BEFORE the per-cell filter -- identical for every cell."""
        hit = self._key_cpgs.get(j)
        if hit is not None:
            return hit
        center = int(self._group_keys[j])
        center_bin = center % BINS_PER_REGION
        parts = []
        for d in range(-self.neighbor_bins, self.neighbor_bins + 1):
            b = center_bin + d
            if b < 0 or b >= BINS_PER_REGION:
                continue                       # a neighbour bin never spills into the adjacent region
            if d == 0:
                p = j
            else:
                p = int(np.searchsorted(self._group_keys, center + d))
                if p >= self.n_keys or self._group_keys[p] != center + d:
                    continue
            parts.append(self._cpg_sorted[self._group_starts[p]:self._group_ends[p]])
        if not parts:
            cpgs = self._cpg_sorted[:0]
        else:
            cpgs = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if len(cpgs) > self.max_cpgs:
            sub = np.random.RandomState((self._key_seed + j) % (2 ** 32))
            cpgs = np.sort(sub.choice(cpgs, self.max_cpgs, replace=False))
        self._key_cpgs[j] = cpgs
        return cpgs

    def _batch_for(self, virtual_id, rng):
        """Deterministic: the CpGs come from the key, only the missing-target filter is per cell."""
        v = int(virtual_id)
        cell = int(self.cells[v // self.n_keys])
        cpgs = self._key_cpgs_for(v % self.n_keys)
        if self.valid is not None:
            cpgs = cpgs[self.valid[cell, cpgs]]
        if len(cpgs) == 0:
            return None
        return (cell * self.n_cpg + cpgs).tolist()

    def _key_order(self, rng):
        """The order keys are offered in: a uniform permutation.

        CPG4_VAL_STRATIFY=0, so the chain's draw weighted toward sparse keys (Efraimidis-Spirakis
        weighted sampling without replacement, with CPG4_VAL_STRATIFY_FLOOR keeping unsparse keys in
        the running) is not used. The released run logs 'validation keys drawn uniformly'. Only the
        order keys are OFFERED in ever depended on this; what gets scored is built by
        _key_cpgs_for() either way, so the metric was unchanged by it.
        """
        return rng.permutation(self.n_keys)
    def _pick_keys(self, k):
        """Whole keys, each with all of its cells, until the batch budget is used up."""
        rng = np.random.RandomState(self.seed)
        picked = []
        for j in self._key_order(rng):
            ids = [c * self.n_keys + int(j) for c in range(self.n_cells)]
            live = [v for v in ids if self._batch_for(v, None) is not None]
            if not live:
                continue                       # every cell is missing this block
            if picked and len(picked) + len(live) > k:
                break                          # taking it would break the budget; keys stay whole
            picked.extend(live)
            if len(picked) >= k:
                break
        if not picked:
            raise ValueError('AllCellsKeySampler found no block with a non-missing target')
        keys = set(v % self.n_keys for v in picked)
        self.keys_used = len(keys)
        scored = np.concatenate([self._key_cpgs_for(j) for j in keys]) if keys else np.array([], dtype=np.int64)
        self.cpgs_scored = len(scored)
        self.sparse_share = float('nan')
        if self._val_cls_arr is not None and len(scored):
            self.sparse_share = float(np.isin(self._val_cls_arr[scored].astype(np.int64), SPARSE_CELLS).mean())
            print('v4: validation keys %s -- %d keys, %s CpGs scored, %.1f%% of them sparse'
                  % ('drawn uniformly',
                     self.keys_used, f'{self.cpgs_scored:,}', 100 * self.sparse_share))
        return np.array(sorted(picked), dtype=np.int64)

class MultiCellKeySampler(AllCellsKeySampler):
    """Yields k cell lines at the same key as ONE item, so a batch can see across samples.

    AllCellsKeySampler already picks whole keys and hands every cell the same CpGs; this takes k of those
    cells per key instead of all of them, shuffles the key order for training, and groups them so the loader
    delivers k single-cell batches together.
    """

    def __init__(self, dataset, cells_per_key, max_batches=None, val_cls=None, seed=None, key_mask=None, **kw):
        self._k = int(cells_per_key)
        self._key_mask = key_mask                 # CPG4_PAIRDIFF_KEYS: bool over all CpGs; set BEFORE super() picks keys
        super().__init__(dataset, max_batches=max_batches or 10 ** 9, val_cls=val_cls, seed=seed, **kw)
        if key_mask is not None:
            print('v4: training keys CENTRED on masked CpGs (CPG4_PAIRDIFF_KEYS) -- %s of %s keys have >= 1 masked CpG '
                  'in their own bin; %s key groups of %d cells'
                  % (f'{self._n_masked_keys:,}', f'{self.n_keys:,}', f'{len(self._groups):,}', self._k))

    def _key_order(self, rng):
        """CPG4_PAIRDIFF_KEYS: offer only keys whose OWN bin holds a masked CpG, in random order."""
        if self._key_mask is None:
            return super()._key_order(rng)
        m = np.asarray(self._key_mask)[self._cpg_sorted].astype(np.int64)
        cum = np.concatenate([[0], np.cumsum(m)])
        has = (cum[self._group_ends] - cum[self._group_starts]) > 0
        self._n_masked_keys = int(has.sum())
        keys = np.flatnonzero(has)
        return keys[rng.permutation(len(keys))]

    def _key_cpgs_for(self, j):
        """CPG4_PAIRDIFF_KEYS: when the window is capped, keep the masked CpGs first, then fill at random."""
        if self._key_mask is None:
            return super()._key_cpgs_for(j)
        hit = self._key_cpgs.get(j)
        if hit is not None:
            return hit
        cap = self.max_cpgs
        self.max_cpgs = 10 ** 9                   # the uncapped window from the parent
        try:
            cpgs = super()._key_cpgs_for(j)
        finally:
            self.max_cpgs = cap
        if len(cpgs) > cap:
            sub = np.random.RandomState((self._key_seed + j) % (2 ** 32))
            mk = np.asarray(self._key_mask)[cpgs]
            masked, rest = cpgs[mk], cpgs[~mk]
            if len(masked) >= cap:
                cpgs = np.sort(sub.choice(masked, cap, replace=False))
            else:
                cpgs = np.sort(np.concatenate([masked, sub.choice(rest, cap - len(masked), replace=False)]))
        self._key_cpgs[j] = cpgs
        return cpgs

    def _pick_keys(self, k):
        """Every key that has at least `self._k` usable cells, grouped, in shuffled order."""
        rng = np.random.RandomState(self.seed)
        groups = []
        for j in self._key_order(rng):
            live = [int(c) * self.n_keys + int(j) for c in range(self.n_cells)]
            live = [v for v in live if self._batch_for(v, None) is not None]
            if len(live) < self._k:
                continue
            groups.append([live[i] for i in rng.choice(len(live), self._k, replace=False)])
            if len(groups) * self._k >= k:
                break
        if not groups:
            raise ValueError('MultiCellKeySampler found no key with %d usable cell lines' % self._k)
        self.keys_used, self.cpgs_scored = len(groups), 0
        self._groups = groups
        return np.array([v for g in groups for v in g], dtype=np.int64)

    def __iter__(self):
        order = np.random.RandomState(self.seed).permutation(len(self._groups)) if self.seed is not None \
            else np.random.permutation(len(self._groups))
        for gi in order:
            yield [self._batch_for(v, None) for v in self._groups[gi]]

    def __len__(self):
        return len(self._groups)

class VarKeySampler(AllCellsKeySampler):
    """CPG4_VAL_VAR_BATCHES: AllCellsKeySampler whose keys are centred on masked (tissue-variable) CpGs.

    Same whole-key, every-cell design (so the across-sample deviations line up per CpG), but only keys whose OWN bin
    holds a masked CpG are offered, and a capped window keeps its masked CpGs first -- the validation twin of
    MultiCellKeySampler under CPG4_PAIRDIFF_KEYS. Deterministic for a given seed."""

    def __init__(self, dataset, key_mask, **kw):
        self._key_mask = np.asarray(key_mask, dtype=bool)     # BEFORE super(), which picks the keys
        super().__init__(dataset, **kw)

    def _key_order(self, rng):
        m = self._key_mask[self._cpg_sorted].astype(np.int64)
        cum = np.concatenate([[0], np.cumsum(m)])
        has = (cum[self._group_ends] - cum[self._group_starts]) > 0
        self._n_masked_keys = int(has.sum())
        keys = np.flatnonzero(has)
        return keys[rng.permutation(len(keys))]

    def _key_cpgs_for(self, j):
        hit = self._key_cpgs.get(j)
        if hit is not None:
            return hit
        cap = self.max_cpgs
        self.max_cpgs = 10 ** 9
        try:
            cpgs = super()._key_cpgs_for(j)                   # caches the uncapped window; overwritten below
        finally:
            self.max_cpgs = cap
        if len(cpgs) > cap:
            sub = np.random.RandomState((self._key_seed + j) % (2 ** 32))
            mk = self._key_mask[cpgs]
            masked, rest = cpgs[mk], cpgs[~mk]
            if len(masked) >= cap:
                cpgs = np.sort(sub.choice(masked, cap, replace=False))
            else:
                cpgs = np.sort(np.concatenate([masked, sub.choice(rest, cap - len(masked), replace=False)]))
        self._key_cpgs[j] = cpgs
        return cpgs



class EpiStrataCpG(pl.LightningModule):
    """The released EpiStrata CpG model. See the module docstring for the architecture and
    for what the chain had here that this does not."""

    def __init__(self, pretrained_model, batch_size,
                 hidden_dim=8, fc_last_dim=128,
                 local_embed_dim=128, neighbor_bins=2,
                 cpg_sigmoid_factor: float = 50.0):
        """
        pretrained_model : the loaded bin-level base (EpiStrataBase / the RM6sub24 checkpoint).
                           Its .base, .fc_epigenetic and .fc_meth are taken and frozen.
        batch_size       : kept only because save_hyperparameters records it (10 in the released run).

        neighbor_bins defaults to 2 and is then OVERWRITTEN below with CONCAT_N (10). That looks
        wrong and is deliberate: in the chain, save_hyperparameters() ran at this level, before the
        v4 subclass replaced the attribute, so every released checkpoint records
        'neighbor_bins': 2 while the model actually pooled 2*10+1 = 21 bins. Keeping the stale
        default here reproduces that record exactly. Do not "fix" it to CONCAT_N: the attribute the
        model uses is set after save_hyperparameters, which is what the released file holds.
        """
        super().__init__()
        self.batch_size = batch_size
        self.fc_last_dim = fc_last_dim
        self.hidden_dim = hidden_dim
        self.local_embed_dim = local_embed_dim
        self.neighbor_bins = neighbor_bins
        self.cpg_sigmoid_factor = cpg_sigmoid_factor
        # saved BEFORE neighbor_bins is overwritten, so hyper_parameters matches the released
        # checkpoint: {'batch_size': 10, 'hidden_dim': 8, 'fc_last_dim': 128,
        #              'local_embed_dim': 128, 'neighbor_bins': 2, 'cpg_sigmoid_factor': 50.0}
        self.save_hyperparameters('batch_size', 'hidden_dim', 'fc_last_dim',
                                  'local_embed_dim', 'neighbor_bins', 'cpg_sigmoid_factor')

        # ---------- the frozen base and its two bin-level heads ----------
        self.base = pretrained_model.base
        self.fc_epigenetic = pretrained_model.fc_epigenetic      # the nine marks per bin: USED (z_epi)
        self.fc_bin_meth = pretrained_model.fc_meth              # bin methylation: in the checkpoint,
        #                                                          never evaluated (see the docstring)
        for mod in (self.base, self.fc_epigenetic, self.fc_bin_meth):
            for p in mod.parameters():
                p.requires_grad = False

        # ---------- the local path: in the checkpoint, never run (CPG4_RESIDUAL=0) ----------
        self.local_window = LOCAL_WINDOW
        self.local_encoder = LocalCpGEncoderV3(seq_len=LOCAL_WINDOW, embed_dim=local_embed_dim,
                                               tau=float(LOCAL_TAU), center_pool_bp=CENTER_POOL_BP)
        in_dim = fc_last_dim + hidden_dim + local_embed_dim      # 264, as the checkpoint has it
        self.fc_cpg_meth = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 1), nn.Sigmoid())

        # ---------- the tower, and everything hanging off it ----------
        self.neighbor_bins = CONCAT_N        # 21 bins pooled into z_region / z_epi; AFTER the save
        cond_dim = fc_last_dim + hidden_dim + 1     # 137: [seq_embed_b, epi_b, in-region flag]
        self._cond_dim = cond_dim
        self.tower = SeqTower(cond_dim)
        self._finish_init()

    def _finish_init(self):
        """The rest of __init__: everything that hangs off the tower's output."""
        self.ln_v4 = nn.Identity()                                            # CPG4_Z_LN=0
        # Built unconditionally by the chain, so they are in the released checkpoint and
        # strict=True needs them -- but CPG4_HEAD_BIN=off means forward() never evaluates them.
        # Their sizes are what make the run's 'head + LNs 22,353' add up; see new_modules().
        self.ln_v4_region = nn.LayerNorm(self._pool_mult() * self.fc_last_dim)   # 21 x 128
        self.ln_v4_epi = nn.LayerNorm(self._pool_mult() * self.hidden_dim)       # 21 x 8
        self.delta_head = nn.Sequential(
            nn.Linear(self._rep_dim(), DELTA_HIDDEN), nn.GELU(),
            nn.Linear(DELTA_HIDDEN, 1),
        )
        # NOT zero-initialised here: the chain zeroed delta_head only under CPG4_RESIDUAL, which is
        # off. CPG4_DEV_INIT does it in setup() instead, which is the point that runs after any warm
        # start -- so the zeroing sticks. The released run logs 'DEV_INIT -- zeroed delta_head.2'.

        # CPG4_PRIOR_FIXED=1: g is 1 and frozen (in no optimiser group); h is learned from 0.
        # Bare Parameters, so they are saved in the checkpoint and inference's load_checkpoint
        # refuses a model built without them.
        self.prior_gate = nn.Parameter(torch.ones(()), requires_grad=False)
        self.prior_miss = nn.Parameter(torch.zeros(()))
        self._prior_logit = self._prior_missing = None
        self._prior_off = False
        self._prior_checked = False

        # The local path never trains: CPG4_OLD_TRAINABLE=1 has no effect at CPG4_RESIDUAL=0, and
        # configure_optimizers gives it no group either.
        for p in list(self.local_encoder.parameters()) + list(self.fc_cpg_meth.parameters()):
            p.requires_grad = False

        self.dataset_train = None
        self._cpg_seen = 0
        self._batches_seen = 0
        self._diag_losses = None
        self._last_terms = None
        self._contrib_acc = None      # read by the entry point's StepPrinter callback

    def setup(self, stage):
        """Build the dataset, the held-out-chromosome split, and everything that needs the CpG count.

        This is the four setup() methods of the chain in one, in the order they ran:
        crossregion (the split) -> fast (the block-aware wrapper) -> v3 (the local window) ->
        v4 (the tower's dataset view, the prior, the masks).
        """
        # ---------------------------------------------------------------- the table
        # CPG_DATA_PATH: read <dir>/data/encode instead of EpiGePT/data/encode, so a run can train on
        # another table (long248x) without repointing the shared EpiGePT/data/encode link.
        data_path = os.environ.get('CPG_DATA_PATH', '') or 'EpiGePT'
        train_cells = np.load(f'{data_path}/data/encode/train_test_cells.npy')
        if data_path != 'EpiGePT':
            print('CPG_DATA_PATH: CpG training data from %s/data/encode' % data_path)
        self.dataset = GenomicData(train_cells, path=data_path)

        # ---------------------------------------------------------------- the split
        # Whole regions (whole chromosomes, chr8 + chr18) are held out, so no validation CpG shares a
        # region -- and therefore no local context and no region embedding -- with a training CpG.
        split = cross_region_split(self.dataset, mode=VAL_SPLIT_MODE, val_chroms=VAL_CHROMS,
                                   val_region_frac=VAL_REGION_FRAC, seed=VAL_SEED)
        self.val_cpg_cross = split['val_cpg']
        # Control set: CpGs held out of training but INSIDE the training regions, so their
        # neighbours are still seen. Comparing its loss with the cross-region loss separates
        # "learnt local context" from "learnt transferable sequence rules".
        if INREGION_VAL_FRAC > 0:
            self.train_cpg, self.val_cpg_inregion = holdout_fraction(
                split['train_cpg'], frac=INREGION_VAL_FRAC, seed=VAL_SEED)
        else:
            self.train_cpg, self.val_cpg_inregion = split['train_cpg'], None

        n_cells = self.dataset.n_celllines
        self.train_cells = np.arange(n_cells)
        # CPG_VAL_CELLS_FILE: validate on exactly these cells (positions in train_test_cells) --
        # the 24 long-set samples inside long248x -- instead of a random VAL_CELL_SUBSAMPLE.
        val_cells_file = os.environ.get('CPG_VAL_CELLS_FILE', '')
        if val_cells_file:
            vc = np.load(val_cells_file).astype(np.int64)
            if vc.ndim != 1 or len(vc) == 0 or vc.min() < 0 or vc.max() >= n_cells or len(np.unique(vc)) != len(vc):
                raise ValueError('CPG_VAL_CELLS_FILE %s: need distinct cell positions in 0..%d, got %s'
                                 % (val_cells_file, n_cells - 1, vc))
            self.val_cells = np.sort(vc)
            print('CPG_VAL_CELLS_FILE: validation on %d fixed cells (%s)' % (len(vc), val_cells_file))
        elif VAL_CELL_SUBSAMPLE and VAL_CELL_SUBSAMPLE < n_cells:
            rng = np.random.RandomState(VAL_SEED)
            self.val_cells = np.sort(rng.choice(n_cells, size=VAL_CELL_SUBSAMPLE, replace=False))
        else:
            self.val_cells = self.train_cells
        self._inregion_loader = None

        print('cross-region split (%s): held out %d/%d regions on %s'
              % (VAL_SPLIT_MODE, len(split['val_regions']), len(self.dataset.regions),
                 ','.join(split['val_chroms'])))
        print('  train CpGs      : %d' % len(self.train_cpg))
        print('  val CpGs (cross): %d' % len(self.val_cpg_cross))
        print('  val CpGs (in-region control): %s'
              % (len(self.val_cpg_inregion) if self.val_cpg_inregion is not None else 'disabled'))
        print('  cell lines: %d train / %d val' % (len(self.train_cells), len(self.val_cells)))
        # A NaN in the methylation matrix is missing coverage, not a zero. The samplers drop those
        # (cell line, CpG) pairs -- per pair, so a site missing in one sample is still trained on in
        # the samples that have it. A sudden drop in this rate means the target table changed, which
        # is what turned the loss into NaN before.
        valid = valid_target_mask(self.dataset)
        print('  targets with a value (%% of cell line x CpG pairs):')
        print('    train           : %.2f%%' % (100 * valid[:, self.train_cpg].mean()))
        print('    val (cross)     : %.2f%%' % (100 * valid[np.ix_(self.val_cells, self.val_cpg_cross)].mean()))
        if self.val_cpg_inregion is not None:
            print('    val (in-region) : %.2f%%'
                  % (100 * valid[np.ix_(self.val_cells, self.val_cpg_inregion)].mean()))

        # Adopt the loaded GenomicData into the block-aware subclass. Wrapping rather than
        # re-constructing keeps the memmaps and the 3M-row CpG index shared instead of opened twice.
        self.dataset = FastGenomicData(self.dataset)
        self.dataset.local_window = LOCAL_WINDOW
        self.dataset.half_window = LOCAL_WINDOW // 2
        print('v3: local window %d bp, 1 bp resolution, centre pool +-%d bp, tau %g'
              % (LOCAL_WINDOW, CENTER_POOL_BP, LOCAL_TAU))
        if V3_VAL_MAX_BATCHES != VAL_MAX_BATCHES:
            print('v3: WARNING validation truncated to %d batches (config %d): val_loss is NOT comparable'
                  % (V3_VAL_MAX_BATCHES, VAL_MAX_BATCHES))

        # ---------------------------------------------------------------- the tower's own state
        print('v4: training batches carry %d cell lines at the same key (CPG4_TRAIN_CELLS_PER_KEY), so the '
              'across-sample term is differentiable inside a batch. Cost: %d base forwards per optimiser '
              'step -- the personal genome differs per sample, so they cannot be shared.' % (MULTICELL, MULTICELL))
        # g is re-asserted here rather than in __init__ because setup() runs AFTER any warm start,
        # which may have loaded a learned g from a prior-trained checkpoint.
        with torch.no_grad():
            self.prior_gate.fill_(1.0)
        self.prior_gate.requires_grad_(False)
        print('v4: prior weight g FIXED at 1 (CPG4_PRIOR_FIXED); h = %.4g still learned' % float(self.prior_miss))
        if DEV_INIT and stage in (None, 'fit'):
            # After the warm start, so the zeroing sticks while features keep theirs. 'fit' only:
            # scoring a trained DEV_INIT checkpoint must not re-zero its head.
            with torch.no_grad():
                self.delta_head[-1].weight.zero_()
                self.delta_head[-1].bias.zero_()
            print('v4: DEV_INIT -- zeroed delta_head.%d after the warm start: the network starts at 0, so step 0 '
                  'predicts the prior alone and training learns the deviation from it' % (len(self.delta_head) - 1))

        self._var_mask = None
        if VAL_VAR_MASK:
            vm = np.load(VAL_VAR_MASK)
            if vm.dtype != np.bool_ or vm.shape != (self.dataset.n_cpg,):
                raise ValueError('CPG4_VAL_VAR_MASK %s: need a bool array of shape (%d,), got %s %s'
                                 % (VAL_VAR_MASK, self.dataset.n_cpg, vm.dtype, vm.shape))
            self._var_mask = vm
            print('v4: tissue-specificity validation metrics on %s masked CpGs (%s)'
                  % (f'{int(vm.sum()):,}', VAL_VAR_MASK))
        if PAIRDIFF_MASK:
            m = np.load(PAIRDIFF_MASK)
            if m.dtype != np.bool_ or m.shape != (self.dataset.n_cpg,):
                raise ValueError('CPG4_PAIRDIFF_MASK %s: need a bool array of shape (%d,), got %s %s'
                                 % (PAIRDIFF_MASK, self.dataset.n_cpg, m.dtype, m.shape))
            self._pairdiff_mask = torch.from_numpy(m)
            tr = np.zeros(self.dataset.n_cpg, dtype=bool)
            tr[self.train_cpg] = True
            print('v4: pairwise-difference loss ON (weight %g, k = %d cells per key) on %s masked CpGs = %.1f%% of '
                  'the training CpGs (%s)' % (PAIRDIFF_WEIGHT, MULTICELL, f'{int((m & tr).sum()):,}',
                                              100 * (m & tr).sum() / max(tr.sum(), 1), PAIRDIFF_MASK))
        else:
            print('v4: pairwise-difference loss ON (weight %g, k = %d) on EVERY CpG -- no CPG4_PAIRDIFF_MASK'
                  % (PAIRDIFF_WEIGHT, MULTICELL))

        self._prior_logit, self._prior_missing = load_prior_logit(PRIOR_DIR, self.dataset.n_cpg)
        print('v4: Roadmap prior %s -- %d CpGs, %.3f with a prior; dial g = %.4g, h = %.4g (0 = warm-start model)'
              % (PRIOR_DIR, self.dataset.n_cpg, 1.0 - float(self._prior_missing.mean()),
                 float(self.prior_gate), float(self.prior_miss)))

        allowed = np.zeros(self.dataset.n_cpg, dtype=bool)
        allowed[self.train_cpg] = True
        self.dataset = FastGenomicDataV4(self.dataset, seg_bins=SEG_BINS, dense=False, dense_allowed=allowed,
                                         dense_context_bins=DENSE_CONTEXT_BINS, dense_max=DENSE_MAX)
        self.dataset_train = self.dataset.view(dense=DENSE)

        n = lambda ms: sum(p.numel() for m in ms for p in m.parameters())
        print('v4: STANDALONE tower (old local path not run, head randomly initialised)')
        print('v4: tower randomly initialised')
        print('v4: segment %d bins = %d bp; tower channels %s, enc %d / dec %d blocks, bottleneck dilations %s, '
              'fine skips (1 / 4 bp) %s'
              % (SEG_BINS, SEG_BINS * BIN_BP, ','.join(map(str, CHANNELS)), ENC_BLOCKS, DEC_BLOCKS,
                 ','.join(map(str, BOTTLENECK_DILATIONS)), 'on' if SKIP_FINE else 'OFF'))
        print('v4: FiLM from base bins %s; readout offsets %s; z %d (LayerNorm %s); delta hidden %d'
              % ('ON' if FILM else 'off', ','.join(map(str, READOUT_OFFSETS)), Z_DIM,
                 'on' if Z_LN else 'off', DELTA_HIDDEN))
        print('v4: CpG-to-CpG attention ON -- %d heads x %d d, +-%d bp, keys at every other CG of the segment '
              '(read from the sequence, so no measured methylation enters)'
              % (CPG_ATTN_HEADS, CPG_ATTN_DIM, CPG_ATTN_RADIUS))
        print('v4: dense supervision %s (context >= %d bins, at most %d extras per batch; training CpGs only)'
              % ('ON' if DENSE else 'off', DENSE_CONTEXT_BINS, DENSE_MAX))

        self._val_cls = None
        if VAL_EXTRA:
            self._val_cls = np.load(VAL_CLS)
            if self._val_cls.shape != (self.dataset.n_cpg,):
                raise ValueError('CPG4_VAL_CLS has %s strata, the table has %d CpGs'
                                 % (self._val_cls.shape, self.dataset.n_cpg))
            print('v4: extra validation metrics ON (r_between + sparse strata; val_loss unchanged); '
                  'CpGs per region forward %d, neighbour bins %d; r_between needs >= %d samples per CpG'
                  % (VAL_MAX_CPGS_V4, VAL_NEIGHBOR_BINS_V4, VAL_MIN_SAMPLES))
        if VAL_ALLCELLS:
            print('v4: validation scores keys x ALL cells, so every scored CpG carries every sample (r_between '
                  'needs real per-CpG means). val_loss and val_loss_inregion are NOT comparable with runs that '
                  'had CPG4_VAL_ALLCELLS off -- the set of validated CpGs is different.')
        print('v4: training loss %s, weight %g for targets < %g (validation metrics stay unweighted MSE)'
              % (LOSS, LOW_WEIGHT, LOW_THRESH))
        print('v4: params tower %s, head + LNs %s; old path NOT USED (lr conv %g, head %g); lr tower %g, head %g; '
              'weight decay %g, tower conv/linear weights %g'
              % (f'{n([self.tower]):,}', f'{n(self.new_modules()[1:]):,}',
                 LR_OLD_CONV, LR_OLD_HEAD, LR_TOWER, LR_NEW, WEIGHT_DECAY, WD_TOWER))

    def _pool_bins(self, source, cpg_bin):
        """CPG4_CONCAT5: the 2N+1 bins around each CpG's bin, concatenated in order (-N .. +N); outside the region = 0.
        source (L, D), cpg_bin (K,) -> (K, (2N+1) * D)."""
        N = int(self.neighbor_bins)
        L = source.size(0)
        offs = torch.arange(-N, N + 1, device=source.device)
        idx = cpg_bin.long().unsqueeze(1) + offs.unsqueeze(0)              # (K, 2N+1)
        valid = (idx >= 0) & (idx < L)
        g = source[idx.clamp(0, L - 1)] * valid.unsqueeze(-1).to(source.dtype)
        return g.reshape(g.size(0), -1)

    def _pool_mult(self):
        """How many copies of a bin vector z_region / z_epi carry: 1 (mean) or 2N+1 (CPG4_CONCAT5)."""
        return 2 * int(self.neighbor_bins) + 1 if CONCAT5 else 1

    def _rep_dim(self):
        """Width of rep = [z_v4, LN z_region, LN z_epi], the input of the delta head and the heads built on it."""
        if HEAD_BIN == 'off':
            return Z_DIM
        return Z_DIM + self._pool_mult() * (self.fc_last_dim + self.hidden_dim)

    def _base_transformer_layers(self):
        """The base's transformer stack: HuggingFace BertModel -> BertEncoder -> ModuleList.

        Looked up defensively and refused loudly, because a base without this structure (the CPU test's
        fake, or a different pretrained model) would otherwise die on an AttributeError deep in __init__
        with nothing naming the cause.
        """
        enc = getattr(self.base, 'encoder', None)
        inner = getattr(enc, 'encoder', None)
        layers = getattr(inner, 'layer', None)
        if layers is None or not hasattr(layers, '__len__'):
            raise ValueError('CPG4_UNFREEZE_LAYERS needs base.encoder.encoder.layer (a HuggingFace '
                             'BertModel stack); this base has encoder=%s, encoder.encoder=%s'
                             % (type(enc).__name__, type(inner).__name__))
        return layers

    def _prior_term(self, cpg_ids, ref):
        """g * logit(mu) + h * [mu missing] for this batch's CpGs, shaped and typed like `ref` (the logit)."""
        if self._prior_logit is None:
            raise RuntimeError('CPG4_PRIOR is on but no prior is loaded: training needs CPG4_PRIOR_DIR (loaded in '
                               'setup); inference passes the sparse-table prior to v4_grouped_infer.predict()')
        ids = torch.from_numpy(_ids_to_numpy(cpg_ids).reshape(-1).astype(np.int64))
        if ids.numel() != ref.numel():
            raise ValueError('prior lookup: %d cpg_ids for %d predictions' % (ids.numel(), ref.numel()))
        lg = self._prior_logit[ids].to(ref.device, ref.dtype).view_as(ref)
        ms = self._prior_missing[ids].to(ref.device, ref.dtype).view_as(ref)
        return self.prior_gate.to(ref.dtype) * lg + self.prior_miss.to(ref.dtype) * ms

    def _prior_verify(self, b):
        """Step-0 check on a REAL batch: with g = h = 0 the prior term must be exactly 0, and the prediction must equal
        the prediction with the prior switched off. Checks the output, not the weights. Skipped (with a note) when the
        dial is already non-zero, i.e. a resumed run."""
        region_seq, region_tf, local_seq, cpg_bin, _, seg_bin0, cpg_pos, _, cpg_ids = b
        g, h = float(self.prior_gate), float(self.prior_miss)
        self._prior_checked = True
        if g != 0.0 or h != 0.0:
            print('[prior] dial already non-zero (g = %.4g, h = %.4g): resumed run, step-0 check skipped' % (g, h))
            return
        was = self.training
        self.eval()
        try:
            with torch.no_grad():
                p_on, _, _ = self._forward_v4(region_seq, region_tf, local_seq, cpg_bin, seg_bin0, cpg_pos, cpg_ids=cpg_ids)
                self._prior_off = True
                p_off, _, _ = self._forward_v4(region_seq, region_tf, local_seq, cpg_bin, seg_bin0, cpg_pos)
                term = self._prior_term(cpg_ids, p_on)
        finally:
            self._prior_off = False
            self.train(was)
        d = float((p_on.float() - p_off.float()).abs().max())
        t = float(term.abs().max())
        if t != 0.0 or not d <= 1e-4:
            raise RuntimeError('[prior] step-0 check FAILED: prior term max |%.3g| (must be 0), max |pred on - pred off| '
                               '%.3g (must be <= 1e-4)' % (t, d))
        ids = torch.from_numpy(_ids_to_numpy(cpg_ids).reshape(-1).astype(np.int64))
        print('[prior] VERIFIED step 0 on a real batch: prior term exactly 0, max |pred(prior on) - pred(prior off)| = '
              '%.2e over %d CpGs (%.3f of them with a prior)'
              % (d, ids.numel(), 1.0 - float(self._prior_missing[ids].mean())), flush=True)

    @staticmethod
    def _train_loss(pred, logit_old, delta, target, low=None):
        """The training loss for one cell: plain per-cell MSE.

        CPG4_LOSS=mse and CPG4_LOW_WEIGHT=1, which is exactly _cpg_loss -- the chain's bce branch
        and its low-methylation up-weighting are not in the released model. `low` is still accepted,
        and must stay None: _low_mask, which built it, went with the up-weighting (CPG4_LOW_MAXCG=0
        meant it was only ever `target < 0.5` anyway).
        """
        if low is not None:
            raise ValueError('CPG4_LOW_WEIGHT=1 in the released model: there is no up-weighted subset, '
                             'so low must be None')
        return EpiStrataCpG._cpg_loss(pred, target)

    def _pairdiff_loss(self, preds, targets, id_lists):
        """CPG4_PAIRDIFF: across-sample deviation loss over this batch's cells, on masked CpGs seen in >= 2 cells.

        Per CpG c with n_c >= 2 cells: sum_s ((p_s - mean p) - (y_s - mean y))^2; summed over CpGs and divided by the
        number of (cell, CpG) entries used. Returns (loss, n_cpgs_used). float32 for the same AMP reason as
        _rbetween_loss.
        """
        p = torch.cat(preds).float()
        y = torch.cat(targets).float()
        ids = np.concatenate(id_lists)
        uniq, inv = np.unique(ids, return_inverse=True)
        inv_t = torch.as_tensor(inv, dtype=torch.long, device=p.device)
        ok = torch.isfinite(p) & torch.isfinite(y)
        if self._pairdiff_mask is not None:
            ok = ok & self._pairdiff_mask[torch.as_tensor(ids, dtype=torch.long)].to(p.device)
        w = ok.to(p.dtype)
        p0 = torch.where(ok, p, torch.zeros_like(p))               # select first: NaN * 0 is NaN
        y0 = torch.where(ok, y, torch.zeros_like(y))
        n = torch.zeros(len(uniq), dtype=p.dtype, device=p.device).index_add_(0, inv_t, w)
        mp = torch.zeros(len(uniq), dtype=p.dtype, device=p.device).index_add_(0, inv_t, p0 * w)
        my = torch.zeros(len(uniq), dtype=p.dtype, device=p.device).index_add_(0, inv_t, y0 * w)
        keep_c = n >= 2
        use = ok & keep_c[inv_t]
        n_used = int(keep_c.sum())
        if not bool(use.any()):
            return p.sum() * 0.0, 0                                # nothing comparable; keeps the graph
        nn_ = n.clamp(min=1)
        dev = (p0 - (mp / nn_)[inv_t]) - (y0 - (my / nn_)[inv_t])
        return (dev[use] ** 2).sum() / use.sum().to(p.dtype), n_used

    def _segment(self, region_seq, seq_embed, pred_bin_epi, seg_bin0, tap_embed=None):
        """Raw one-hot segment (zero-padded outside the region), the per-bin FiLM input, and -- with
        CPG4_TAP -- the wide FiLM input on the same bins with the same outside-the-region mask."""
        S = SEG_BINS * BIN_BP
        L = region_seq.size(-1)
        start = seg_bin0 * BIN_BP
        lo, hi = max(start, 0), min(start + S, L)
        seg = region_seq.new_zeros(1, region_seq.size(1), S)
        if hi > lo:
            seg[:, :, lo - start:hi - start] = region_seq[:, :, lo:hi]
        cond = cond_wide = None
        if FILM:
            n_bins = seq_embed.size(1)
            b = torch.arange(seg_bin0, seg_bin0 + SEG_BINS, device=seq_embed.device)
            inside = ((b >= 0) & (b < n_bins)).to(seq_embed.dtype).unsqueeze(-1)
            bc = b.clamp(0, n_bins - 1)
            feats = torch.cat([seq_embed[0, bc], pred_bin_epi[0, bc].to(seq_embed.dtype)], dim=-1) * inside
            cond = torch.cat([feats, inside], dim=-1).unsqueeze(0)
            if tap_embed is not None:
                cond_wide = (tap_embed[0, bc] * inside).unsqueeze(0)
        return seg, cond, cond_wide

    def forward_block(self, *args, **kwargs):
        raise NotImplementedError('v4 needs seg_bin0 and cpg_pos: use _forward_v4 with the 9-item v4 batch')

    def new_modules(self):
        """The trainable modules, tower first (configure_optimizers gives it its own groups and
        takes new_modules()[1:] as the head group).

        ln_v4_region and ln_v4_epi are in here even though CPG4_HEAD_BIN=off means forward() never
        evaluates them: that is how the released run counted them, and the run's own line
        'params tower 9,091,510, head + LNs 22,353' is delta_head 16,641 + ln_v4_region 5,376 +
        ln_v4_epi 336 = 22,353 exactly. They receive no gradient, so AdamW skips them.
        """
        return [self.tower, self.ln_v4, self.ln_v4_region, self.ln_v4_epi, self.delta_head]

    def _forward_v4(self, region_seq, region_tf, local_seq, cpg_bin, seg_bin0, cpg_pos, cpg_ids=None):
        """
        One region, one sample -> pred (K,), logit_old (always None here), delta (K,).

        local_seq is accepted and ignored: CPG4_RESIDUAL=0, so the local path is not run and
        logit_old stays None. It is still in the signature because the dataset yields it and
        3_evaluation/01_inference/check_infer_equivalence.py calls this method with it.
        """
        seg_bin0 = int(seg_bin0)

        # ---- frozen base: the nine marks and the 128-dim per-bin sequence embedding
        x = self.base.convmodule(region_seq)
        x = x.transpose(1, 2)
        x = torch.cat([x, region_tf], dim=2)
        x = self.base.encoder(inputs_embeds=x)
        seq_embed = F.relu(self.base.fc1(x[0]))
        pred_bin_epi = self.fc_epigenetic(seq_embed)

        # ---- 21 bins around the CpG, pooled (CPG4_CONCAT5=1, CPG4_CONCAT_N=10)
        z_region = self._pool_bins(seq_embed[0], cpg_bin)
        z_epi = self._pool_bins(pred_bin_epi[0], cpg_bin)

        # ---- the tower over the CpG's own 72-bin segment, FiLM-conditioned on those bins
        seg, cond, _ = self._segment(region_seq, seq_embed, pred_bin_epi, seg_bin0, None)
        z_v4 = self.tower(seg, cond, cpg_pos - seg_bin0 * BIN_BP)
        h_v4 = self.ln_v4(z_v4)                     # CPG4_Z_LN=0: ln_v4 is Identity

        # CPG4_HEAD_BIN=off: the head reads the tower alone. z_region and z_epi reach the model
        # only through the tower's bottleneck FiLM, inside _segment -- not a second time here.
        # They are still computed above because _segment's cond is built from them.
        rep = h_v4
        delta = self.delta_head(rep).squeeze(-1)

        logit = delta                               # logit_old is None: no local path to add
        if not self._prior_off:
            if cpg_ids is None:
                raise ValueError('the Roadmap prior is on: _forward_v4 needs cpg_ids to look it up')
            logit = logit + self._prior_term(cpg_ids, logit)
        return torch.sigmoid(logit), None, delta

    def training_step(self, batch, batch_idx):
        """CPG4_TRAIN_CELLS_PER_KEY=4, so every batch is a group of cells at one key and the work is
        done by _training_step_multicell. The single-cell body the chain had here is gone with it."""
        if not self._prior_checked:
            self._prior_verify(batch[0])
        self.log("train_prior_gate", self.prior_gate.detach(), on_step=True, on_epoch=False)
        self.log("train_prior_miss", self.prior_miss.detach(), on_step=True, on_epoch=False)
        return self._training_step_multicell(batch, batch_idx)

    def _training_step_multicell(self, batch, batch_idx):
        """MULTICELL cells at one key, all in one graph, so the across-sample term is differentiable
        inside the batch.

        The per-cell losses are exactly what a single-cell step would compute; the only term that
        needs the group is CPG4_PAIRDIFF_WEIGHT * pairdiff. Cost is MULTICELL base forwards per
        optimiser step -- the personal genome differs per sample, so they cannot be shared, and
        gradient accumulation is not a substitute because the pair term needs them simultaneously.
        """
        preds, targets, id_lists, per_cell = [], [], [], []
        for b in batch:
            region_seq, region_tf, local_seq, cpg_bin, target, seg_bin0, cpg_pos, is_sampled, cpg_ids = b
            pred, logit_old, delta = self._forward_v4(region_seq, region_tf, local_seq, cpg_bin,
                                                      seg_bin0, cpg_pos, cpg_ids=cpg_ids)
            # CPG4_LOW_WEIGHT=1: no low-methylation up-weighting, so _train_loss is the plain MSE
            per_cell.append(self._train_loss(pred, logit_old, delta, target, None))
            preds.append(pred)
            targets.append(target)
            id_lists.append(_ids_to_numpy(cpg_ids).reshape(-1))
            self._cpg_seen += target.numel()
        loss = torch.stack(per_cell).mean()
        pd_loss, pd_n = self._pairdiff_loss(preds, targets, id_lists)
        self.log("train_loss_pairdiff", pd_loss.detach(), on_step=True, on_epoch=True)
        self._pd_sum = getattr(self, '_pd_sum', 0.0) + float(pd_loss.detach())   # mean since the last validation
        self._pd_n = getattr(self, '_pd_n', 0) + 1
        self.log("train_pairdiff_cpgs", float(pd_n), on_step=True, on_epoch=True)
        loss = loss + PAIRDIFF_WEIGHT * pd_loss
        self._batches_seen += 1
        with torch.no_grad():
            self._diag_losses = (loss.detach(), loss.detach())
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        """Three groups for the trainable parts, plus the prior's h on its own.

        CPG4_RESIDUAL=0, so the local path is frozen and gets no group; the released run has no TF
        branch, no mixture head, no trainable fc1 and no unfrozen base layer, so those groups never
        existed either. CPG4_LR_SCHED=const, so this returns a bare optimiser and the checkpoint
        holds no lr_scheduler -- the chain's cosine/step schedule went with it.
        """
        tower_w = [p for _, p in self.tower.named_parameters() if p.dim() > 1]
        tower_rest = [p for _, p in self.tower.named_parameters() if p.dim() <= 1]
        head = [p for m in self.new_modules()[1:] for p in m.parameters()]
        groups = [
            # the tower's conv / linear weights carry CPG4_WD_TOWER; its norms and biases the global decay
            {'params': tower_w, 'lr': LR_TOWER, 'weight_decay': WD_TOWER},
            {'params': tower_rest, 'lr': LR_TOWER},
            {'params': head, 'lr': LR_NEW},
            # the prior's miss term: its own group with NO weight decay, which would otherwise pull the
            # dial back to 0 whatever the data say. g is fixed at 1 (CPG4_PRIOR_FIXED) and in no group.
            {'params': [self.prior_miss], 'lr': PRIOR_LR, 'weight_decay': 0.0},
        ]
        return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)

    def validation_step(self, batch, batch_idx):
        region_seq, region_tf, local_seq, cpg_bin, target, seg_bin0, cpg_pos, _, cpg_ids = batch
        pred, logit_old, delta = self._forward_v4(region_seq, region_tf, local_seq, cpg_bin, seg_bin0, cpg_pos, cpg_ids=cpg_ids)
        loss = self._cpg_loss(pred, target)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_loss_cpg", loss, on_step=False, on_epoch=True)
        # the Roadmap prior is always on in this configuration
        self.log("val_prior_gate", self.prior_gate.detach(), on_step=False, on_epoch=True)
        self.log("val_prior_miss", self.prior_miss.detach(), on_step=False, on_epoch=True)
        out = {'loss': loss.detach(),
               'pred': pred.detach().float().cpu(),
               'target': target.detach().cpu(),
               'cg_count': self._cg_count(local_seq).detach().float().cpu()}
        if VAL_EXTRA:
            out['cpg_ids'] = _ids_to_numpy(cpg_ids).reshape(-1).copy()
            # dropped: CPG4_MEAN_HEAD
            # dropped: CPG4_TRACK_HEAD
        # dropped: the contrib_tower term split. It was guarded by `if logit_old is not None`, and
        # CPG4_RESIDUAL=0 makes logit_old always None -- which is why val_contrib_tower is blank in
        # the released run's log. _term_moments and contrib_ratios went with it.
        return out

    def validation_epoch_end(self, outputs):
        if outputs:
            if VAL_EXTRA and self._val_cls is not None and 'cpg_ids' in outputs[0]:
                self._val_extra_metrics(outputs)
        if (VAL_VAR_BATCHES > 0 and getattr(self, '_var_mask', None) is not None
                and not getattr(self.trainer, 'running_sanity_check', False)):
            self._run_var_pass()
        # is the TF path alive? (2026-10-07: sizes were only visible afterwards, in the checkpoints)
        t = self.tower
        if getattr(t, 'film_tf', None) is not None:
            self.log("val_tf_film_norm", t.film_tf[-1].weight.detach().float().norm().cpu())
        if getattr(t, 'tf_attn', None) is not None:
            self.log("val_tf_attn_norm", t.tf_attn.out.weight.detach().float().norm().cpu())
        if getattr(self, 'tf_attn_local', None) is not None:
            self.log("val_tf_attn_norm", self.tf_attn_local.out.weight.detach().float().norm().cpu())
        # dropped: CPG4_TFDIFF
        if getattr(self, '_pd_n', 0):
            self.log("val_train_pairdiff_mean", torch.tensor(self._pd_sum / self._pd_n))
            self._pd_sum, self._pd_n = 0.0, 0
        return super().validation_epoch_end(outputs)

    def _val_extra_metrics(self, outputs):
        """r_between and sparse-stratum metrics from predictions that are already computed (no extra forward)."""
        pred = torch.cat([o['pred'] for o in outputs]).double()
        target = torch.cat([o['target'] for o in outputs]).double()
        ids = np.concatenate([o['cpg_ids'] for o in outputs])
        keep = torch.isfinite(pred) & torch.isfinite(target)
        if not bool(keep.any()):
            return
        pred, target, ids = pred[keep], target[keep], ids[keep.numpy()]

        # ---- per-CpG means across the samples that scored the same CpG -> the benchmark's r_between
        uniq, inv = np.unique(ids, return_inverse=True)
        n = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        mp = np.bincount(inv, weights=pred.numpy(), minlength=len(uniq)) / np.maximum(n, 1)
        my = np.bincount(inv, weights=target.numpy(), minlength=len(uniq)) / np.maximum(n, 1)
        enough = n >= VAL_MIN_SAMPLES
        self.log("val_rbetween_n", torch.tensor(float(enough.sum())))
        if int(enough.sum()) > 2:
            self.log("val_rbetween", torch.tensor(self._pearson(torch.from_numpy(mp[enough]),
                                                                torch.from_numpy(my[enough]))))
        # P: the shrinkage metric. r cannot see under-dispersion -- a perfectly ranked but half-spread
        # prediction scores r = 1.0. This ratio is the quantity where we sit at 0.43 and MELODY at 0.96, and
        # it costs nothing here because the per-CpG means are already computed.
        if int(enough.sum()) > 2:
            sy = float(np.std(my[enough]))
            self.log("val_sd_ratio", torch.tensor(float(np.std(mp[enough])) / (sy + 1e-9)))
        cls_u = self._val_cls[uniq].astype(np.int64)
        sp_u = np.isin(cls_u, SPARSE_CELLS) & enough
        self.log("val_rbetween_sparse_n", torch.tensor(float(sp_u.sum())))
        if int(sp_u.sum()) > 2:
            sy = float(np.std(my[sp_u]))
            self.log("val_sd_ratio_sparse", torch.tensor(float(np.std(mp[sp_u])) / (sy + 1e-9)))
        if int(sp_u.sum()) > 2:
            self.log("val_rbetween_sparse", torch.tensor(self._pearson(torch.from_numpy(mp[sp_u]),
                                                                       torch.from_numpy(my[sp_u]))))

        # ---- CPG4_MEAN_HEAD: the aux head's OWN r_between. This is the experiment's decisive number --
        # a head trained directly on the across-sample mean, scored on the ranking of across-sample means.
        # dropped: CPG4_MEAN_HEAD
        # dropped: CPG4_TRACK_HEAD
        # ---- tissue specificity (CPG4_VAL_VAR_MASK section): across-sample deviations at the same CpG
        self._within_metrics(pred.numpy(), target.numpy(), ids, inv, n, "val_")
        if self._var_mask is not None:
            vm = self._var_mask[ids]
            if vm.any():
                u2, inv2 = np.unique(ids[vm], return_inverse=True)
                n2 = np.bincount(inv2, minlength=len(u2)).astype(np.float64)
                self._within_metrics(pred.numpy()[vm], target.numpy()[vm], ids[vm], inv2, n2, "val_var_")

        # ---- pooled (sample, CpG) metrics restricted to the sparse strata
        sp = torch.from_numpy(np.isin(self._val_cls[ids].astype(np.int64), SPARSE_CELLS))
        self.log("val_sparse_n", torch.tensor(float(sp.sum())))
        self.log("val_sparse_n_low", torch.tensor(float((target[sp] < 0.3).sum())))
        if int(sp.sum()) > 2:
            self._lowmeth_metrics("val_sparse_", pred[sp].float(), target[sp].float())
            self.log("val_sparse_pearson", torch.tensor(self._pearson(pred[sp], target[sp])))

    def _within_metrics(self, p, y, ids, inv, n, prefix):
        """Across-sample deviations at the same CpG: d_p = p_s - mean_s p, d_y = y_s - mean_s y, over CpGs scored in
        >= 2 samples. Locus level cancels, so these only see what differs BETWEEN samples (tissue specificity)."""
        mp = np.bincount(inv, weights=p, minlength=len(n)) / np.maximum(n, 1)
        my = np.bincount(inv, weights=y, minlength=len(n)) / np.maximum(n, 1)
        use = n[inv] >= 2
        self.log(prefix + "within_n_cpg", torch.tensor(float((n >= 2).sum())))
        if int(use.sum()) < 3:
            return
        dp, dy = (p - mp[inv])[use], (y - my[inv])[use]
        self.log(prefix + "within_mse", torch.tensor(float(np.mean((dp - dy) ** 2))))
        sy = float(np.std(dy))
        self.log(prefix + "within_sd_ratio", torch.tensor(float(np.std(dp)) / (sy + 1e-9)))
        if sy > 1e-9 and float(np.std(dp)) > 1e-9:
            self.log(prefix + "rwithin", torch.tensor(float(np.corrcoef(dp, dy)[0, 1])))

    def _run_var_pass(self):
        """CPG4_VAL_VAR_BATCHES: the tissue-variable validation pass (see the switch block)."""
        if getattr(self, '_var_loader', None) is None:
            sampler = VarKeySampler(self.dataset, self._var_mask, val_cls=getattr(self, '_val_cls', None),
                                    cpg_ids=self.val_cpg_cross, cellline_ids=self.val_cells,
                                    neighbor_bins=VAL_NEIGHBOR_BINS_V4, max_cpgs_per_batch=VAL_MAX_CPGS_V4,
                                    shuffle=False, max_batches=VAL_VAR_BATCHES, seed=VAL_SEED)
            scored = np.concatenate([sampler._key_cpgs_for(j) for j in set(int(v) % sampler.n_keys for v in sampler._fixed)])
            print('v4: tissue-variable validation pass -- %d keys (of %s with a masked CpG in their own bin), %s CpGs '
                  'scored, %s of them masked, %d (key, cell) batches'
                  % (sampler.keys_used, f'{sampler._n_masked_keys:,}', f'{len(scored):,}',
                     f'{int(self._var_mask[scored].sum()):,}', sampler._n_batches))
            kwargs = {'prefetch_factor': PREFETCH_FACTOR} if NUM_WORKERS > 0 else {}
            self._var_loader = DataLoader(self.dataset, sampler=sampler, batch_size=None, collate_fn=identity_collate,
                                          num_workers=NUM_WORKERS, pin_memory=True, **kwargs)
        dev = self.device

        def predict():
            preds, targets, idl = [], [], []
            with torch.no_grad():
                for batch in self._var_loader:
                    region_seq, region_tf, local_seq, cpg_bin, y, seg_bin0, cpg_pos, _, ids = batch
                    pred, _, _ = self._forward_v4(region_seq.to(dev), region_tf.to(dev), local_seq.to(dev),
                                                  cpg_bin.to(dev), seg_bin0, cpg_pos.to(dev), cpg_ids=ids)
                    preds.append(pred.float().cpu()); targets.append(y.float().cpu())
                    idl.append(_ids_to_numpy(ids).reshape(-1).copy())
            if not preds:
                return None
            p = torch.cat(preds).double().numpy(); y = torch.cat(targets).double().numpy(); ids = np.concatenate(idl)
            ok = np.isfinite(p) & np.isfinite(y)
            return p[ok], y[ok], ids[ok]

        def rwithin_masked(p, y, ids):
            vm = self._var_mask[ids]
            if not vm.any():
                return None
            p, y, ids = p[vm], y[vm], ids[vm]
            u, inv = np.unique(ids, return_inverse=True)
            n = np.bincount(inv, minlength=len(u)).astype(np.float64)
            use = n[inv] >= 2
            if int(use.sum()) < 3:
                return None
            dp = (p - (np.bincount(inv, weights=p, minlength=len(u)) / np.maximum(n, 1))[inv])[use]
            dy = (y - (np.bincount(inv, weights=y, minlength=len(u)) / np.maximum(n, 1))[inv])[use]
            if float(np.std(dp)) < 1e-9 or float(np.std(dy)) < 1e-9:
                return None
            return float(np.corrcoef(dp, dy)[0, 1])

        got = predict()
        if got is None:
            return
        p, y, ids = got
        # TF-off check: the same pass with every TF branch switched off. val_vp_tf_drop = tissue r with the TF path
        # minus without it; ~0 means the branch is not used, whatever its weight size.
        # dropped: the TF-off comparison (val_vp_tf_drop), which re-ran this pass with the tower's TF
        # branch disabled to show how much of the tissue signal came through it. The released model has
        # no TF branch at all -- no film_tf, no tf_attn, no tf_attn_local -- so it would have compared a
        # pass with itself. rwithin_masked is kept: _within_metrics below still uses it.
        self.log("val_vp_loss", torch.tensor(float(np.mean((p - y) ** 2))))
        u, inv = np.unique(ids, return_inverse=True)
        n = np.bincount(inv, minlength=len(u)).astype(np.float64)
        self._within_metrics(p, y, ids, inv, n, "val_vp_")
        vm = self._var_mask[ids]
        if vm.any():
            self.log("val_vp_var_loss", torch.tensor(float(np.mean((p[vm] - y[vm]) ** 2))))
            u2, inv2 = np.unique(ids[vm], return_inverse=True)
            n2 = np.bincount(inv2, minlength=len(u2)).astype(np.float64)
            self._within_metrics(p[vm], y[vm], ids[vm], inv2, n2, "val_vp_var_")

    def _run_inregion_control(self):
        """v3's control pass on the v4 batch, plus the low-methylation metrics on it."""
        if self._inregion_loader is None:
            self._inregion_loader = self._cpg_loader(
                self.val_cpg_inregion, self.val_cells,
                shuffle=False, max_batches=V3_VAL_MAX_BATCHES, seed=VAL_SEED,
            )
        sq_err, n, preds, targets, cgs = 0.0, 0, [], [], []
        dev = self.device
        with torch.no_grad():
            for batch in self._inregion_loader:
                region_seq, region_tf, local_seq, cpg_bin, y, seg_bin0, cpg_pos, _, ids = batch
                pred, _, _ = self._forward_v4(region_seq.to(dev), region_tf.to(dev), local_seq.to(dev),
                                              cpg_bin.to(dev), seg_bin0, cpg_pos.to(dev), cpg_ids=ids)
                y = y.to(dev)
                sq_err += float(((pred - y) ** 2).sum())
                n += y.numel()
                preds.append(pred.float().cpu())
                targets.append(y.cpu())
                # local_seq is still the HOST tensor: line above passes `local_seq.to(dev)` as an argument and
                # never rebinds the name, so this count stays on the CPU and matches preds/targets below. Do not
                # "tidy" that call into `local_seq = local_seq.to(dev)` -- cg would then be a CUDA tensor and the
                # mask on line `pred[m]` would index host tensors with a device mask.
                cgs.append(self._cg_count(local_seq).float())
        if n == 0:
            return None
        pred, target, cg = torch.cat(preds), torch.cat(targets), torch.cat(cgs)
        self._lowmeth_metrics("val_inreg_", pred, target)
        m = cg <= LOWDENS_MAX_CG
        self.log("val_inreg_lowdens_n", torch.tensor(float(m.sum())))
        self.log("val_inreg_lowdens_n_low", torch.tensor(float((target[m] < 0.3).sum())))
        if int(m.sum()) > 2:
            self._lowmeth_metrics("val_inreg_lowdens_", pred[m], target[m])
            self.log("val_inreg_lowdens_pearson", torch.tensor(self._pearson(pred[m], target[m])))
        return sq_err / n, self._pearson(pred, target)

    def _cpg_loader(self, cpg_ids, cell_ids, shuffle, max_batches=None, seed=None,
                    max_cpgs=VAL_MAX_CPGS_V4, neighbor_bins=VAL_NEIGHBOR_BINS_V4, dataset=None, stratified=False):
        dataset = self.dataset if dataset is None else dataset
        kw = dict(cpg_ids=cpg_ids, cellline_ids=cell_ids, neighbor_bins=neighbor_bins,
                  max_cpgs_per_batch=max_cpgs, shuffle=shuffle, max_batches=max_batches, seed=seed)
        if stratified and MULTICELL > 1:
            dataset = MultiCellView(dataset)
            km = self._pairdiff_mask.numpy() if (PAIRDIFF_KEYS and self._pairdiff_mask is not None) else None
            if PAIRDIFF_KEYS and km is None:
                raise RuntimeError('CPG4_PAIRDIFF_KEYS is on but no mask is loaded (setup reads CPG4_PAIRDIFF_MASK)')
            sampler = MultiCellKeySampler(dataset, MULTICELL, val_cls=getattr(self, '_val_cls', None), key_mask=km,
                                          **dict(kw, shuffle=False))
        elif VAL_ALLCELLS and not shuffle and max_batches is not None:
            # both validation loaders: cross-region and in-region
            sampler = AllCellsKeySampler(dataset, val_cls=getattr(self, '_val_cls', None), **kw)
        else:
            sampler = CrossRegionCpGBlockSampler(dataset, **kw)
        kwargs = {}
        if NUM_WORKERS > 0:
            kwargs['prefetch_factor'] = PREFETCH_FACTOR
            if PERSISTENT_WORKERS:
                kwargs['persistent_workers'] = True
        return DataLoader(dataset, sampler=sampler, batch_size=None, collate_fn=identity_collate,
                          num_workers=NUM_WORKERS, pin_memory=True, **kwargs)

    def train_dataloader(self):
        return self._cpg_loader(self.train_cpg, self.train_cells, shuffle=True, seed=None, stratified=True,
                                max_cpgs=TRAIN_MAX_CPGS, neighbor_bins=TRAIN_NEIGHBOR_BINS,
                                dataset=self.dataset_train)


    def val_dataloader(self):
        return self._cpg_loader(self.val_cpg_cross, self.val_cells,
                                shuffle=False, max_batches=V3_VAL_MAX_BATCHES, seed=VAL_SEED)

    @staticmethod
    def _cg_count(local_seq):
        """CpG dinucleotides in each (K, 4, L) one-hot window."""
        return (local_seq[:, _C, :-1] * local_seq[:, _G, 1:]).sum(dim=-1)

    def _lowmeth_metrics(self, prefix, pred, target):
        p, y = pred.double().numpy(), target.double().numpy()
        low, low03, high07 = y < 0.5, y < 0.3, y >= 0.7
        self.log(prefix + "auc_low", torch.tensor(auc_score(-p, low)))
        self.log(prefix + "recall_low",
                 torch.tensor(float((p[low03] < 0.5).mean()) if low03.any() else float('nan')))
        self.log(prefix + "falselow",
                 torch.tensor(float((p[high07] < 0.5).mean()) if high07.any() else float('nan')))
        self.log(prefix + "bias", torch.tensor(float((p - y).mean()) if p.size else float('nan')))

    def train(self, mode=True):
        """
        Put the module in train mode, but hold the frozen parts in eval.

        Overriding train() rather than calling .eval() once is required:
        Lightning calls model.train() at the start of every training epoch, and
        nn.Module.train() recurses into every child, so a one-off .eval() is
        undone on the next epoch.
        """
        super().train(mode)
        if mode and FREEZE_EVAL:
            self.base.eval()
            self.fc_epigenetic.eval()
            self.fc_bin_meth.eval()
        return self

    def _pool_windows(self, source, bin_start, bin_end, max_len):
        """
        Mean of source[bin_start[i]:bin_end[i]] per CpG, over a (L, D) tensor.

        Divides by max_len, not by each window's own length, because that is
        what pad_sequence(...).mean(dim=1) does in the original forward.
        """
        L = source.size(0)
        offs = torch.arange(max_len, device=source.device)
        idx = bin_start.unsqueeze(1) + offs.unsqueeze(0)          # (K, max_len)
        valid = idx < bin_end.unsqueeze(1)                        # (K, max_len)
        gathered = source[idx.clamp(max=L - 1)]                   # (K, max_len, D)
        gathered = gathered * valid.unsqueeze(-1).to(gathered.dtype)
        return gathered.sum(dim=1) / max_len

    @staticmethod
    def _cpg_loss(pred, target):
        return F.mse_loss(pred, target, reduction='sum') / (target.numel() + 1e-8)

    @staticmethod
    def _pearson(pred, target):
        """Pearson r over a whole validation pass; nan if either side is constant."""
        if pred.numel() < 2:
            return float('nan')
        pred = pred.double() - pred.double().mean()
        target = target.double() - target.double().mean()
        denom = pred.norm() * target.norm()
        if denom == 0:
            return float('nan')
        return float((pred * target).sum() / denom)


# The chain's class name, so existing entry points and the eval repo keep importing it.
ExtendedEpiGePT = EpiStrataCpG
