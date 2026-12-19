"""
Dataset side of the EpiStrata CpG model.

Flattened on 2026-12-18 from the three-file chain

    dataset_crossregion.py       the held-out-chromosome split and the block sampler
    dataset_crossregion_fast.py  FastGenomicData: one batch per (cell line, region) block
    dataset_crossregion_v4.py    FastGenomicDataV4: the tower's segment and dense supervision

each of which wrapped the one below. GenomicData itself stays in dataset.py: it is the shared
loader for the 470 GB of per-donor stores and the 3M-row CpG table, and the bin-level base model
reads it too.

THE THREE LAYERS, which are still three classes because each wraps the last by adopting its
__dict__ rather than re-reading anything -- the memmaps, the methylation matrix and the CpG index
are shared, never copied:

    GenomicData          per-CpG __getitem__ (dataset.py)
      -> FastGenomicData   get_block(): one call per BATCH. Every CpG in a batch shares one cell
                           line and one 128 kb region, so the region sequence and the TF features
                           are built once instead of ~7.4 times. Numerically identical to the
                           per-CpG path, including the lossy float16 round trip in the TF features,
                           which is kept deliberately: changing it would change the model's input.
      -> FastGenomicDataV4 appends what the tower needs: seg_bin0, cpg_pos, is_sampled, cpg_ids,
                           and on the training view the dense extras.

WHAT A BATCH IS
CrossRegionCpGBlockSampler yields one batch per (cell line, region, +-neighbor_bins) block. A NaN
in the methylation matrix is missing coverage, not a zero, and those (cell line, CpG) pairs are
dropped HERE rather than masked in the loss -- per pair, so a site missing in one sample is still
trained on in the samples that have it.

DENSE SUPERVISION (the training view only)
Besides the sampler's CpGs, every other usable CpG of the same cell line and region within
+-(SEG_BINS/2 - dense_context_bins) bins of the centre is appended, so one tower forward is
supervised by every CpG it can already see. An extra must be in dense_allowed (the training ids, so
the in-region control CpGs never enter the loss), non-missing for this cell line, and not already
sampled. Validation and the in-region control use the dense=False view, so they score exactly the
CpGs the sampler chose.

DROPPED, each with the released run's setting that pins it
    tissue mixing        CPG_TISSUE_MIX unset (set_tissue_mix, _tissue_mix, tf_state_mixed) -- the
                         2026-12-07 leave-tissue-out arms, not the released model
    TF in the pad column CPG4_FILM_TF / CPG4_TF_ATTN / CPG4_TF_ATTN_LOCAL all unset, so no TF
                         expression rides in region_tf's padding column and the model's
                         TF_EXPR_IN_PAD path is dead with it
    the re-export shims  the chain's files re-imported each other's names so a caller could import
                         any one of them; with one module there is nothing to re-export

Verified against the released run's own log (see epistrata_cpg.py's header for the path): 248
samples x 8,339 regions, 3,234,793 CpGs, chr8 + chr18 held out = 642 regions, 86.99% of training
(cell line, CpG) pairs carrying a value.
"""

import copy

import numpy as np
import torch
from torch.utils.data import Sampler

from epistrata.cpg_model.dataset import GenomicData, acgt2num   # noqa: F401  (GenomicData re-exported)

# regions are 128 kb wide and the model emits one embedding per 128 bp bin
BINS_PER_REGION = 1000
BIN_BP = 128

# Chromosomes held out of training to form the cross-region validation set.
# chr8 + chr9 are the conventional Basenji/Enformer-style holdout; chr18 is added because it is the
# most CpG-poor autosome, so the holdout is not exclusively CpG-dense sequence.
# NOTE this default is NOT what the released run used: cross_region_split is always called with
# val_chroms=VAL_CHROMS from config_crossregion.py, which is ('chr8', 'chr18') -- 642 of 8,339
# regions. The default is kept because it documents the convention the split was designed around.
DEFAULT_VAL_CHROMS = ('chr8', 'chr9', 'chr18')


def region_chromosomes(dataset):
    """
    (region_chrom, cpg_chrom) for a GenomicData, computed once and cached on it.

    Lives here rather than in GenomicData.__init__ so model_hg38/dataset.py needs
    no edit. Chromosomes come from the cpg_table's own `region_coord` column, and
    are cross-checked against the region bin file.
    """
    cached = getattr(dataset, '_crossregion_chrom', None)
    if cached is not None:
        return cached

    region_chrom = np.array([r[0] for r in dataset.regions])
    cpg_chrom = dataset.cpg_table["region_coord"].astype(str).str.split(":").str[0].values.astype(str)

    if dataset.cpg_region.max() < len(region_chrom):
        n_bad = int((region_chrom[dataset.cpg_region] != cpg_chrom).sum())
        if n_bad:
            print("WARNING: %d CpGs whose region_idx chromosome disagrees with region_coord" % n_bad)
    else:
        print("WARNING: cpg_table region_idx exceeds the number of regions in the bin file")

    dataset._crossregion_chrom = (region_chrom, cpg_chrom)
    return dataset._crossregion_chrom

def valid_target_mask(dataset):
    """
    (n_celllines, n_cpg) bool array: True where that cell line has a methylation
    value for the CpG, False where the source table had no coverage and the
    matrix holds NaN.

    Masking is per (cell line, CpG), not per CpG: a site that is missing in one
    sample is still trained on in every sample that does have a value there.
    That matters at this scale -- the full 128 kb-bin table is 14% NaN, but only
    39% of CpGs are affected in at least one sample, so dropping whole CpGs
    would throw away far more data than dropping the missing pairs.

    Computed once and cached on the dataset, so the train / cross-region /
    in-region samplers share one copy (~74 MB for 24 x 3.07M).
    """
    cached = getattr(dataset, '_crossregion_valid', None)
    if cached is not None:
        return cached

    # dataset.__getitem__ reads meth[train_idx[cellline_idx], cpg_id], so the
    # mask has to be reordered the same way to be indexable by cellline position.
    meth = np.asarray(dataset.meth)[np.asarray(dataset.train_idx)]
    mask = np.isfinite(meth)
    dataset._crossregion_valid = mask
    return mask

def cross_region_split(
    dataset,
    mode='chromosome',
    val_chroms=DEFAULT_VAL_CHROMS,
    val_region_frac=0.10,
    seed=1234,
):
    """
    Split CpGs so that train and validation never share a 128 kb region.

    Args:
        dataset: a GenomicData instance
        mode: 'chromosome' holds out every region on `val_chroms`;
              'region' holds out a random `val_region_frac` of regions.
        val_chroms: chromosomes to hold out when mode == 'chromosome'
        val_region_frac: fraction of regions to hold out when mode == 'region'
        seed: RNG seed for mode == 'region'

    Returns:
        dict with 'train_cpg' / 'val_cpg' (rows of dataset.cpg_table),
        'val_regions' (region indices held out) and 'val_chroms'.
    """
    region_chrom, _ = region_chromosomes(dataset)
    n_regions = len(dataset.regions)

    if mode == 'chromosome':
        val_chroms = tuple(val_chroms)
        val_region_mask = np.isin(region_chrom, val_chroms)
        if not val_region_mask.any():
            raise ValueError("no region matches val_chroms=%s" % (val_chroms,))
    elif mode == 'region':
        rng = np.random.RandomState(seed)
        n_val = max(1, int(round(val_region_frac * n_regions)))
        val_region_mask = np.zeros(n_regions, dtype=bool)
        val_region_mask[rng.choice(n_regions, size=n_val, replace=False)] = True
        val_chroms = tuple(sorted(set(region_chrom[val_region_mask])))
    else:
        raise ValueError("mode must be 'chromosome' or 'region', got %r" % (mode,))

    is_val = val_region_mask[dataset.cpg_region]
    return {
        'train_cpg': np.nonzero(~is_val)[0].astype(np.int64),
        'val_cpg': np.nonzero(is_val)[0].astype(np.int64),
        'val_regions': np.nonzero(val_region_mask)[0].astype(np.int64),
        'val_chroms': val_chroms,
    }

def holdout_fraction(cpg_ids, frac=0.01, seed=1234):
    """
    Randomly split `cpg_ids` into (kept, held_out).

    Used to carve a *locally leaky* control set out of the training regions: the
    held-out CpGs keep their neighbours in the training set, so their loss is
    directly comparable with the cross-region validation loss. A large gap
    between the two is the signature of a CpG head that has learnt local context
    rather than transferable sequence rules.
    """
    cpg_ids = np.asarray(cpg_ids, dtype=np.int64)
    rng = np.random.RandomState(seed)
    n_held = min(len(cpg_ids), max(1, int(round(frac * len(cpg_ids)))))
    perm = rng.permutation(len(cpg_ids))
    held = np.sort(cpg_ids[perm[:n_held]])
    kept = np.sort(cpg_ids[perm[n_held:]])
    return kept, held

class CrossRegionCpGBlockSampler(Sampler):
    """
    CpG-aware block sampler driven by explicit id sets.

    Unlike model_hg38.dataset.CpGBlockSampler, which takes a torch Subset, this
    one takes ``cpg_ids`` (rows of ``dataset.cpg_table``) and ``cellline_ids``
    (positions into ``dataset.celllines``) and yields *global* indices into the
    full GenomicData. That matters at this scale: a Subset over 1.1M CpGs x 340
    cell lines would need a 380M-entry python index just to describe the split.

    One batch is every selected CpG of one cell line falling in
    ``[center_bin - neighbor_bins, center_bin + neighbor_bins]`` of one region,
    capped at ``max_cpgs_per_batch`` -- the same batch shape the original sampler
    produces, so the model's forward pass is unchanged.

    ``max_batches`` caps an epoch at a *fixed, seed-determined* sample of batches.
    Validation must use it: it keeps the validation set identical between passes
    and between runs, which ``shuffle=True`` plus Trainer(limit_val_batches=...)
    does not -- that combination scores a different random slice every time and
    makes val_loss too noisy to early-stop on.

    ``seed=None`` gives a fresh random stream each time the sampler is iterated;
    use it for training, where a fixed seed would make every restarted round
    replay the same batches.

    ``skip_nan_targets`` drops (cell line, CpG) pairs whose methylation value is
    missing, so a NaN target never reaches the loss. Filtering here rather than
    masking in the loss keeps the loss a plain mean over real observations and
    keeps every batch a full ``max_cpgs_per_batch`` of usable CpGs. Batches that
    end up empty are skipped; for ``max_batches`` (validation) the sampler draws
    until it has that many *non-empty* batches, so the validation set keeps its
    nominal size. Without ``max_batches`` (training) ``__len__`` is the unfiltered
    batch count and therefore an over-estimate -- harmless, since training is
    step-capped and the epoch is never finished.
    """

    def __init__(
        self,
        dataset,
        cpg_ids=None,
        cellline_ids=None,
        neighbor_bins=2,
        max_cpgs_per_batch=256,
        shuffle=True,
        max_batches=None,
        seed=None,
        skip_nan_targets=True,
    ):
        if isinstance(dataset, torch.utils.data.Subset):
            raise TypeError("expects the full GenomicData, not a Subset")

        self.neighbor_bins = int(neighbor_bins)
        self.max_cpgs = int(max_cpgs_per_batch)
        self.shuffle = bool(shuffle)
        self.seed = seed

        self.dataset = dataset
        self.valid = valid_target_mask(dataset) if skip_nan_targets else None
        self.n_cpg = dataset.n_cpg
        self.n_celllines = dataset.n_celllines

        cpg_ids = (np.arange(self.n_cpg) if cpg_ids is None
                   else np.asarray(cpg_ids, dtype=np.int64))
        self.cells = (np.arange(self.n_celllines) if cellline_ids is None
                      else np.asarray(cellline_ids, dtype=np.int64))
        if len(cpg_ids) == 0 or len(self.cells) == 0:
            raise ValueError("got an empty cpg_ids or cellline_ids")

        # Group the selected CpGs by (region, bin). The grouping is identical for
        # every cell line, so it is built once and reused instead of materialising
        # the cell-line cross product.
        flat = (dataset.cpg_region[cpg_ids].astype(np.int64) * BINS_PER_REGION
                + dataset.cpg_bin[cpg_ids].astype(np.int64))
        order = np.argsort(flat, kind='stable')
        self._cpg_sorted = cpg_ids[order]
        flat_sorted = flat[order]
        self._group_keys, starts = np.unique(flat_sorted, return_index=True)
        self._group_starts = starts.astype(np.int64)
        self._group_ends = np.append(self._group_starts[1:], len(flat_sorted))

        self.n_keys = len(self._group_keys)
        self.n_cells = len(self.cells)
        total = self.n_keys * self.n_cells

        if max_batches is None:
            self._fixed = None
            self._n_batches = total
        else:
            self._fixed = self._sample_without_replacement(int(max_batches), total, self.seed)
            self._n_batches = len(self._fixed)

    def _sample_without_replacement(self, k, total, seed):
        """
        k distinct ids from [0, total) that each yield a non-empty batch, without
        building a length-`total` permutation.
        """
        if k >= total:
            ids = np.arange(total, dtype=np.int64)
            if self.valid is None:
                return ids
            return np.array([v for v in ids if len(self._cpgs_for(int(v))[1])],
                            dtype=np.int64)

        rng = np.random.RandomState(seed)
        picked, seen = [], set()
        # An all-missing batch is drawn ~11% of the time on the full table, so
        # k/(1-p) draws suffice; the cap only stops us spinning if a split has
        # almost no usable pairs left.
        attempts, max_attempts = 0, max(50 * k, 1000)
        while len(picked) < k and attempts < max_attempts:
            for x in rng.randint(0, total, size=2 * (k - len(picked)) + 16):
                attempts += 1
                x = int(x)
                if x in seen:
                    continue
                seen.add(x)
                if self.valid is not None and not len(self._cpgs_for(x)[1]):
                    continue
                picked.append(x)
                if len(picked) == k:
                    break
        if len(picked) < k:
            print("WARNING: only %d of the %d requested batches have a non-missing "
                  "target; the validation set is that much smaller" % (len(picked), k))
        return np.array(picked, dtype=np.int64)

    def _cpgs_for(self, virtual_id):
        """virtual_id -> (cellline, CpG ids with a methylation value for it)."""
        cellline = int(self.cells[virtual_id // self.n_keys])
        j = int(virtual_id % self.n_keys)
        center = int(self._group_keys[j])
        center_bin = center % BINS_PER_REGION

        parts = []
        for d in range(-self.neighbor_bins, self.neighbor_bins + 1):
            b = center_bin + d
            if b < 0 or b >= BINS_PER_REGION:
                continue  # a neighbor bin never spills into the adjacent region
            if d == 0:
                p = j
            else:
                p = int(np.searchsorted(self._group_keys, center + d))
                if p >= self.n_keys or self._group_keys[p] != center + d:
                    continue
            parts.append(self._cpg_sorted[self._group_starts[p]:self._group_ends[p]])

        if not parts:
            return cellline, self._cpg_sorted[:0]
        cpgs = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if self.valid is not None:
            # Drop only the pairs this cell line is missing: the same CpG stays in
            # the batch for every other cell line that has a value for it. Done
            # before the max_cpgs cap so a batch is not silently shrunk by NaNs.
            cpgs = cpgs[self.valid[cellline, cpgs]]
        return cellline, cpgs

    def _batch_for(self, virtual_id, rng):
        """virtual_id -> one batch of global GenomicData indices."""
        cellline, cpgs = self._cpgs_for(virtual_id)
        if len(cpgs) == 0:
            return None
        if len(cpgs) > self.max_cpgs:
            cpgs = rng.choice(cpgs, size=self.max_cpgs, replace=False)
        return (cellline * self.n_cpg + cpgs).tolist()

    def __iter__(self):
        seed = self.seed if self.seed is not None else np.random.randint(1 << 30)
        rng = np.random.RandomState(seed)

        if self._fixed is not None:
            virtual_ids = self._fixed
        elif self.shuffle:
            # An epoch here is ~77M batches and training is step-capped, so the
            # epoch is never finished; drawing batches at random (in chunks, to
            # keep the RNG cheap) mixes cell lines and regions without ever
            # materialising the batch list.
            def draw():
                remaining = self._n_batches
                while remaining > 0:
                    size = min(8192, remaining)
                    for v in rng.randint(0, self._n_batches, size=size):
                        yield int(v)
                    remaining -= size
            virtual_ids = draw()
        else:
            virtual_ids = range(self._n_batches)

        for v in virtual_ids:
            batch = self._batch_for(int(v), rng)
            if batch:
                yield batch

    def __len__(self):
        return self._n_batches


def _build_base_lut():
    """
    256-entry one-hot lookup table indexed by ASCII byte.

    Reproduces model_hg38.dataset.GenomicData.seq2mat exactly: that does
    seq.upper() and then skips 'N', so the upper and lower case of ACGT map to
    their channel and everything else -- N, n, and any other byte -- stays an
    all-zero column.
    """
    lut = np.zeros((256, 4), dtype=np.float32)
    for base, channel in acgt2num.items():
        lut[ord(base.upper()), channel] = 1.0
        lut[ord(base.lower()), channel] = 1.0
    return lut

_BASE_LUT = _build_base_lut()


def identity_collate(batch):
    """`get_block` already returns the finished batch; there is nothing to collate."""
    return batch

class FastGenomicData(GenomicData):
    """
    GenomicData that can serve a whole (cell line, region) block in one call.

    Built by wrapping an existing GenomicData rather than by re-reading
    anything: __init__ takes the loaded instance and adopts its arrays, so the
    memmaps, the methylation matrix and the CpG index are shared, not copied.
    """

    def __init__(self, base):
        # Deliberately does NOT call GenomicData.__init__ -- that would re-open
        # 470 GB of memmaps and re-parse the 3M-row CpG table for no reason.
        self.__dict__.update(base.__dict__)

        # get_tf_state did a pandas .loc label lookup per CpG. The row order of
        # pd_tf_gexp is what `celllines` was indexed out of, so position
        # train_idx[cell] is the same row -- asserted against the label lookup
        # once here rather than paid for on every item.
        if not self.pd_tf_gexp.index.is_unique:
            raise ValueError("pd_tf_gexp has duplicate cell-line labels; "
                             "the positional shortcut in _tf_state would be ambiguous")
        self._gexp = np.ascontiguousarray(self.pd_tf_gexp.values)
        for cell in range(self.n_celllines):
            row = np.asarray(self._gexp[self.train_idx[cell]], dtype=np.float64)
            ref = np.asarray(self.pd_tf_gexp.loc[str(self.celllines[cell])].values,
                             dtype=np.float64)
            # NaN-aware on purpose: this table carries NaNs (get_tf_state runs
            # nan_to_num right after), and a plain equality test would call
            # every NaN a mismatch.
            same = (row.shape == ref.shape
                    and bool(np.all((row == ref) | (np.isnan(row) & np.isnan(ref)))))
            if not same:
                bad = int(np.sum(~((row == ref) | (np.isnan(row) & np.isnan(ref)))))
                raise ValueError(
                    "positional TF-expression lookup disagrees with the label "
                    "lookup for cell line %d (%s): %d/%d values differ"
                    % (cell, self.celllines[cell], bad, row.size))

    # ------------------------------------------------------------------ pieces

    def seq2mat_fast(self, seq):
        """Vectorised replacement for seq2mat. Same (4, L) float32 array."""
        if isinstance(seq, np.ndarray):
            seq = seq.item()
        # 'replace' keeps the length exact if a non-ASCII byte ever appears; it
        # becomes '?', which the LUT maps to an all-zero column, the same way
        # the original treats anything that is not ACGT.
        codes = np.frombuffer(seq.encode('ascii', 'replace'), dtype=np.uint8)
        return np.ascontiguousarray(_BASE_LUT[codes].T)

    def tf_state_fast(self, region_idx, cellline_idx):
        """
        Same array as get_tf_state + the model's pad/float16 round-trip.

        Kept bit-for-bit compatible on purpose, including the lossy detour
        through float16 that the original __getitem__ does on the way to
        float32 -- changing it would change the model's input.
        """
        row = self.train_idx[cellline_idx]
        gexp = self._gexp[row]                      # (n_tf,) float64
        # np.tile'd a (1000, n_tf) copy of this before multiplying; broadcasting
        # gives the identical product without the 5.7 MB temporary.
        tf_bs = self.np_tf_bs[row, region_idx * 1000:(region_idx + 1) * 1000]
        feats = np.nan_to_num(tf_bs * gexp, nan=0.0).astype(np.float32)
        feats = np.pad(feats, ((0, 0), (0, 1)), 'constant', constant_values=(0, 0))
        return np.array(feats, dtype='float16')     # caller widens to float32

    # ------------------------------------------------------------------ blocks

    def get_block(self, indices):
        """
        Build one batch from a list of global indices.

        Every index must belong to the same cell line and the same region --
        which is exactly what CrossRegionCpGBlockSampler yields.

        Returns:
            region_seq  (1, 4, L)        one-hot region sequence
            region_tf   (1, 1000, n_tf+1) TF binding x expression
            local_seq   (K, 4, 256)      per-CpG windows
            cpg_bin     (K,)             per-CpG bin index, int64
            target      (K,)             per-CpG methylation
        """
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size == 0:
            raise ValueError("empty batch")

        cells = idx // self.n_cpg
        cpg_ids = idx % self.n_cpg
        if not np.all(cells == cells[0]):
            raise ValueError("block spans %d cell lines; the sampler must yield "
                             "one cell line per batch" % len(np.unique(cells)))
        regions = self.cpg_region[cpg_ids]
        if not np.all(regions == regions[0]):
            raise ValueError("block spans %d regions; the sampler must yield "
                             "one region per batch" % len(np.unique(regions)))

        cell = int(cells[0])
        region = int(regions[0])
        row = self.train_idx[cell]

        # ---- region level: built ONCE, not once per CpG ----
        region_onehot = self.seq2mat_fast(self.seq[row, region])   # (4, L)
        region_tf = self.tf_state_fast(region, cell)               # (1000, n_tf+1)

        # ---- per CpG ----
        seq_len = region_onehot.shape[1]
        pos = self.cpg_pos[cpg_ids].astype(np.int64)
        starts = np.maximum(0, pos - self.half_window)
        ends = np.minimum(seq_len, pos + self.half_window)
        # Zero-pad windows clipped by a region edge instead of refusing the batch.
        # An all-zero column is what an 'N' base already produces, so a truncated
        # flank reads as unknown sequence rather than as shifted sequence. At a
        # 256 bp window this affects ~0.2% of CpGs; at 1024 bp, ~0.8%.
        local = np.zeros((len(cpg_ids), region_onehot.shape[0], self.local_window),
                         dtype=region_onehot.dtype)
        for k, (st, en, centre) in enumerate(zip(starts, ends, pos)):
            off = self.half_window - (centre - st)   # 0 unless clipped on the left
            local[k, :, off:off + (en - st)] = region_onehot[:, st:en]
        bins = pos // 128
        target = np.asarray(self.meth[row, cpg_ids], dtype=np.float32)

        return (
            torch.from_numpy(region_onehot).unsqueeze(0),
            torch.from_numpy(region_tf).float().unsqueeze(0),
            torch.from_numpy(local),
            torch.from_numpy(bins),
            torch.from_numpy(target),
        )

    def __getitem__(self, index):
        """
        A list of indices means "one block"; a bare int falls back to the
        original per-CpG path, so anything still using this as a plain Dataset
        keeps working.
        """
        if isinstance(index, (list, tuple, np.ndarray, torch.Tensor)):
            return self.get_block(index)
        return super().__getitem__(index)


class FastGenomicDataV4(FastGenomicData):

    def __init__(self, base, seg_bins=72, dense=False, dense_allowed=None,
                 dense_context_bins=16, dense_max=96):
        # Deliberately does NOT call FastGenomicData.__init__ (see that class).
        self.__dict__.update(base.__dict__)
        if seg_bins % 2:
            raise ValueError("seg_bins must be even, got %d" % seg_bins)
        if not 0 <= dense_context_bins < seg_bins // 2:
            raise ValueError("dense_context_bins must be in [0, seg_bins/2), got %d" % dense_context_bins)
        self.seg_bins = int(seg_bins)
        self.dense = bool(dense)
        self.dense_context_bins = int(dense_context_bins)
        self.dense_max = int(dense_max)
        allowed = (np.ones(self.n_cpg, dtype=bool) if dense_allowed is None
                   else np.asarray(dense_allowed, dtype=bool))
        if allowed.shape != (self.n_cpg,):
            raise ValueError("dense_allowed must have shape (%d,), got %s" % (self.n_cpg, allowed.shape))
        self.dense_allowed = allowed
        self._valid = valid_target_mask(self)       # cached on the wrapped dataset already

        # CpGs sorted by (region, position), with per-region start offsets, so the CpGs
        # of one region inside a window are a searchsorted slice.
        order = np.lexsort((self.cpg_pos, self.cpg_region)).astype(np.int64)
        n_regions = int(self.cpg_region.max()) + 1
        self._order = order
        self._order_pos = self.cpg_pos[order].astype(np.int64)
        self._region_starts = np.searchsorted(self.cpg_region[order],
                                              np.arange(n_regions + 1)).astype(np.int64)

    def view(self, dense):
        """Shallow copy sharing every array, with its own `dense` flag."""
        v = copy.copy(self)
        v.dense = bool(dense)
        return v

    # ------------------------------------------------------------------ pieces

    def _local_windows(self, region_onehot, pos):
        """Per-CpG windows, exactly as FastGenomicData.get_block cuts them."""
        seq_len = region_onehot.shape[1]
        starts = np.maximum(0, pos - self.half_window)
        ends = np.minimum(seq_len, pos + self.half_window)
        local = np.zeros((len(pos), region_onehot.shape[0], self.local_window), dtype=region_onehot.dtype)
        for k, (st, en, centre) in enumerate(zip(starts, ends, pos)):
            off = self.half_window - (centre - st)
            local[k, :, off:off + (en - st)] = region_onehot[:, st:en]
        return local

    def dense_extras(self, cell, region, center_bin, sampled_ids):
        """cpg_table rows of the dense extras for one block (see the module docstring)."""
        half = self.seg_bins // 2 - self.dense_context_bins
        lo_bp = (center_bin - half) * BIN_BP
        hi_bp = (center_bin + half + 1) * BIN_BP
        s, e = self._region_starts[region], self._region_starts[region + 1]
        rpos = self._order_pos[s:e]
        cand = self._order[s + np.searchsorted(rpos, lo_bp, 'left'):s + np.searchsorted(rpos, hi_bp, 'left')]
        if cand.size == 0:
            return cand
        keep = self.dense_allowed[cand] & self._valid[cell, cand] & ~np.isin(cand, sampled_ids)
        cand = cand[keep]
        if cand.size > self.dense_max:
            dist = np.abs(self.cpg_pos[cand].astype(np.int64) // BIN_BP - center_bin)
            cand = cand[np.argsort(dist, kind='stable')[:self.dense_max]]
        return cand

    # Dropped with the flatten: the CPG_TISSUE_MIX blending path (set_tissue_mix, _tissue_mix,
    # tf_state_mixed). It belongs to the 2026-12-07 leave-tissue-out retraining arms, not to the
    # released model, whose run has CPG_TISSUE_MIX unset.

    # ------------------------------------------------------------------ blocks

    def get_block(self, indices):
        region_seq, region_tf, local, bins, target = super().get_block(indices)

        idx = np.asarray(indices, dtype=np.int64)
        cell = int(idx[0] // self.n_cpg)
        cpg_ids = idx % self.n_cpg
        region = int(self.cpg_region[cpg_ids[0]])
        pos = self.cpg_pos[cpg_ids].astype(np.int64)
        b = pos // BIN_BP
        center_bin = int((b.min() + b.max()) // 2)
        seg_bin0 = center_bin - self.seg_bins // 2

        ids = cpg_ids
        is_sampled = np.ones(len(cpg_ids), dtype=bool)
        if self.dense:
            extra = self.dense_extras(cell, region, center_bin, cpg_ids)
            if extra.size:
                epos = self.cpg_pos[extra].astype(np.int64)
                onehot = region_seq[0].numpy()
                row = self.train_idx[cell]
                local = torch.cat([local, torch.from_numpy(self._local_windows(onehot, epos))])
                bins = torch.cat([bins, torch.from_numpy(epos // BIN_BP)])
                target = torch.cat([target, torch.from_numpy(np.asarray(self.meth[row, extra], dtype=np.float32))])
                pos = np.concatenate([pos, epos])
                ids = np.concatenate([cpg_ids, extra])
                is_sampled = np.concatenate([is_sampled, np.zeros(extra.size, dtype=bool)])

        return (region_seq, region_tf, local, bins, target, int(seg_bin0),
                torch.from_numpy(pos), torch.from_numpy(is_sampled),
                torch.from_numpy(np.asarray(ids, dtype=np.int64)))

