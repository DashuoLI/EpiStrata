# Cross-region validation settings for the CpG module.
#
# Re-exports model_hg38/config.py unchanged and only ADDS the holdout knobs, so
# the original config stays the single source of truth for model hyperparameters
# and nothing here can drift away from it.

from epistrata.cpg_model.config import *  # noqa: F401,F403

# ---------------------------------------------------------------------------
# Cross-region validation (CpG module)
#
# The CpG head only sees a 256 bp local window plus a few 128 bp bins, so a
# random CpG-level split leaks: held-out CpGs sit next to training CpGs in the
# same region. These settings hold out whole genomic regions instead.
# ---------------------------------------------------------------------------
# Sizing note: these numbers are for the FULL 128 kb-bin table currently in
# EpiGePT/data/encode (== EpiGePT/data/encode_long) --
#
#   3,067,492 CpGs over 10,126 regions of 128 kb, 24 samples,
#   3.8 CpGs per occupied 128 bp bin, 758,094 occupied bins in the training pool.
#
# They were previously tuned for EpiGePT/data/encode_small, the eQTL-proximal
# subset (25,531 CpGs, 391 CpG-bearing regions, 306 of 487 samples used for
# training, ~1.2 CpGs per bin). If you point `encode` back at that subset, or at
# any other table, re-derive everything below -- the two differ by 120x in CpG
# count and by 13x in samples.
#
# Missing values: 14.3% of (sample, CpG) pairs in the current table are NaN
# (no WGBS coverage), spread evenly over every sample and chromosome.
# CrossRegionCpGBlockSampler drops those pairs per (sample, CpG) when it builds a
# batch, so they never reach the loss and a site missing in one sample is still
# trained on in the samples that do have it. See model_hg38/dataset_crossregion.py.

VAL_SPLIT_MODE = 'chromosome'                    # 'chromosome' or 'region'
VAL_CHROMS = ('chr8', 'chr18')           # 781/10,126 regions, 209,624 CpGs = 6.83%
VAL_REGION_FRAC = 0.10                           # used when mode == 'region'
VAL_SEED = 1234

# Cell lines used for validation: a fixed subsample of the *training* cell lines,
# so genomic position is the only thing that shifts between train and validation.
# This table has only 24 samples, fewer than the 32 asked for here, so the
# subsample is a no-op and validation runs on all 24 -- which is the intent
# anyway. The knob only starts biting on a table with more samples than this
# (encode_small had 306), where scoring every one of them would be too slow.
VAL_CELL_SUBSAMPLE = 32

# Fixed number of batches per validation pass, for both validation sets.
# A batch is one (sample, region, +-1 bin) block, which averages ~7.4 CpGs after
# missing pairs are dropped, so 1000 batches is ~7.4k scored CpGs per set.
# Cost is one region forward per CpG, not per batch: the two sets together are
# ~15k region forwards against the ~150k the 20,000 training steps between
# validations cost, i.e. ~10% overhead.
VAL_MAX_BATCHES = 1000

# Fraction of the training regions' CpGs held out as the locally-leaky control
# set. 0.10 of the 2,857,868 training CpGs is 285,787, against 209,624 in the
# cross-region set. The two pools no longer need to be size-matched by hand the
# way they did on the small table: both passes are capped at VAL_MAX_BATCHES, so
# both losses are averaged over the same ~7.4k CpGs and are directly comparable.
# Set to 0 to skip the control set entirely.
INREGION_VAL_FRAC = 0.10
