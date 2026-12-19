"""
EpiStrata base model: bin-level chromatin marks + methylation from personal sequence and TF
expression, starting at a public locus prior and learning tissue deviation on top of it.

This is the released model (RM6sub24, checkpoint epoch=05), as ONE class.  It replaces the
four-level chain that trained it -- ExtendedEpiGePT_DtmLayerFixedLoss -> ...LocusMean ->
...Roadmap -> ...RoadmapRank -- in which each level overrode a few methods of the one below.
Only the code that the released configuration actually executes is kept; see "Dropped" below.

THE MODEL

    pred_epi(s,b)  = fc_epigenetic(seq_embed)                       8 chromatin marks
    pred_meth(s,b) = sigmoid( logit(mu(b)) + raw(s,b) )             methylation
                     raw = fc_meth(seq_embed || pred_epi)

  seq_embed  relu(base.fc1(encoder(convmodule(seq) || tf)))  -- the EpiGePT backbone.
  mu(b)      per-bin Roadmap locus prior, supplied per batch by dataset_prior with
             prior_loo=False.  The Roadmap panel is EXTERNAL (its donors are unrelated to our
             samples), so the sample's own beta was never in mu and must not be subtracted.
  raw        the head's PRE-sigmoid output.  fc_meth's trailing Sigmoid is removed in __init__
             and its final Linear is zeroed by zero_head() after the warm start, so at step 0
             raw == 0 and pred == sigmoid(logit(mu)) == mu.  The model IS the prior at
             initialisation; everything it learns afterwards is an additive logit-space
             correction, i.e. the tissue-specific deviation.  on_train_start() verifies this on
             a real batch rather than inferring it from the weights.

  Where Roadmap has no prior (ok == 0) the offset is 0, so pred = sigmoid(raw) and the model
  predicts unaided (0.5 at step 0).  It is never fed a fabricated prior.

TWO TRAINING CHANGES THAT MATTER (both from the RM4 recipe)

  1. BATCH = ONE REGION x N SAMPLES (`_PairedBatches`).  A batch of independently drawn
     (region, sample) pairs almost never holds two samples of the same bin, so nothing in the
     objective asks the model to DISCRIMINATE between tissues at a locus -- which is exactly
     what the benchmark metric (per-CpG AUC across samples) measures.  The region split is
     untouched: batches are built from the training indices only.
  2. PAIRWISE RANKING LOSS on top of the masked MSE.  Within each bin, predictions and targets
     are centred across the samples present, and every pair whose true deviation differs by at
     least rank_margin contributes softplus(-sign(dt) * dp / rank_tau).  A smooth surrogate for
     that AUC, and scale-free: getting the ORDER right costs nothing even when the magnitudes
     are too small, which they are (spread ~0.3).

  RM6sub24 additionally draws a fresh random SAMPLES_PER_REGION_PASS=24 of the 248 samples of
  every region each pass (a full 248-sample pass takes ~22 h), and validates on a fixed 2
  samples per tissue via VAL_SAMPLES_PER_TISSUE.

HISTORY: THE RM1 DOUBLE-SIGMOID BUG (version_601, fixed 2026-09-22).  forward() used to call
LocusMean.forward, which applies sigmoid() itself whenever fc_meth does not end in a Sigmoid --
and this model strips that Sigmoid.  RM1 therefore trained pred = sigmoid(logit(mu) +
sigmoid(raw)): step 0 was sigmoid(logit(mu)+0.5) rather than mu, the reachable range was
[mu, sigmoid(logit(mu)+1)] so it could never predict BELOW the prior, and bins without a prior
were confined to [0.5, 0.731].  The old guard only checked that the Linear was zero, which it
was.  Flattening removes the trap at the source: there is now a single forward().

TRIPWIRE.  The buffer _roadmap_offset_mode (= 2.0, "fixed") is saved in every checkpoint.  A
scorer that builds a prior-less model and asserts "no unexpected keys" therefore FAILS on an
EpiStrata checkpoint instead of silently scoring sigmoid(raw) as a beta -- which is what
happened to RM1v2 (r2op -33.8).

LOGGED.  val_meth_r2 and per-marker val_epi_r2_mNN; val_meth_r2_prior (the step-0 predictor
alone) and val_meth_gain = val_meth_r2 - val_meth_r2_prior, THE NETWORK'S OWN SHARE; the same
two restricted to prior-covered bins (_cov); val_mu_ok_sup, the fraction of supervised bins
with a prior; val_pair_acc, the within-bin pair ordering accuracy == the per-CpG AUC, computed
during training; val_backbone_drift from the warm start.

DROPPED relative to the four-class chain (none of it ran in the released model; the launcher
loop__L248X_RM6recipe_sub24.sh pins every one of these):
  * meth_loss families mae | huber | bce          (METH_LOSS=mse)
  * the 'ordinal' methylation head and n_buckets  (METH_HEAD_MODE=sigmoid)
  * locus_mix, the denoising target mu-blend      (LOCUS_MIX=0.0; 0 == no blend)
  * the L2-SP penalty                             (L2SP_LAMBDA=0.0).  set_l2sp_reference() is
    KEPT: the trainer calls it and val_backbone_drift reports drift from that anchor even
    though nothing penalises it.
  * lr_conv > 0, which pulls base.convmodule into its own optimiser group  (LR_CONV=0)
  * legacy_double_sigmoid, the RM1 reproduction   (LEGACY_DOUBLE_SIGMOID=0)
  * prior_offset=False, i.e. the model without the Roadmap offset  (PRIOR_OFFSET=1)
  * OVERFIT_N_REGIONS, a diagnostic that trains and validates on the same few regions
  * SAMPLES_PER_TISSUE_PASS, superseded here by SAMPLES_PER_REGION_PASS
  * get_seq_embed() and _masked_mse(), which nothing called
Also dropped: LocusMean's monkey-patch of the parent module's GenomicData.  setup() now builds
the prior-carrying dataset (dataset_prior.GenomicData) directly, which is what loaded at
runtime all along.  The constant-valued logs train_locus_mix and train_loss_l2sp are gone.

CHECKPOINT COMPATIBILITY.  state_dict keys follow submodule attribute names (base,
fc_epigenetic, fc_meth) and the epi_w / _roadmap_offset_mode buffers, all unchanged, so the
released checkpoint loads into this class as it did into the chain.  The saved
hyper_parameters dict no longer carries l2sp_lambda or meth_loss; construct the model
explicitly (as the trainer does) rather than via load_from_checkpoint's hparams.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, Subset
from torch.utils.data.dataloader import default_collate
import pytorch_lightning as pl

from epistrata.base_model.config import *
from epistrata.base_model.dataset_prior import GenomicData as PriorGenomicData

torch.backends.cudnn.deterministic = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPS = 1e-4
MODE_FIXED = 2.0          # _roadmap_offset_mode: sigmoid(logit(mu) + raw). 1.0 was RM1's bug.


def _cell_tissue(ds):
    """-> list, tissue of each cell index of ds.celllines, from the sample table (columns
    zhou_alias, tissue) named by TISSUE_ANNOT, else ANCHOR_ANNOT, else L248X_ANCHOR_ANNOT."""
    import os
    path = (os.environ.get('TISSUE_ANNOT') or os.environ.get('ANCHOR_ANNOT')
            or os.environ.get('L248X_ANCHOR_ANNOT'))
    assert path and os.path.exists(path), \
        'per-tissue sampling needs TISSUE_ANNOT (sample table), got %r' % path
    rows = [l.rstrip('\n').split('\t') for l in open(path) if l.strip()]
    ci, ti = rows[0].index('zhou_alias'), rows[0].index('tissue')
    m = {r[ci]: r[ti] for r in rows[1:]}
    missing = [str(c) for c in ds.celllines if str(c) not in m]
    assert not missing, 'samples without a tissue in %s: %s' % (path, missing[:5])
    return [m[str(c)] for c in ds.celllines]


def _check_checksum(env_var, got, what):
    """Refuse a validation set that is not the released one.

    Both halves of the validation split write a checksum (see setup() and _fixed_val_cells).
    Until 2026-12-18 they only PRINTED it, so a drifted split was caught by reading a log, if at
    all. Set <env_var> to the expected value and a mismatch stops the run instead.

    Unset => no check, so an intentionally different split (a new seed, a new region file) runs
    without editing code. The released launcher sets both; see env_long248x.sh.
    """
    import os
    want = os.environ.get(env_var, '').strip()
    if not want:
        return
    if want != got:
        raise ValueError(
            '%s: %s checksum is %s but %s=%s.\n'
            'The validation set is NOT the one the released model used, so its metrics are not '
            'comparable. Causes: a different VAL_REGION_FILE or region seed (regions), or a '
            'changed sample table, tissue set or numpy RandomState (samples). Unset %s to run '
            'anyway.' % (env_var, what, got, env_var, want, env_var))
    print('[val-split] %s checksum %s matches %s' % (what, got, env_var))


def _fixed_val_cells(ds, cell_tissue, k, seed=4321):
    """-> set of cell indices: k samples of every tissue, drawn once with a fixed seed
    (identical across runs and passes).  Written to val_samples_per_tissue<k>.tsv."""
    import hashlib
    rng = np.random.RandomState(seed)
    keep = []
    for t in sorted(set(cell_tissue)):
        cells = [i for i, x in enumerate(cell_tissue) if x == t]
        keep += sorted(rng.choice(cells, min(k, len(cells)), replace=False).tolist())
    names = ['%s\t%s' % (cell_tissue[i], ds.celllines[i]) for i in keep]
    with open('val_samples_per_tissue%d.tsv' % k, 'w') as f:
        f.write('tissue\tsample\n' + '\n'.join(names) + '\n')
    checksum = hashlib.md5('\n'.join(names).encode()).hexdigest()[:12]
    print('[EpiStrata] fixed validation samples: %d (%d per tissue, %d tissues), checksum=%s '
          '-> val_samples_per_tissue%d.tsv'
          % (len(keep), k, len(set(cell_tissue)), checksum, k))
    # This is the half that can drift silently: the draw re-runs its RNG every run, so it only
    # reproduces if the sample table, the tissue set and RandomState are all unchanged too.
    _check_checksum('EXPECT_SAMPLE_CHECKSUM', checksum, 'validation-sample')
    return set(keep)


class _PairedBatches(Sampler):
    """Yields batches of dataset indices that share a region and differ by sample.
    Reshuffles every epoch.  Drops groups smaller than `min_n` -- a pair loss needs pairs.

    per_region > 0 (SAMPLES_PER_REGION_PASS): each pass uses a fresh random subset of
        per_region samples of every region instead of all of them.
    fixed: the same batches every pass (epoch-0 order), so passes compare like for like.
        Used for the validation subset.
    epoch_fn: -> the trainer's epoch, so a resumed run continues the shuffle sequence instead
        of replaying epoch 0's; equals the internal counter in a run that is not resumed.
    """

    def __init__(self, indices, n_cells, per_batch, min_n=4, seed=1234, per_region=0,
                 fixed=False, epoch_fn=None):
        self.n_cells, self.per_batch, self.min_n = n_cells, per_batch, min_n
        self.per_region, self.fixed = int(per_region), bool(fixed)
        self.by_region = {}
        for i in indices:
            self.by_region.setdefault(int(i) // n_cells, []).append(int(i))
        self.epoch = 0
        self.seed = seed
        self.epoch_fn = epoch_fn
        self._len = len(list(self._build(0)))

    def _build(self, epoch):
        rng = np.random.RandomState(self.seed + (0 if self.fixed else epoch))
        regs = list(self.by_region)
        rng.shuffle(regs)
        for r in regs:
            items = list(self.by_region[r])
            rng.shuffle(items)
            if self.per_region > 0:
                items = items[:self.per_region]
            for k in range(0, len(items), self.per_batch):
                b = items[k:k + self.per_batch]
                if len(b) >= self.min_n:
                    yield b

    def __iter__(self):
        if self.epoch_fn is not None:
            self.epoch = int(self.epoch_fn())
        for b in self._build(self.epoch):
            yield b
        self.epoch += 1

    def __len__(self):
        return self._len


class EpiStrataBase(pl.LightningModule):
    # Per-marker target variance on the long data (sampled, 200 regions x 24 cells).
    # Balances the 8 chromatin markers in the epi loss so the high-variance one does not
    # dominate the gradient.
    DEFAULT_EPI_MARKER_VAR = (0.1459, 1.7350, 0.3358, 0.1941, 0.2062, 0.2492, 0.2496, 0.1561)

    def __init__(self, pretrained_model, batch_size,
                 hidden_dim=8, fc_last_dim=128,
                 lambda_meth: float = 1.0, lambda_epi: float = 1.0,
                 lr_backbone: float = 2e-5, lr_epi_head: float = 1e-3,
                 lr_meth_head: float = 1e-4,
                 warmup_steps: int = 1000,
                 val_region_frac: float = 0.1, region_split_seed: int = 1234,
                 epi_normalize: bool = True, epi_marker_var=None,
                 meth_dropout: float = 0.0,
                 locus_dir: str = 'meth_prior', locus_loo: bool = False,
                 lambda_rank: float = 1.0, rank_tau: float = 0.05,
                 rank_margin: float = 0.05, samples_per_batch: int = 12):
        """
        Args:
            pretrained_model: pre-trained EpiGePT backbone (the `base`).
            lambda_meth / lambda_epi: fixed loss weights on the two raw masked-mean MSEs.
            lr_backbone / lr_epi_head / lr_meth_head: differential learning rates.
            warmup_steps: linear LR warmup, applied at the start of each round.
            val_region_frac / region_split_seed: the deterministic region-level split.  The
                seed MUST be identical across rounds so held-out regions are never trained on.
                VAL_REGION_FILE overrides the seeded draw with an explicit region list.
            locus_dir: directory of the Roadmap prior (sum.npy / cnt.npy).
            locus_loo: leave-one-out on the prior.  FALSE for EpiStrata: the Roadmap panel is
                external, so the sample's own beta was never added and subtracting it would
                corrupt mu and can drive the count to zero.
            lambda_rank / rank_tau / rank_margin: the pairwise ranking loss.
            samples_per_batch: samples of one region per batch (the pair loss needs >= 4).
        """
        super().__init__()
        self.batch_size = batch_size
        self.base = pretrained_model
        self.hidden_dim = hidden_dim
        self.fc_last_dim = fc_last_dim

        self.lambda_meth = float(lambda_meth)
        self.lambda_epi = float(lambda_epi)
        self.lr_backbone = float(lr_backbone)
        self.lr_epi_head = float(lr_epi_head)
        self.lr_meth_head = float(lr_meth_head)
        self.warmup_steps = int(warmup_steps)
        self.val_region_frac = float(val_region_frac)
        self.region_split_seed = int(region_split_seed)

        # Roadmap prior
        self.locus_dir = str(locus_dir)
        self.locus_loo = bool(locus_loo)
        self._cur_mu = None          # set per batch by _take_prior
        self._cur_ok = None
        self._last_pred = None       # detached, for the validation readouts
        self._last_pred_g = None     # graph-carrying, for the ranking loss
        self._head_zeroed = False

        # Ranking loss
        self.lambda_rank = float(lambda_rank)
        self.rank_tau = float(rank_tau)
        self.rank_margin = float(rank_margin)
        self.samples_per_batch = int(samples_per_batch)
        self._pair_ok = self._pair_n = None

        # L2-SP anchor: not penalised in the released model, but set_l2sp_reference() is called
        # by the trainer and val_backbone_drift measures drift from it.
        self._l2sp_ref = None

        # Chromatin head (8 markers).  The trained fc_epigenetic, NOT the pretrained base.fc2:
        # fc_epigenetic measured better on held-out regions.
        self.fc_epigenetic = nn.Sequential(
            nn.LayerNorm(fc_last_dim),
            nn.Linear(fc_last_dim, hidden_dim)
        )

        # Methylation head (seq_embed + predicted chromatin marks -> 1).  Built WITH the
        # trailing Sigmoid and stripped just below, so the state_dict layout and the module
        # indices of the released checkpoint are preserved exactly.
        self.fc_meth = nn.Sequential(
            nn.LayerNorm(fc_last_dim + hidden_dim),
            nn.Linear(fc_last_dim + hidden_dim, 1),
            nn.Sigmoid()
        )
        # Dropout on the meth-head INPUT.  nn.Dropout has no params -> no state_dict keys, so
        # older checkpoints still load.  Active only in train mode.
        self.meth_dropout = float(meth_dropout)
        self.md = nn.Dropout(self.meth_dropout)

        # Per-marker weights for the epi loss: each marker's squared error divided by its
        # variance, renormalised to mean weight 1 so the loss scale stays comparable.
        self.epi_normalize = bool(epi_normalize)
        if self.epi_normalize:
            var = torch.tensor(
                epi_marker_var if epi_marker_var is not None else self.DEFAULT_EPI_MARKER_VAR,
                dtype=torch.float32)
            w = 1.0 / (var + 1e-8)
            w = w * (float(hidden_dim) / w.sum())
        else:
            w = torch.ones(hidden_dim, dtype=torch.float32)
        self.register_buffer('epi_w', w)

        # --- the prior offset: forward() needs the PRE-sigmoid value, so drop the Sigmoid ---
        self.fc_meth = nn.Sequential(*[m for m in self.fc_meth
                                       if not isinstance(m, nn.Sigmoid)])
        self.register_buffer("_roadmap_offset_mode", torch.tensor(MODE_FIXED))

        self.save_hyperparameters(
            'batch_size', 'hidden_dim', 'fc_last_dim',
            'lambda_meth', 'lambda_epi',
            'lr_backbone', 'lr_epi_head', 'lr_meth_head',
            'warmup_steps', 'val_region_frac', 'region_split_seed',
            'epi_normalize', 'meth_dropout',
            'locus_dir', 'locus_loo',
            'lambda_rank', 'rank_tau', 'rank_margin', 'samples_per_batch'
        )
        print("[EpiStrata] prior offset ON (sigmoid(logit(mu) + raw)); fc_meth trailing Sigmoid "
              "removed | lambda_rank=%g tau=%g margin=%g samples/batch=%d | locus_dir=%s loo=%s"
              % (self.lambda_rank, self.rank_tau, self.rank_margin, self.samples_per_batch,
                 self.locus_dir, self.locus_loo))

    # ------------------------------------------------------------------ forward
    def forward(self, batch_inputs_seq, batch_inputs_tf):
        """pred_meth = sigmoid(logit(mu) + raw), with the offset zeroed where no prior exists.

        _cur_mu / _cur_ok come from _take_prior() on the current batch.  A bare forward() with
        no prior supplied (mu is None) falls back to the plain head, sigmoid(raw)."""
        x = self.base.convmodule(batch_inputs_seq)
        x = x.transpose(1, 2)
        x = torch.cat([x, batch_inputs_tf], dim=2)
        x = self.base.encoder(inputs_embeds=x)
        seq_embed = F.relu(self.base.fc1(x[0]))           # [B, L, 128]
        pred_epi = self.fc_epigenetic(seq_embed)          # [B, L, 8]  (no activation)
        combined = torch.cat([seq_embed, pred_epi], dim=-1)
        combined = self.md(combined)                      # no-op in eval / p=0
        raw = self.fc_meth(combined)                      # [B, L, 1]  PRE-sigmoid

        mu, ok = self._cur_mu, self._cur_ok
        if mu is None:
            pred = torch.sigmoid(raw)
        else:
            mu = mu.to(raw.dtype).clamp(EPS, 1.0 - EPS)
            offset = torch.where(ok.to(raw.dtype) > 0.5, torch.log(mu / (1.0 - mu)),
                                 torch.zeros_like(mu))
            pred = torch.sigmoid(raw + offset)
        self._last_pred = pred.detach()
        self._last_pred_g = pred
        return pred_epi, pred

    def zero_head(self):
        """Called by the trainer AFTER loading a checkpoint -- a warm start would otherwise
        overwrite the zero-init.  Whether that actually makes step 0 == prior is checked on a
        real batch in on_train_start(), not assumed from the weights."""
        lin = [m for m in self.fc_meth if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self._head_zeroed = True
        print("[EpiStrata] fc_meth final Linear zeroed (prediction checked at train start)")

    def set_l2sp_reference(self):
        """Snapshot the current backbone weights as the drift anchor.  Call AFTER loading the
        round's checkpoint.  Nothing penalises drift in the released model; it is reported as
        val_backbone_drift."""
        self._l2sp_ref = {n: p.detach().clone() for n, p in self.base.named_parameters()}

    # ------------------------------------------------------------------ losses
    def _meth_loss(self, pred, target, mask):
        """Masked-mean MSE over supervised bins."""
        return (((pred - target) ** 2) * mask).sum() / (mask.sum() + 1e-8)

    def _epi_loss(self, pred, target, mask):
        """Per-marker masked MSE weighted by self.epi_w (variance-normalised), averaged over
        markers, so the high-variance marker no longer dominates."""
        diff2 = ((pred - target) ** 2) * mask                 # [B, L, 8]
        se = diff2.sum(dim=(0, 1))                             # [8]
        n = mask.sum(dim=(0, 1))                               # [8]
        per_marker_mse = se / (n + 1e-8)                       # [8]
        w = self.epi_w.to(per_marker_mse.device)
        return (w * per_marker_mse).sum() / (w.sum() + 1e-8)

    def _split(self, targets, targets_mask):
        target_epi = targets[..., :self.hidden_dim]
        target_meth = targets[..., self.hidden_dim:]
        mask_epi = targets_mask[..., :self.hidden_dim]
        mask_meth = targets_mask[..., self.hidden_dim:]
        return target_epi, target_meth, mask_epi, mask_meth

    def _pair_terms(self, pred, target, mask):
        """-> (softplus surrogate summed, correctly-ordered count, valid pair count).
        Centres within bin across the samples present, so locus level cancels exactly."""
        p, t, m = pred.squeeze(-1), target.squeeze(-1), (mask.squeeze(-1) > 0.5)
        if p.dim() != 2 or p.shape[0] < 2:
            z = torch.zeros((), device=pred.device)
            return z, z, z
        mf = m.to(p.dtype)
        c = mf.sum(0).clamp(min=1.0)
        pc = (p - (p * mf).sum(0) / c) * mf
        tc = (t - (t * mf).sum(0) / c) * mf
        dt = tc.unsqueeze(1) - tc.unsqueeze(0)                    # [B, B, L]
        dp = pc.unsqueeze(1) - pc.unsqueeze(0)
        valid = (m.unsqueeze(1) & m.unsqueeze(0)) & (dt.abs() >= self.rank_margin)
        vf = valid.to(p.dtype)
        sgn = torch.sign(dt)
        surro = (F.softplus(-sgn * dp / self.rank_tau) * vf).sum()
        # ties count 0.5, exactly as they do in the AUC this mirrors
        correct = ((((torch.sign(dp) == sgn).to(p.dtype))
                    + 0.5 * (dp == 0).to(p.dtype)) * vf).sum()
        return surro, correct, vf.sum()

    # ------------------------------------------------------------------ 5-tuple batches
    def _take_prior(self, batch):
        """dataset_prior yields (seq, tf, targets, mask, prior); split the prior off and keep
        it for forward()."""
        seq, tf, targets, mask, prior = batch
        self._cur_mu, self._cur_ok = prior[..., :1], prior[..., 1:2]
        return (seq, tf, targets, mask)

    # ------------------------------------------------------------------ training
    def training_step(self, batch, batch_idx):
        batch_inputs_seq, batch_inputs_tf, targets, targets_mask = self._take_prior(batch)
        target_epi, target_meth, mask_epi, mask_meth = self._split(targets, targets_mask)
        pred_epi, pred_meth = self.forward(batch_inputs_seq, batch_inputs_tf)

        loss_meth = self._meth_loss(pred_meth, target_meth, mask_meth)
        loss_epi = self._epi_loss(pred_epi, target_epi, mask_epi)
        loss = self.lambda_meth * loss_meth + self.lambda_epi * loss_epi

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_loss_meth", loss_meth, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_loss_epi", loss_epi, on_step=True, on_epoch=True, prog_bar=True)
        # weighted contributions (the ACTUAL emphasis the optimizer sees)
        self.log("train_loss_meth_w", self.lambda_meth * loss_meth, on_step=True, on_epoch=True)
        self.log("train_loss_epi_w", self.lambda_epi * loss_epi, on_step=True, on_epoch=True)
        # fraction of bins where the Roadmap prior is defined
        self.log("train_mu_ok", self._cur_ok.mean(), on_step=False, on_epoch=True)

        if self.lambda_rank <= 0:
            return loss
        surro, correct, n = self._pair_terms(self._last_pred_g, target_meth, mask_meth)
        rank = surro / n.clamp(min=1.0)
        self.log("train_loss_rank", rank, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_pair_acc", correct / n.clamp(min=1.0), on_step=False, on_epoch=True)
        self.log("train_pair_n", n, on_step=False, on_epoch=True)
        return loss + self.lambda_rank * rank

    # ------------------------------------------------------------------ step-0 guard
    def on_train_start(self):
        """Assert on the OUTPUT, not on the weights: one real validation item, zeroed head,
        pred must equal mu where the prior exists and 0.5 where it does not."""
        super().on_train_start()
        mode = float(self._roadmap_offset_mode)
        assert mode == MODE_FIXED, \
            "checkpoint offset mode %g != %g (fixed); an RM1-era checkpoint?" % (mode, MODE_FIXED)
        if not self._head_zeroed:
            print("[EpiStrata] head not zeroed this run (resume) -> step-0 check skipped")
            return
        batch = default_collate([self.dataset_val[0]])
        batch = [t.to(self.device) for t in batch]
        seq, tf, _, _ = self._take_prior(batch)
        was = self.training
        self.eval()
        with torch.no_grad():
            _, pred = self.forward(seq, tf)
        self.train(was)
        mu, ok = self._cur_mu.to(pred.dtype), self._cur_ok.to(pred.dtype) > 0.5
        want_p = torch.where(ok, mu.clamp(EPS, 1.0 - EPS), torch.full_like(mu, 0.5))
        err = float((pred - want_p).abs().max())
        msg = ("step-0 pred vs prior on a real batch: max|err| = %.2e over %d bins (%d with prior)"
               % (err, pred.numel(), int(ok.sum())))
        assert err < 1e-4, "[EpiStrata] STEP 0 != PRIOR -- " + msg
        print("[EpiStrata] VERIFIED " + msg)

    # --------------------------------------------------- validation + R^2 statistics
    def on_validation_epoch_start(self):
        H = self.hidden_dim
        dev = self.device
        # streaming sufficient statistics for R^2 (per epi marker + meth)
        self._epi_n = torch.zeros(H, device=dev)
        self._epi_sy = torch.zeros(H, device=dev)
        self._epi_sy2 = torch.zeros(H, device=dev)
        self._epi_sres2 = torch.zeros(H, device=dev)
        self._meth_n = torch.zeros(1, device=dev)
        self._meth_sy = torch.zeros(1, device=dev)
        self._meth_sy2 = torch.zeros(1, device=dev)
        self._meth_sres2 = torch.zeros(1, device=dev)
        self._meth_abs = torch.zeros(1, device=dev)
        # prior baseline: step-0 predictor over all masked bins, and over covered bins only
        z = lambda: torch.zeros(1, device=dev)
        self._rp_sres2 = z()
        self._rc_n, self._rc_sy, self._rc_sy2 = z(), z(), z()
        self._rc_sres2, self._rc_psres2 = z(), z()
        # within-bin pair ordering
        self._pair_ok = torch.zeros((), device=dev)
        self._pair_n = torch.zeros((), device=dev)

    def validation_step(self, batch, batch_idx):
        batch_inputs_seq, batch_inputs_tf, targets, targets_mask = self._take_prior(batch)
        target_epi, target_meth, mask_epi, mask_meth = self._split(targets, targets_mask)
        pred_epi, pred_meth = self.forward(batch_inputs_seq, batch_inputs_tf)

        loss_meth = self._meth_loss(pred_meth, target_meth, mask_meth)
        loss_epi = self._epi_loss(pred_epi, target_epi, mask_epi)
        loss = self.lambda_meth * loss_meth + self.lambda_epi * loss_epi

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_loss_meth", loss_meth, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_loss_epi", loss_epi, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_loss_meth_w", self.lambda_meth * loss_meth, on_step=False, on_epoch=True)
        self.log("val_loss_epi_w", self.lambda_epi * loss_epi, on_step=False, on_epoch=True)

        with torch.no_grad():
            me, ye, pe = mask_epi, target_epi, pred_epi
            self._epi_n += me.sum(dim=(0, 1))
            self._epi_sy += (ye * me).sum(dim=(0, 1))
            self._epi_sy2 += ((ye ** 2) * me).sum(dim=(0, 1))
            self._epi_sres2 += (((pe - ye) ** 2) * me).sum(dim=(0, 1))

            mm, ym, pm = mask_meth, target_meth, pred_meth
            self._meth_n += mm.sum()
            self._meth_sy += (ym * mm).sum()
            self._meth_sy2 += ((ym ** 2) * mm).sum()
            self._meth_sres2 += (((pm - ym) ** 2) * mm).sum()
            self._meth_abs += ((pm - ym).abs() * mm).sum()

            # the step-0 predictor: mu where the prior exists, 0.5 where it does not
            mu, ok = self._cur_mu.to(ym.dtype), (self._cur_ok > 0.5).to(ym.dtype)
            pp = torch.where(ok > 0.5, mu.clamp(EPS, 1.0 - EPS), torch.full_like(mu, 0.5))
            self._rp_sres2 += (((pp - ym) ** 2) * mm).sum()
            mc = mm * ok
            self._rc_n += mc.sum()
            self._rc_sy += (ym * mc).sum()
            self._rc_sy2 += ((ym ** 2) * mc).sum()
            self._rc_sres2 += (((pm - ym) ** 2) * mc).sum()
            self._rc_psres2 += (((pp - ym) ** 2) * mc).sum()

            _, correct, n = self._pair_terms(self._last_pred, ym, mm)
            self._pair_ok += correct
            self._pair_n += n
        return loss

    def validation_epoch_end(self, outputs):
        eps = 1e-8
        # epi per-marker R^2 = 1 - SS_res / SS_tot,  SS_tot = sum(y^2) - (sum y)^2 / n
        ss_tot_epi = self._epi_sy2 - (self._epi_sy ** 2) / (self._epi_n + eps)
        r2_epi = 1.0 - self._epi_sres2 / (ss_tot_epi + eps)
        valid = self._epi_n > 0          # only average markers that had data this epoch
        mean_epi_r2 = (r2_epi[valid].mean() if valid.any()
                       else torch.tensor(float('nan'), device=self.device))

        ss_tot_meth = self._meth_sy2 - (self._meth_sy ** 2) / (self._meth_n + eps)
        r2_meth = (1.0 - self._meth_sres2 / (ss_tot_meth + eps)).squeeze()
        meth_mae = (self._meth_abs / (self._meth_n + eps)).squeeze()
        meth_mse = (self._meth_sres2 / (self._meth_n + eps)).squeeze()

        self.log("val_epi_r2", mean_epi_r2, prog_bar=True)
        self.log("val_meth_r2", r2_meth, prog_bar=True)
        self.log("val_meth_mae", meth_mae, prog_bar=True)
        self.log("val_meth_mse", meth_mse, prog_bar=False)
        for i in range(self.hidden_dim):
            self.log("val_epi_r2_m%02d" % i, r2_epi[i], prog_bar=False)

        # the prior baseline and the network's own share
        r2p = 1.0 - self._rp_sres2 / (ss_tot_meth + eps)
        sstc = self._rc_sy2 - (self._rc_sy ** 2) / (self._rc_n + eps)
        r2c = 1.0 - self._rc_sres2 / (sstc + eps)
        r2pc = 1.0 - self._rc_psres2 / (sstc + eps)
        self.log("val_meth_r2_prior", r2p.squeeze())
        self.log("val_meth_gain", (r2_meth - r2p.squeeze()), prog_bar=True)
        self.log("val_meth_r2_cov", r2c.squeeze())
        self.log("val_meth_r2_prior_cov", r2pc.squeeze())
        self.log("val_meth_gain_cov", (r2c - r2pc).squeeze())
        self.log("val_mu_ok_sup", (self._rc_n / (self._meth_n + eps)).squeeze())

        # fraction of within-bin sample pairs ordered correctly == the per-CpG AUC.
        # 0.5 is chance; the Roadmap prior alone scores exactly 0.5.
        self.log("val_pair_acc", self._pair_ok / self._pair_n.clamp(min=1.0), prog_bar=True)
        self.log("val_pair_n", self._pair_n)

        # drift from the warm start, reported whether or not anything penalises it
        if self._l2sp_ref:
            with torch.no_grad():
                d = torch.zeros((), device=self.device)
                for n, p in self.base.named_parameters():
                    d = d + ((p.detach() - self._l2sp_ref[n].to(p.device)) ** 2).sum()
            self.log("val_backbone_drift", d)

    # ----------------------------------------------------------- optimizer + LR
    def configure_optimizers(self):
        optimizer = torch.optim.Adam([
            {'params': self.base.parameters(), 'lr': self.lr_backbone},
            {'params': self.fc_epigenetic.parameters(), 'lr': self.lr_epi_head},
            {'params': self.fc_meth.parameters(), 'lr': self.lr_meth_head},
        ])
        warmup = self.warmup_steps

        def lr_lambda(step):
            if warmup <= 0:
                return 1.0
            return min(1.0, float(step + 1) / float(warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step', 'frequency': 1},
        }

    # --------------------------------------------------------- data (region split)
    def setup(self, stage=None):
        """Deterministic region-level split: validation = unseen REGIONS x all cells, stable
        across rounds (fixed seed), so held-out regions are never trained on in a later round.

        The dataset is dataset_prior.GenomicData, which carries mu(b) on every batch.  (The
        chain reached it by monkey-patching the parent module's GenomicData; it is constructed
        directly here.)"""
        train_idx = np.load('EpiGePT/data/encode/train_test_cells.npy')
        # NOTE: valid_cells.npy (held-out CELLS) is intentionally NOT used; the internal
        # validation is a region-level split over the training cells.
        dataset = PriorGenomicData(train_idx, prior_path=self.locus_dir,
                                   prior_loo=self.locus_loo)

        n_cells = len(dataset.celllines)
        n_regions = len(dataset.region_idx_subset)

        # VAL_REGION_FILE=<tsv with a region_idx column>: hold out exactly those regions
        # instead of the seeded draw.  long248x uses it, so its held-out windows are the long
        # set's held-out windows (heldout_val_regions__long248.tsv).
        import os as _os_v
        vfile = _os_v.environ.get('VAL_REGION_FILE', '')
        if vfile:
            rows = [l.rstrip('\n').split('\t') for l in open(vfile)
                    if l.strip() and not l.startswith('#')]
            col = rows[0].index('region_idx')
            want = {int(r[col]) for r in rows[1:]}
            val_region_pos = {p for p, r in enumerate(dataset.region_idx_subset) if int(r) in want}
            assert len(val_region_pos) == len(want), \
                'VAL_REGION_FILE: %d of %d regions found' % (len(val_region_pos), len(want))
            n_val = len(val_region_pos)
            print('[val-split] VAL_REGION_FILE=%s: %d held-out regions' % (vfile, n_val))
        else:
            rng = np.random.RandomState(self.region_split_seed)
            perm = rng.permutation(n_regions)
            n_val = max(1, int(round(self.val_region_frac * n_regions)))
            val_region_pos = set(perm[:n_val].tolist())

        # dataset index = region_position * n_cells + cell_position (GenomicData.__getitem__)
        train_indices, val_indices = [], []
        for rp in range(n_regions):
            base = rp * n_cells
            if rp in val_region_pos:
                val_indices.extend(range(base, base + n_cells))
            else:
                train_indices.extend(range(base, base + n_cells))

        self.dataset_train = Subset(dataset, train_indices)
        self.dataset_val = Subset(dataset, val_indices)
        print("[EpiStrata] region-level split: %d train regions, %d val regions, %d cells "
              "| %d train pairs, %d val pairs"
              % (n_regions - n_val, n_val, n_cells, len(train_indices), len(val_indices)))

        # ---- AUDIT: persist the exact held-out val regions + print a checksum ----
        # The split is deterministic, so this checksum is identical across every run, round and
        # eval.  A DIFFERENT checksum in any run's log means the split shifted -> not comparable.
        import hashlib
        val_pos_sorted = sorted(val_region_pos)
        val_region_indices = [int(dataset.region_idx_subset[p]) for p in val_pos_sorted]
        checksum = hashlib.md5((",".join(map(str, val_region_indices))).encode()).hexdigest()[:12]
        out_path = "heldout_val_regions.seed%d_frac%.3f.tsv" % (self.region_split_seed,
                                                                self.val_region_frac)
        try:
            with open(out_path, "w") as fh:
                fh.write("# n_val_regions=%d seed=%d frac=%.3f checksum=%s\n"
                         % (len(val_region_indices), self.region_split_seed,
                            self.val_region_frac, checksum))
                fh.write("region_pos\tregion_idx\tchrom\tstart\tend\n")
                for p, ridx in zip(val_pos_sorted, val_region_indices):
                    chrom, start, end = (list(dataset.regions[ridx]) + ["", "", ""])[:3]
                    fh.write("%d\t%d\t%s\t%s\t%s\n" % (p, ridx, chrom, start, end))
        except Exception as e:
            print("[val-split] WARNING: could not write %s: %s" % (out_path, e))
        print("[val-split] held-out checksum=%s (identical across runs => same val set) -> %s"
              % (checksum, out_path))
        _check_checksum('EXPECT_VAL_CHECKSUM', checksum, 'held-out-region')

    # ------------------------------------------------------------------ paired loaders
    def _loader(self, subset, shuffle):
        ds, idx = subset.dataset, subset.indices
        n_cells = len(ds.celllines)
        import os as _os_s
        # training only: a fresh random subset of samples per region each pass
        per_region = int(_os_s.environ.get('SAMPLES_PER_REGION_PASS', '0')) if shuffle else 0
        # validation only: a fixed k samples of every tissue, the same every pass
        val_k = 0 if shuffle else int(_os_s.environ.get('VAL_SAMPLES_PER_TISSUE', '0'))
        if val_k > 0:
            keep = _fixed_val_cells(ds, _cell_tissue(ds), val_k)
            idx = [int(i) for i in idx if int(i) % n_cells in keep]
        bs = _PairedBatches(idx, n_cells, self.samples_per_batch,
                            seed=self.region_split_seed + (0 if shuffle else 7),
                            per_region=per_region, fixed=val_k > 0,
                            epoch_fn=(lambda: self.current_epoch) if shuffle else None)
        if per_region > 0:
            print('[EpiStrata] SAMPLES_PER_REGION_PASS=%d: each training pass uses %d random '
                  'samples of each region (%d batches)' % (per_region, per_region, len(bs)))
        if val_k > 0:
            print('[EpiStrata] VAL_SAMPLES_PER_TISSUE=%d: validation = %d held-out regions x %d '
                  'fixed samples = %d pairs, same batches every pass (%d batches)'
                  % (val_k, len(bs.by_region), len(keep), len(idx), len(bs)))
        # BASE_NUM_WORKERS (default 10, what the released run used): loader processes. 10 assumes a
        # node with at least that many cores free; lower it on a smaller node. The CpG model's
        # equivalent is CPG_NUM_WORKERS. batch_sampler, not sampler+batch_size: the batches are
        # already formed (one region x N samples) and PyTorch must not regroup them.
        return DataLoader(ds, batch_sampler=bs,
                          num_workers=int(_os_s.environ.get('BASE_NUM_WORKERS', '10')))

    def train_dataloader(self):
        return self._loader(self.dataset_train, True)

    def val_dataloader(self):
        return self._loader(self.dataset_val, False)


# The chain's class was named ExtendedEpiGePT at every level; keep the name importable so
# existing loaders and scorers do not have to change.
ExtendedEpiGePT = EpiStrataBase
