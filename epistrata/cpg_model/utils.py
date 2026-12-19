import torch
import os
from pyfasta import Fasta
import numpy as np
import pandas as pd
import time

acgt2num = {'A': 0,
            'C': 1,
            'G': 2,
            'T': 3}

def seq2mat(seq):
    seq = seq.upper()
    h = 4
    w = len(seq)
    mat = np.zeros((h, w), dtype=bool)  # True or false in mat
    for i in range(w):
        if seq[i] != 'N':
            mat[acgt2num[seq[i]], i] = 1.
    return mat

def get_genome(path=None):
    """The hg38 FASTA, opened on first use.

    This used to be a module-level `genome = Fasta('hg38.fa')`, which made importing utils fail
    unless hg38.fa happened to be in the working directory -- including for callers that only
    wanted seq2mat.  Set EPISTRATA_GENOME to point elsewhere.
    """
    global genome
    if genome is None:
        genome = Fasta(path or os.environ.get('EPISTRATA_GENOME', 'hg38.fa'))
    return genome


genome = None

def model_predict(model,seq_embeds,tf_feature, local_seq_embeds, cpg_bin_idx):
    seq_embeds = torch.from_numpy(seq_embeds)
    tf_feature = np.pad(tf_feature,((0, 0), (0, 1)),'constant',constant_values = (0,0))
    tf_feature = np.expand_dims(tf_feature,axis=0)
    tf_feature = torch.from_numpy(tf_feature)
    seq_embeds = seq_embeds.type(torch.FloatTensor)
    tf_feature = tf_feature.type(torch.FloatTensor)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seq_embeds = seq_embeds.to(device)
    tf_feature = tf_feature.to(device)
    local_seq_embeds = local_seq_embeds.to(device)
    cpg_bin_idx = cpg_bin_idx.to(device)
    pred_bin_epi, pred_bin_meth, pred_cpg_meth = model(seq_embeds,tf_feature, local_seq_embeds, cpg_bin_idx)
    pred_bin = torch.cat([pred_bin_epi, pred_bin_meth], dim=-1)  
    pred_bin = pred_bin.detach().cpu().numpy()
    pred_cpg_meth = pred_cpg_meth.detach().cpu().numpy()
    return pred_bin, pred_cpg_meth


def model_predict_embed(model,seq_embeds, local_seq_embeds, cpg_bin_idx):
    seq_embeds = seq_embeds.type(torch.FloatTensor)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    seq_embeds = seq_embeds.to(device)
    local_seq_embeds = local_seq_embeds.to(device)
    cpg_bin_idx = cpg_bin_idx.to(device)
    pred_bin_epi, pred_bin_meth, pred_cpg_meth = model(seq_embeds, local_seq_embeds, cpg_bin_idx)
    pred_bin = torch.cat([pred_bin_epi, pred_bin_meth], dim=-1)
    pred_bin = pred_bin.detach().cpu().numpy()
    pred_cpg_meth = pred_cpg_meth.detach().cpu().numpy()
    return pred_bin, pred_cpg_meth



def verify_loaded(model, ret_dict, path, expected_uninitialized=()):
    """Positive proof that the checkpoint actually landed in `model`.

    `load_state_dict(strict=False)` reports what did NOT match; it does not confirm
    what DID. This walks every tensor of the live model and asserts it is bit-identical
    to the checkpoint tensor of the same name, so a silently-unloaded (still randomly
    initialized) model raises instead of training from noise.

    Anything the checkpoint did not supply must be listed in `expected_uninitialized`.
    """
    model_sd = model.state_dict()
    verified, differed, uninitialized = 0, [], []
    for k, v_model in model_sd.items():
        if k not in ret_dict:
            uninitialized.append(k)
            continue
        v_ckpt = ret_dict[k]
        # The model may already be on GPU (e.g. a sub-module carried over from an
        # earlier load) while ret_dict is on CPU -- torch.equal needs one device.
        a, b = v_model.detach().cpu(), v_ckpt.detach().cpu()
        if a.shape != b.shape:
            differed.append('{} shape {} vs ckpt {}'.format(k, tuple(a.shape), tuple(b.shape)))
        elif torch.equal(a, b):
            verified += 1
        else:
            d = (a.float() - b.float()).abs().max().item()
            differed.append('{} max|delta|={:.3e}'.format(k, d))

    unexpected_uninit = [k for k in uninitialized if k not in expected_uninitialized]
    if differed or unexpected_uninit:
        raise RuntimeError(
            'Checkpoint {} did NOT load correctly into {}:\n\tTensors differing from ckpt: {}\n'
            '\tTensors left at __init__ values but not whitelisted: {}'.format(
                path, type(model).__name__, differed, unexpected_uninit))

    print('[load_weights] {} -> {}: VERIFIED {}/{} tensors bit-identical to checkpoint'.format(
        os.path.basename(path), type(model).__name__, verified, len(model_sd)))
    if uninitialized:
        print('[load_weights]   not in ckpt, kept __init__ values (whitelisted): {}'.format(uninitialized))
    ignored = [k for k in ret_dict if k not in model_sd]
    if ignored:
        print('[load_weights]   in ckpt but unused by this class (whitelisted): {}'.format(ignored))
    return verified


def load_weights(model,path,allow_missing=(),allow_unexpected=()):
    """Load a checkpoint's state_dict into `model`.

    Strict by default. `allow_missing` / `allow_unexpected` whitelist keys that are
    permitted to differ between the checkpoint and the class being loaded into --
    use them ONLY for non-parameter buffers that the forward pass never touches
    (e.g. loss-side EMA / weighting buffers that changed between model variants).
    Whitelisted missing keys keep whatever __init__ set them to. Any key outside the
    whitelist still raises, so a genuine architecture mismatch is never silenced.
    """
    map_location = 'cuda:0' if torch.cuda.is_available() else torch.device('cpu')
    # weights_only is ONLY supported for newer torch versions (e.g., >=2)
    # ret_dict = torch.load('pretrainModel/model.ckpt',map_location=map_location, weights_only=False)['state_dict']
    # ret_dict = torch.load('pretrainModel/model.ckpt',map_location=map_location)['state_dict']
    ret_dict = torch.load(path,map_location="cpu")['state_dict']
    # del ret_dict['encoder.embeddings.position_ids']
    if not allow_missing and not allow_unexpected:
        model.load_state_dict(ret_dict)
    else:
        missing, unexpected = model.load_state_dict(ret_dict, strict=False)
        bad_missing = [k for k in missing if k not in allow_missing]
        bad_unexpected = [k for k in unexpected if k not in allow_unexpected]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                'Error(s) in loading state_dict for {}:\n\tMissing key(s): {}\n\tUnexpected key(s): {}'.format(
                    type(model).__name__, bad_missing, bad_unexpected))
        verify_loaded(model, ret_dict, path, expected_uninitialized=allow_missing)
    model = model.eval()
    model = model.cuda() if torch.cuda.is_available() else model.to(torch.device("cpu"))
    return model

def get_motif_score(tf_list, motif2tf, isContain, region_file, motifscan_file, save = True):
    """parse the motifscan results by homer tool.
    Args:
        region_file: path to bed file that was used for motif scanning
        motifscan_file: path to the motifscan file from Homer tool
    """
    regions = ['_'.join(item.split('\t')[:4]) for item in open(region_file).readlines()]
    motifscore = np.empty((len(regions), len(tf_list)), dtype = 'float32')
    count = 0
    f_motifscan = open(motifscan_file,'r')
    #skip header
    line = f_motifscan.readline()
    print(line)
    line = f_motifscan.readline()
    print(line)
    while line != '':
        motif = line.split('\t')[3]
        if isContain[motif]:
            region_id = line.split('\t')[0]
            score = float(line.split('\t')[-1].rstrip())
            for tf in motif2tf[motif]:
                previous = motifscore[int(region_id)-1][tf_list.index(tf)]
                motifscore[int(region_id)-1][tf_list.index(tf)] = max(score, previous)
        line = f_motifscan.readline()
        count += 1
    f_motifscan.close()
    np.save('motifscore.npy', motifscore)
