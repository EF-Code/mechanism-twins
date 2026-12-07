"""Held-out tests of Fourier subspaces in learned modular-addition transformers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from transformer_transfer import D, TEST_MODULI, aligned_logit_fraction, train_target

ROOT_SEEDS = (503, 1201)
RANK = 4
RANDOM_POOL = 384
MATCHED = 16


def split_by_sum(sums, rng):
    fit, select, test = [], [], []
    for y in np.unique(sums):
        ids = rng.permutation(np.flatnonzero(sums == y))
        n = len(ids)
        a, b = 2*n//5, 3*n//5
        fit.extend(ids[:a])
        select.extend(ids[a:b])
        test.extend(ids[b:])
    return tuple(np.asarray(i) for i in (fit, select, test))


def trig(k, p, sums):
    theta = (2*np.pi*k/p) * sums
    return np.column_stack((np.cos(theta), np.sin(theta)))


def candidate(x, p, fit, select, label):
    # Fit harmonic effects from explicit labels. Select the two best terms
    # by reconstruction gain on the independent, unpatched selection set.
    yfit, ysel = x[fit], x[select]
    eff = [np.linalg.lstsq(trig(k,p,label[fit]), yfit, rcond=None)[0]
           for k in range(1, (p+1)//2)]
    gains = [float(np.mean(ysel**2) - np.mean((ysel-trig(k,p,label[select])@a)**2))
             for k,a in enumerate(eff, start=1)]
    selected = np.argsort(gains)[-RANK//2:][::-1]
    basis = np.linalg.qr(np.concatenate([eff[i].T for i in selected], axis=1))[0]
    return basis, [int(i+1) for i in selected], [gains[i] for i in selected]


def metric(logits, labels):
    correct = logits[np.arange(len(labels)), labels]
    alternative = logits.copy()
    alternative[np.arange(len(labels)),labels] = -np.inf
    return float(np.mean(np.argmax(logits,axis=1)==labels)), float(np.mean(correct-alternative.max(axis=1)))


def audit_stage(hidden, decode, sums, diffs, p, splits, donor_ids, rng):
    fit, select, test = splits
    mean = hidden[fit].mean(axis=0)
    center = hidden.astype(np.float64)-mean
    base = decode(hidden[test])
    base_acc, base_margin = metric(base,sums[test])
    donor_acc, _ = metric(base,sums[donor_ids])
    prior, keys, gains = candidate(center,p,fit,select,sums)
    difference, difference_keys, _ = candidate(center,p,fit,select,diffs)
    _, _, vh = np.linalg.svd(center[fit],full_matrices=False)
    pca=vh[:RANK].T
    matched_basis = []
    for _ in range(RANDOM_POOL):
        matched_basis.append(np.linalg.qr(rng.normal(size=(D,RANK)))[0])

    # Match rank and average fit-set ablation energy, never score on test
    # to select controls. Report achievable energy ratios explicitly.
    def energy(q):
        return float(np.mean(np.square(center[fit] @ q).sum(axis=1)))

    prior_energy = energy(prior)
    random_energies = [energy(q) for q in matched_basis]
    matched_idx = np.argsort(np.abs(np.log(np.array(random_energies)/prior_energy)))[:MATCHED]
    typical_idx = np.arange(MATCHED)

    def intervene(q,strength=1.0):
        u = strength*(center[test]@q)
        z = hidden[test] - u@q.T
        a,m = metric(decode(z),sums[test])
        delta=(hidden[donor_ids]-hidden[test])@q
        patched_logits=decode(hidden[test]+strength*(delta@q.T))
        donor_hit,_=metric(patched_logits,sums[donor_ids])
        recipient_hit,_=metric(patched_logits,sums[test])
        return {"ablate_accuracy":a, "ablate_accuracy_drop":base_acc-a,
                "ablate_margin_drop":base_margin-m, "swap_donor_hit":donor_hit,
                "swap_recipient_hit":recipient_hit, "fit_energy_ratio":strength**2*energy(q)/prior_energy, "strength":float(strength),
                "test_ablation_energy":float(np.mean(np.square(u).sum(axis=1)))}

    def summarize(indices):
        rows=[intervene(matched_basis[int(i)]) for i in indices]
        means={k:float(np.mean([x[k] for x in rows])) for k in rows[0]}
        return {"mean":means,"controls":rows}

    return {"baseline_accuracy":base_acc, "baseline_margin":base_margin, "baseline_donor_hit":donor_acc,
            "sum_frequencies":keys, "sum_validation_reconstruction_gains":gains,
            "difference_frequencies":difference_keys, "fourier_sum":intervene(prior),
            "fourier_difference":intervene(difference), "top_pca":intervene(pca),
            "top_pca_energy_equal":intervene(pca,min(1.0,(prior_energy/energy(pca))**0.5)),
            "fourier_sum_at_random_energy":intervene(prior,min(1.0,(float(np.mean(np.array(random_energies)[typical_idx]))/prior_energy)**0.5)),
            "random_rank_matched":summarize(typical_idx), "random_energy_nearest":summarize(matched_idx)}


def audit_target(p, seed, root):
    model, pre, sums, logits, steps=train_target(p,seed)
    rng=np.random.default_rng(seed+440000)
    pieces=split_by_sum(sums,rng)
    all_test=pieces[2]
    donors=np.array([rng.choice(all_test[sums[all_test]!=sums[i]]) for i in all_test])
    operands=np.indices((p,p)).reshape(2,-1)
    diffs=(operands[0]-operands[1])%p

    @torch.no_grad()
    def as_pre(h):
        return model.decode(torch.as_tensor(h,dtype=torch.float32)).numpy()

    @torch.no_grad()
    def as_post(h):
        return model.readout(torch.as_tensor(h,dtype=torch.float32)).numpy()

    with torch.no_grad():
        ht=torch.as_tensor(pre,dtype=torch.float32)
        post=(ht+model.ff(model.ln2(ht))).numpy()

    assert np.allclose(as_pre(pre),as_post(post),atol=1e-5)
    out={}
    for name,x,dec in (("post_attention",pre,as_pre),("pre_readout",post,as_post)):
        out[name]=audit_stage(x,dec,sums,diffs,p,pieces,donors,rng)
    return {"root_seed":root,"target_seed":seed,"modulus":p,"training_steps":steps,
            "full_grid_accuracy":float(np.mean(logits.argmax(axis=1)==sums)),
            "aligned_logit_fraction":aligned_logit_fraction(logits,sums),
            "split_counts":list(map(len,pieces)),"stages":out}


def run(root):
    ts=[]
    for j,p in enumerate(TEST_MODULI):
        for i in range(3):
            n=root+30000+100*j+i
            print("Target",p,n,flush=True)
            ts.append(audit_target(p,n,root))
    return {"protocol":"fourier-subspace-interventions-v0.5","root_seed":root,
            "rank":RANK,"random_pool":RANDOM_POOL,"matched_controls":MATCHED,"targets":ts}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=ROOT_SEEDS,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    r=run(args.seed)
    f=Path(__file__)
    r["runtime"]={"device":"cpu","numpy":np.__version__,"torch":str(torch.__version__),
                  "colab_runtime":"COLAB_RELEASE_TAG" in os.environ,
                  "hashes":{n:hashlib.sha256(f.with_name(n).read_bytes()).hexdigest()
                            for n in ("fourier_audit.py","transformer_transfer.py","calibration_sweep.py","blinded.py")}}
    args.output.write_text(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
