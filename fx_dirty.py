#!/usr/bin/env python3
"""
Transforme une boucle : vitesse divisee (facon disque, la hauteur baisse avec),
effet crush (bit-crusher + reduction de frequence d'echantillonnage) et effet
"beat dirty" (saturation asymetrique, bande passante resserree, souffle, craquements,
compression). Traitement en boucle (3 copies, on garde celle du milieu) : pas de raccord.

Usage : python3 fx_dirty.py entree.wav sortie.wav [--speed 0.5] [--bits 8] [--crush-sr 11025]
"""
import argparse

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import build_track as bt

SR = bt.SR


def crush(y, bits=8, target_sr=11025, mix=0.7):
    """Bit-crusher : quantification + echantillonneur-bloqueur (aliasing volontaire)."""
    pk = np.abs(y).max() + 1e-9
    x = y / pk
    hold = max(1, int(round(SR / target_sr)))
    idx = (np.arange(x.shape[1]) // hold) * hold
    x = x[:, idx]
    q = 2 ** (bits - 1)
    x = np.round(x * q) / q
    return ((1 - mix) * y / pk + mix * x) * pk


def dirty(y, drive=4.0, seed=5, noise=1.0):
    """Saturation asymetrique (harmoniques paires), mediums mis en avant, souffle + craquements."""
    pk = np.abs(y).max() + 1e-9
    x = y / pk
    if drive > 0:
        x = np.tanh(drive * (x + 0.15)) - np.tanh(drive * 0.15)
        x = x / (np.abs(x).max() + 1e-9)
    x = bt.filt(bt.filt(x, "high", 70, order=2), "low", 6500, order=2)
    sos_mid = bt.filt  # (alias pour lisibilite)
    x = x + 0.25 * sos_mid(x, "band", [700, 2500], order=2)  # medium "sale"
    rng = np.random.default_rng(seed)
    n = x.shape[1]
    hiss = bt.filt(rng.standard_normal((2, n)), "band", [1500, 7000], order=2) * 0.012 * noise
    pops = np.zeros((2, n))
    k = rng.random(n) < 6 / SR
    pops[:, k] = rng.standard_normal((2, k.sum())) * 0.35 * noise
    pops = bt.filt(pops, "high", 1500, order=2)
    x = x + hiss + pops
    # compression simple (enveloppe lissee) pour le cote "ecrase"
    env = np.abs(x).max(0)
    from scipy.signal import lfilter
    kk = np.exp(-1 / (0.05 * SR))
    env = lfilter([1 - kk], [1, -kk], env)
    thr = 0.25
    g = np.where(env > thr, (thr + (env - thr) / 3.5) / (env + 1e-9), 1.0)
    return x * g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--crush-sr", type=int, default=11025)
    ap.add_argument("--crush-mix", type=float, default=0.7)
    ap.add_argument("--drive", type=float, default=4.0)
    ap.add_argument("--noise", type=float, default=1.0, help="souffle + craquements (0 = aucun)")
    a = ap.parse_args()

    y, sr = sf.read(a.inp, dtype="float32", always_2d=True)
    assert sr == SR
    y = y.T
    # vitesse / hauteur (varispeed) : 0.5 -> 2 fois plus long, une octave plus bas
    up, down = {0.5: (2, 1), 0.25: (4, 1)}.get(a.speed, (int(round(1 / a.speed * 100)), 100))
    y = resample_poly(y, up, down, axis=-1).astype(np.float32)
    n = y.shape[1]
    t3 = np.tile(y, (1, 3))
    t3 = crush(t3, a.bits, a.crush_sr, a.crush_mix)
    t3 = dirty(t3, a.drive, noise=a.noise)
    out = t3[:, n: 2 * n]
    out = bt.filt(out, "high", 35, order=2)
    out = out * (10 ** (-1 / 20) / (np.abs(out).max() + 1e-9))
    sf.write(a.out, out.T, SR, subtype="PCM_16")
    print(f"{a.out} : {n / SR:.3f} s")


if __name__ == "__main__":
    main()
