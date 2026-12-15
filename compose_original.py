#!/usr/bin/env python3
"""
Morceau original a 105 BPM : toute la partie musicale (accords, melodies, synthes)
est composee et synthetisee ici. Seule la batterie vient d'un sample (Iced Tea),
re-decoupee a la double-croche sur la grille 105 BPM, avec la basse sub du projet.

Tonalite : Fa mineur.
  Couplets : Fm9 | Dbmaj9 | Bbm9 | C7(b9)
  Refrains : Dbmaj9 | Eb(add9) | Cm7 | Fm9
  Pont     : Bbm9 | Bbm9 | Gbmaj7 | C7(b9)

Instruments (tous synthetises) :
  keys  : piano electrique FM (type Rhodes), tremolo stereo, couleur bande
  pad   : nappe de dents-de-scie desaccordees (anti-aliasing polyBLEP), filtree
  lead  : synthe mono saw+carre, portamento, vibrato, echo croche pointee
  pluck : arpege de notes pincees (additif a decroissance par harmonique)
  vox   : "choeurs" synthetiques (formants voyelles ah / ou)
  fx    : craquements de vinyle

Usage : python3 compose_original.py samples/ out105/ [--bpm 105]
"""
import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

import build_track as bt

SR = bt.SR

# ----------------------------------------------------------------------------- harmonie
CH = {  # voicings (MIDI) - fondamentale jouee par le sub
    "Fm9": [53, 56, 60, 63, 67],
    "Dbmaj9": [49, 56, 60, 63, 65],
    "Bbm9": [46, 53, 56, 60, 61],
    "C7b9": [48, 52, 55, 58, 61],
    "Ebadd9": [51, 55, 58, 65, 67],
    "Cm7": [48, 55, 58, 63, 67],
    "Gbmaj7": [54, 58, 61, 65, 68],
}
ROOT = {"Fm9": 5, "Dbmaj9": 1, "Bbm9": 10, "C7b9": 0, "Ebadd9": 3, "Cm7": 0, "Gbmaj7": 6}
VERSE = ["Fm9", "Dbmaj9", "Bbm9", "C7b9"]
HOOK = ["Dbmaj9", "Ebadd9", "Cm7", "Fm9"]
BRIDGE = ["Bbm9", "Bbm9", "Gbmaj7", "C7b9"]

# Clins d'oeil (boucles deja calees a 115 BPM dans out/_cache, debut en s sur cette grille)
#   (etiquette, dossier cache, debut, mesures, section, mesure de depart, effet)
NODS = [
    # (etiquette, dossier cache, debut (s, grille 115), mesures source, section, mesure de depart,
    #  mesures jouees (boucle), effet, niveau dB RMS)
    ("STILLDRE", "Still_D.R.E._no_vocals_split_by_lalalai_1.", 0.033, 4, "intro", 4, 4, "lofi", -25),
    ("STILLDRE", "Still_D.R.E._no_vocals_split_by_lalalai_1.", 0.033, 4, "couplet1", 0, 24, "lofi", -17),
    ("CREAM", "C.R.E.A.M.", 50.678, 4, "refrain1", 0, 12, "warm", -16),
    ("WORST", "worst_comes_to_worst", (0.72, 27.85), 2, "couplet2", 0, 24, "warm", -17),  # 2 phrases alternees (0:00,9 et 0:34,8 de l'original)
    ("CREAM", "C.R.E.A.M.", 50.678, 4, "refrain2", 0, 12, "warm", -16),
    ("SHOOKONES", "shook_ones", 7.187, 4, "pont", 0, 4, "radio", -25),
    ("STILLDRE", "Still_D.R.E._no_vocals_split_by_lalalai_1.", 0.033, 4, "couplet3", 0, 16, "lofi", -18),
    ("CREAM", "C.R.E.A.M.", 50.678, 4, "refrain3", 0, 12, "warm", -16),
    ("STILLDRE", "Still_D.R.E._no_vocals_split_by_lalalai_1.", 0.033, 4, "outro", 0, 4, "lofi", -25),
]

# Coupures rythmiques (section, mesure, temps de debut, nb de temps, elements coupes)
#   kick = graves de la batterie + basse sub, snare = caisse claire, hat = charleston,
#   stop = tout (batterie + basse) -> effet de reprise sur le temps suivant
CUTS = [
    ("couplet1", 7, 2, 2, "stop"),
    ("couplet1", 11, 0, 8, "hat"),
    ("couplet1", 15, 0, 4, "snare"), ("couplet1", 15, 2, 2, "kick"),
    ("couplet1", 19, 0, 2, "kick"),
    ("couplet1", 23, 3, 1, "stop"),
    ("refrain1", 3, 0, 4, "hat"),
    ("refrain1", 7, 2, 2, "snare"),
    ("refrain1", 11, 2, 2, "stop"),
    ("couplet2", 0, 0, 8, "kick"),          # couplet 2 demarre sans kick ni basse : reprise mesure 3
    ("couplet2", 7, 2, 2, "stop"),
    ("couplet2", 12, 0, 8, "snare"),
    ("couplet2", 15, 3, 1, "stop"),
    ("couplet2", 19, 0, 4, "hat"), ("couplet2", 19, 2, 2, "kick"),
    ("couplet2", 23, 2, 2, "stop"),
    ("refrain2", 5, 0, 4, "hat"),
    ("refrain2", 11, 3, 1, "stop"),
    ("couplet3", 0, 0, 4, "snare"), ("couplet3", 0, 0, 4, "hat"),
    ("couplet3", 7, 2, 2, "stop"),
    ("couplet3", 11, 0, 4, "hat"), ("couplet3", 11, 2, 2, "snare"),
    ("couplet3", 15, 2, 2, "stop"),
    ("refrain3", 3, 2, 2, "kick"),
    ("refrain3", 7, 0, 4, "hat"),
    ("refrain3", 11, 2, 2, "snare"),
]

# Samples passes a mi-vitesse facon disque : 2 fois plus longs, une octave plus bas (reste dans la tonalite)
HALF_SPEED = {"STILLDRE": 4}  # facteur de ralentissement : 4 = deux mi-vitesses, deux octaves plus bas
# Boucles fournies deja pretes (105 BPM, calees) : remplacent le traitement depuis le cache
CLEAN = True  # passe de nettoyage : pas de vinyle, pas de saturation ni de lo-fi, reverbs allegees
# Boucles externes (utilisees seulement hors nettoyage)
EXTERNAL_LOOPS = {} if CLEAN else {"STILLDRE": "out105/fx/SAMPLE_STILLDRE_halfspeed_propre_16bars_105_Fm.wav"}
CUTOFF = {"STILLDRE"}  # filtre passe-bas resonant automatise (cut-off)
SAT_LOFI = 0.2  # saturation de l'effet lo-fi (0.55 auparavant) : moins de grain

USE_LEAD = False  # lead synthe des refrains retire (remplace par la boucle C.R.E.A.M.)
USE_ARP = False   # arpege retire (couplet 2 sur Worst Comes to Worst)

# Melodie du refrain : (pas de double-croche, duree en pas, note MIDI) sur 8 mesures
LEAD = [
    (0, 3, 72), (3, 3, 75), (6, 2, 77), (8, 6, 75), (14, 2, 72),
    (16, 3, 70), (19, 3, 72), (22, 4, 75), (26, 6, 70),
    (32, 3, 67), (35, 3, 70), (38, 2, 72), (40, 4, 75), (44, 2, 72), (46, 2, 70),
    (48, 6, 68), (54, 2, 67), (56, 8, 65),
    (64, 3, 72), (67, 3, 75), (70, 2, 77), (72, 4, 80), (76, 4, 77),
    (80, 3, 75), (83, 3, 77), (86, 4, 79), (90, 6, 75),
    (96, 4, 72), (100, 4, 75), (104, 4, 72), (108, 4, 70),
    (112, 8, 68), (120, 4, 67), (124, 4, 65),
]
# Choeurs du pont (voyelle "ou") sur 4 mesures
VOX_BRIDGE = [(0, 6, 65), (6, 10, 68), (16, 8, 70), (24, 8, 68),
              (32, 6, 70), (38, 10, 65), (48, 8, 64), (56, 8, 67)]


def chord_chroma(names):
    """Profil de hauteurs theorique d'une suite d'accords (fondamentale renforcee)."""
    v = np.zeros(12)
    for c in names:
        for m in CH[c]:
            v[m % 12] += 1
        v[ROOT[c]] += 1.5
    return v / np.linalg.norm(v)


def reso_lowpass(y, fc, q=2.2, block=256):
    """Passe-bas resonant (RBJ) a coupure variable : fc = tableau (Hz) par echantillon."""
    from scipy.signal import lfilter
    n = y.shape[1]
    out = np.empty_like(y)
    zi = np.zeros((y.shape[0], 2))
    for i in range(0, n, block):
        f = float(np.clip(fc[min(i + block // 2, n - 1)], 40, SR / 2 - 500))
        w = 2 * np.pi * f / SR
        al = np.sin(w) / (2 * q)
        cw = np.cos(w)
        b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2]) / (1 + al)
        a = np.array([1, -2 * cw / (1 + al), (1 - al) / (1 + al)])
        out[:, i: i + block], zi = lfilter(b, a, y[:, i: i + block], axis=-1, zi=zi)
    return (out / max(1.0, q * 0.6)).astype(np.float32)


def cutoff_curve(n, bars, where, B):
    """Automation de la coupure : ouverture, ondulation lente (4 mesures), fermeture."""
    t = np.arange(n) / n
    if where == "intro":
        fc = 350 * (3500 / 350) ** t                      # s'ouvre
    elif where == "outro":
        fc = 3500 * (300 / 3500) ** t                     # se referme
    else:
        rise = np.clip(t / 0.35, 0, 1)
        fc = 500 * (4200 / 500) ** rise
        lfo = 2 ** (0.45 * np.sin(2 * np.pi * np.arange(n) / (4 * B)))
        fc = fc * lfo
        close = np.clip((n - np.arange(n)) / (2 * B), 0, 1)  # 2 dernieres mesures
        fc = fc * (0.15 + 0.85 * close)
    return fc


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


# ----------------------------------------------------------------------------- oscillateurs
def polyblep_saw(freq, n, phase0=0.0):
    """Dent de scie a bande limitee ; freq peut etre un tableau (glissando)."""
    f = np.broadcast_to(np.asarray(freq, float), (n,))
    dt = f / SR
    ph = (phase0 + np.cumsum(dt)) % 1.0
    y = 2 * ph - 1
    a = ph < dt
    y[a] -= (lambda t: t + t - t * t - 1)(ph[a] / dt[a])
    b = ph > 1 - dt
    y[b] -= (lambda t: t * t + t + t + 1)((ph[b] - 1) / dt[b])
    return y


def env_adsr(n, a, d, s, r, dur_n):
    t = np.arange(n) / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = t >= dur_n / SR
    e[rel] = e[dur_n - 1 if dur_n > 0 else 0] * np.exp(-(t[rel] - dur_n / SR) / max(r, 1e-4))
    return e


def epiano(f, dur, vel):
    """Piano electrique FM : porteuse 1:1 avec indice decroissant + 'tine' metallique."""
    n = int((dur + 0.9) * SR)
    t = np.arange(n) / SR
    idx = vel * 1.15 * np.exp(-t * 4) + 0.12  # indice FM reduit : attaque plus ronde, moins de grain
    body = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    tine = np.sin(2 * np.pi * f * 7.0 * t) * np.exp(-t * 18) * 0.12 * vel * (f < 1200)
    e = np.exp(-t * (0.9 + f / 900)) * np.minimum(1, t / 0.003)
    dn = int(dur * SR)
    e[dn:] *= np.exp(-(t[dn:] - dur) / 0.18)
    return (body + tine) * e * vel


def pad_note(f, dur):
    n = int((dur + 1.0) * SR)
    y = np.zeros(n)
    for k, det in enumerate((-14, -6, 0, 6, 14)):
        y += polyblep_saw(f * 2 ** (det / 1200), n, phase0=(k * 0.21) % 1)
    e = env_adsr(n, 0.45, 0.8, 0.85, 0.9, int(dur * SR))
    return y * e / 5


def pluck_note(f, dur, vel):
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(1, 14):
        if f * k > 9000:
            break
        y += np.sin(2 * np.pi * f * k * t + k) / k * np.exp(-t * (2.5 + 2.2 * k))
    return y * np.minimum(1, t / 0.002) * vel


FORMANTS = {"ah": [(730, 1.0), (1090, 0.5), (2440, 0.25)], "ou": [(300, 1.0), (870, 0.35), (2240, 0.12)]}


def vox_note(f, dur, vowel="ah", slide=0.0):
    n = int((dur + 0.4) * SR)
    t = np.arange(n) / SR
    fr = f * 2 ** ((slide * np.clip((t - dur * 0.6) / (dur * 0.4 + 1e-3), 0, 1)) / 12)
    fr = fr * (1 + 0.006 * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.3, 0, 1))
    src = polyblep_saw(fr, n) + 0.3 * np.random.default_rng(int(f)).standard_normal(n) * 0.05
    out = np.zeros(n)
    for fc, g in FORMANTS[vowel]:
        sos = butter(2, [fc * 0.9, fc * 1.1], btype="band", fs=SR, output="sos")
        out += g * sosfilt(sos, src)
    return out * env_adsr(n, 0.04, 0.3, 0.8, 0.15, int(dur * SR))


def place(track, y, start_s, pan=0.0, gain=1.0):
    s = int(start_s * SR)
    if s >= track.shape[1]:
        return
    m = min(len(y), track.shape[1] - s)
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    track[0, s: s + m] += y[:m] * l * gain * 1.414
    track[1, s: s + m] += y[:m] * r * gain * 1.414


# ----------------------------------------------------------------------------- effets
def lead_line(notes, t0, step, total, glide=0.045):
    """Synthe lead monophonique avec portamento et vibrato : une seule voix continue."""
    out = np.zeros(total)
    if not notes:
        return out
    a = int((t0 + notes[0][0] * step) * SR)
    b = int((t0 + (notes[-1][0] + notes[-1][1]) * step + 0.4) * SR)
    b = min(b, total)
    n = b - a
    t = np.arange(n) / SR
    f = np.zeros(n)
    gate = np.zeros(n)
    since = np.zeros(n)
    prev = hz(notes[0][2])
    for st, ln, m in notes:
        s = int(st * step * SR) + int(t0 * SR) - a
        e = min(int((st + ln) * step * SR) + int(t0 * SR) - a, n)
        tt = np.arange(e - s) / SR
        target = hz(m)
        f[s:e] = target + (prev - target) * np.exp(-tt / glide)
        gate[s: max(s, e - int(0.02 * SR))] = 1
        since[s:e] = tt
        prev = target
    last = int((notes[-1][0] + notes[-1][1]) * step * SR) + int(t0 * SR) - a
    f[last:] = prev
    vib = 1 + 0.009 * np.sin(2 * np.pi * 5.5 * t) * np.clip((since - 0.22) / 0.3, 0, 1)
    f = f * vib
    sig = 0.6 * polyblep_saw(f, n) + 0.4 * np.sign(polyblep_saw(f, n, 0.5) + 1e-9) * 0.6
    # enveloppe : porte lissee (~8 ms) -> attaques et relachements sans clic
    from scipy.signal import lfilter
    k = np.exp(-1 / (0.008 * SR))
    env = lfilter([1 - k], [1, -k], gate)
    sig = bt.filt(sig * env, "low", 3800, order=2)
    sig = np.tanh(sig * 1.5) / 1.5
    out[a:b] = sig
    return out


def delay(y, bpm, frac=0.75, fb=0.38, mix=0.28, lp=3500):
    d = int(60 / bpm * frac * SR)
    out = y.copy()
    x = y
    g = 1.0
    for r in range(1, 6):
        g *= fb
        x = bt.filt(x, "low", lp, order=2)
        sh = np.zeros_like(y)
        sh[:, r * d:] = x[:, : -r * d] if r * d < y.shape[1] else 0
        if r % 2:  # ping-pong
            sh = sh[::-1]
        out += mix * g / fb * sh
    return out


def tape(y, depth=0.0012, rate=0.55, drive=1.6, lp=9500):
    n = y.shape[1]
    t = np.arange(n) / SR
    d = 0.003 + depth * np.sin(2 * np.pi * rate * t) + 0.00015 * np.sin(2 * np.pi * 7 * t)
    idx = np.arange(n) - d * SR
    y = np.stack([np.interp(idx, np.arange(n), y[c]) for c in range(2)])
    pk = np.max(np.abs(y)) + 1e-9
    y = np.tanh(drive * y / pk) / np.tanh(drive) * pk
    return bt.filt(y, "low", lp, order=2).astype(np.float32)


def tremolo(y, bpm, depth=0.22):
    t = np.arange(y.shape[1]) / SR
    lfo = np.sin(2 * np.pi * (bpm / 60 / 2) * t)  # 1 cycle toutes les 2 noires
    return np.stack([y[0] * (1 + depth * lfo), y[1] * (1 - depth * lfo)])


def crackle(n, seed=3):
    rng = np.random.default_rng(seed)
    hiss = bt.filt(rng.standard_normal((2, n)) * 0.004, "band", [800, 6000], order=2)
    pops = np.zeros((2, n))
    k = rng.random(n) < 9 / SR
    pops[:, k] = rng.standard_normal((2, k.sum())) * 0.25
    pops = bt.filt(pops, "high", 1200, order=2)
    return (hiss + pops).astype(np.float32)


# ----------------------------------------------------------------------------- batterie
def drums_105(samples, cache, bpm):
    f = next(p for p in Path(samples).iterdir() if "iced" in p.name.lower())
    y = bt.load_stereo(f)
    dr = bt.demucs_split(y, cache, f"{f.stem}_orig")["drums"]
    src_bpm, first = bt.drum_grid(dr.mean(0), bt.estimate_tempo(y.mean(0)))
    sl = bt.reslice(dr, src_bpm, first, bpm)
    downs = np.arange(0, sl.shape[1] / SR - bt.bar_seconds(bpm), bt.bar_seconds(bpm))
    loop, t0, bars = bt.best_loop(sl, downs, bpm, prefer=4)
    return loop, bars, src_bpm


# ----------------------------------------------------------------------------- composition
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--bpm", type=float, default=105)
    ap.add_argument("--no-nods", action="store_true", help="sans les boucles de samples")
    ap.add_argument("--no-cuts", action="store_true", help="sans les coupures rythmiques")
    ap.add_argument("--skip", action="append", default=[], help="etiquette de clin d'oeil a retirer (ex. STILLDRE)")
    args = ap.parse_args()
    bpm = args.bpm
    out = Path(args.out)
    for d in ("stems", "loops"):
        shutil.rmtree(out / d, ignore_errors=True)
    cache = Path("out/_cache")  # separation Demucs deja calculee pour Iced Tea
    B = int(round(bt.bar_seconds(bpm) * SR))
    bar_s = bt.bar_seconds(bpm)
    step = bar_s / 16
    beat = B // 4

    drum_loop, dbars, src_bpm = drums_105(args.samples, cache, bpm)
    kicks1 = bt.kick_grid(drum_loop, bpm, dbars)
    bt.log(f"batterie Iced Tea : {src_bpm:.2f} BPM -> {bpm} BPM, kicks {kicks1}")

    sections = [  # nom, mesures, progression, batterie   (124 mesures ~ 4 min 43 a 105 BPM)
        ("intro", 8, VERSE, None),
        ("couplet1", 24, VERSE, "full"),
        ("refrain1", 12, HOOK, "full"),
        ("couplet2", 24, VERSE, "full"),
        ("refrain2", 12, HOOK, "full"),
        ("pont", 8, BRIDGE, "filtered4"),
        ("couplet3", 16, VERSE, "full"),
        ("refrain3", 12, HOOK, "full"),
        ("outro", 8, VERSE, "fadeout"),
    ]
    total_bars = sum(s[1] for s in sections)
    total = total_bars * B + 3 * B
    T = {k: np.zeros((2, total), np.float32) for k in ("drums", "sub", "keys", "pad", "lead", "pluck", "vox", "fx", "nods")}
    lead_mono = np.zeros(total)
    marks, kick_samples, nods_report = [], [], []
    rng = np.random.default_rng(11)

    bar0 = 0
    for name, nb, prog, dr in sections:
        t_sec = bar0 * bar_s
        pos = bar0 * B
        n = nb * B
        chords = [prog[i % 4] for i in range(nb)]
        # ---------------- batterie
        if dr:
            dseg = bt.tile(bt.normalize_rms(drum_loop, -14), n)
            if dr == "filtered4":
                dseg[:, : 4 * B] = bt.sweep(dseg[:, : 4 * B], "low", 400, 900) * 0.8
                dseg[:, 3 * B: 4 * B] = bt.sweep(dseg[:, 3 * B: 4 * B], "low", 900, 16000, curve=3)
            if dr == "fadeout":
                dseg *= np.concatenate([np.ones(4 * B), np.linspace(1, 0, n - 4 * B) ** 1.5])
            T["drums"][:, pos: pos + n] += dseg
            for r in range(int(np.ceil(nb / dbars))):
                kick_samples += [pos + (r * dbars * 16 + k) * B // 16 for k in kicks1 if r * dbars * 16 + k < nb * 16]
        # ---------------- sub (suit les fondamentales des accords, cale sur les kicks)
        if dr and dr != "fadeout":
            ks = [k + 16 * dbars * r for r in range(int(np.ceil(nb / dbars))) for k in kicks1]
            sub = bt.synth_sub([ROOT[c] for c in chords], [k for k in ks if k < 16 * nb], bpm, nb)
            if dr == "filtered4":
                sub[:, : 3 * B] *= 0.0
            sub = np.pad(sub, ((0, 0), (0, max(0, n - sub.shape[1]))))  # arrondi de B selon le tempo
            T["sub"][:, pos: pos + n] += bt.normalize_rms(sub, -17)[:, :n]
        # ---------------- piano electrique
        for i, c in enumerate(chords):
            tb = t_sec + i * bar_s
            if name.startswith("refrain"):
                hits = []  # les refrains reposent sur la boucle C.R.E.A.M.
            elif name == "pont":
                hits = [(0, 6, 0.85), (7, 9, 0.7)]
            elif name in ("intro", "outro"):
                hits = [(0, 14, 0.75)]
            elif name == "couplet1":
                hits = [(0, 15, 0.45)]  # accords tenus, discrets, sous Still D.R.E.
            else:
                hits = [(0, 5, 0.6), (6, 3, 0.4), (10, 6, 0.5)] if i % 2 == 0 else [(0, 8, 0.55), (11, 5, 0.45)]
            for st, ln, v in hits:
                for j, m in enumerate(CH[c]):
                    hum = rng.uniform(0, 0.012) + j * 0.006  # accord legerement egrene
                    place(T["keys"], epiano(hz(m), ln * step, v * rng.uniform(0.85, 1)), tb + st * step + hum,
                          pan=-0.35 + 0.17 * j, gain=0.35)
        # ---------------- nappe
        if name in ("pont", "outro"):
            for i, c in enumerate(chords):
                for j, m in enumerate(CH[c][1:]):
                    place(T["pad"], pad_note(hz(m + 12), bar_s), t_sec + i * bar_s, pan=(-0.6, -0.2, 0.2, 0.6)[j], gain=0.3)
        # ---------------- lead (melodie du refrain)
        if USE_LEAD and name.startswith("refrain"):
            mel = [(s_, l_, m_ + (12 if name == "refrain3" and s_ >= 64 else 0)) for s_, l_, m_ in LEAD]
            lead_mono += lead_line(mel, t_sec, step, total)
        # ---------------- arpege (2e moitie du couplet 2)
        if USE_ARP and name == "couplet2":
            pattern = [0, 2, 4, 3, 1, 3, 4, 2]
            for i in range(8, 16):
                notes = CH[chords[i]]
                for s16 in range(16):
                    m = notes[pattern[s16 % 8] % len(notes)] + 12
                    v = 0.9 if s16 % 4 == 0 else 0.55
                    place(T["pluck"], pluck_note(hz(m), step * 0.9, v), t_sec + i * bar_s + s16 * step,
                          pan=0.5 * np.sin(s16 / 16 * 2 * np.pi), gain=0.5)
        # ---------------- choeurs
        if name in ("refrain2", "refrain3"):
            for i, c in enumerate(chords):
                top = CH[c][-1] + 12
                for st in (6, 14):
                    place(T["vox"], vox_note(hz(top if st == 6 else top - 5), 2 * step, "ah", slide=-1),
                          t_sec + i * bar_s + st * step, pan=0.45 if st == 6 else -0.45, gain=0.5)
        if name == "pont":
            for rep in range(2):
                for st, ln, m in VOX_BRIDGE:
                    place(T["vox"], vox_note(hz(m), ln * step, "ou"), t_sec + rep * 4 * bar_s + st * step, gain=0.7)
        marks.append({"section": name, "mesures": nb, "debut_s": round(t_sec, 2), "accords": prog})
        bar0 += nb
    end = bar0 * B + 2 * B

    # ---------------- traitements de bus
    T["lead"] = np.stack([lead_mono, lead_mono]).astype(np.float32)
    T["lead"] = bt.reverb(delay(T["lead"], bpm, 0.75, 0.4, 0.35), wet=0.25, seconds=2.2)[:, :total]
    if CLEAN:
        T["keys"] = bt.reverb(bt.filt(tremolo(T["keys"], bpm, depth=0.12), "high", 120), wet=0.12, seconds=1.4)[:, :total]
        T["pad"] = bt.reverb(bt.filt(T["pad"], "low", 2200, order=2), wet=0.22, seconds=2.4)[:, :total]
    else:
        T["keys"] = tape(tremolo(T["keys"], bpm), depth=0.0006, drive=1.05, lp=13000)
        T["keys"] = bt.reverb(bt.filt(T["keys"], "high", 120), wet=0.2, seconds=1.6)[:, :total]
        T["pad"] = bt.reverb(bt.filt(T["pad"], "low", 2200, order=2), wet=0.35, seconds=3.0)[:, :total]
    T["pad"] = bt.filt(T["pad"], "high", 180)
    T["pluck"] = bt.reverb(delay(T["pluck"], bpm, 0.5, 0.3, 0.25), wet=0.25)[:, :total]
    T["vox"] = bt.reverb(delay(T["vox"], bpm, 0.75, 0.35, 0.3 if not CLEAN else 0.2, lp=2500),
                         wet=0.45 if not CLEAN else 0.28, seconds=2.5 if not CLEAN else 2.0)[:, :total]
    T["fx"] = crackle(total) if not CLEAN else np.zeros((2, total), np.float32)

    # ---------------- transitions (ouvertures / fermetures de filtre)
    starts = np.cumsum([0] + [s[1] for s in sections]) * B
    sec = {s[0]: (starts[i], starts[i + 1]) for i, s in enumerate(sections)}
    a, b = sec["intro"]
    T["keys"][:, a:b] = bt.sweep(T["keys"][:, a:b], "low", 500, 16000, curve=2.0)
    T["fx"][:, a:b] *= 2.2
    a, b = sec["outro"]
    T["keys"][:, a:end] = bt.sweep(T["keys"][:, a:end], "low", 14000, 350, curve=1.5)
    T["pad"][:, a:end] *= np.linspace(1, 0, end - a) ** 1.2
    T["fx"][:, a:end] *= np.linspace(1, 2.5, end - a)
    for nm in ("refrain1", "refrain2", "refrain3"):
        a, _ = sec[nm]  # la nappe s'ouvre sur la mesure precedant le refrain
        T["pad"][:, a: a + B] = bt.sweep(T["pad"][:, a: a + B], "low", 300, 16000, curve=1.5)
    for nm in ("couplet1", "couplet2", "couplet3"):  # piano qui revient en s'ouvrant sur 1 mesure
        a, _ = sec[nm]
        T["keys"][:, a: a + B] = bt.sweep(T["keys"][:, a: a + B], "low", 600, 16000, curve=1.6)

    # ---------------- clins d'oeil : Still D.R.E., Shook Ones, C.R.E.A.M. par petites touches
    nod_loops = {}
    if not args.no_nods:
        cache_dirs = {p.name: p for p in cache.iterdir()}
        for label, prefix, t115, nbars, where, bar_off, play_bars, style, level in NODS:
            if label in args.skip:
                continue
            cd = next((p for nm, p in sorted(cache_dirs.items()) if nm.startswith(prefix)), None)
            if cd is None:
                bt.log("clin d'oeil ignore (cache absent) :", label)
                continue
            a, _ = sec[where]
            a += bar_off * B
            ext = EXTERNAL_LOOPS.get(label)
            if ext and Path(ext).exists():
                x = bt.load_stereo(ext)
                shift, cons, style = -24, 1.0, "externe"
            else:
                st = {k_: bt.load_stereo(cd / f"{k_}.wav") for k_ in ("other", "vocals", "bass")}
                mus = st["other"] + st["vocals"] + 0.35 * bt.filt(st["bass"], "high", 140)
                n115 = int(round(nbars * bt.bar_seconds(115) * SR))
                starts_ = t115 if isinstance(t115, tuple) else (t115,)
                # plusieurs debuts -> phrases mises bout a bout (A, B, ...) puis bouclees
                parts_ = [bt.fade(mus[:, int(t_ * SR): int(t_ * SR) + n115], 3, 8) for t_ in starts_]
                parts_ = [p_ / (np.sqrt(np.mean(p_ ** 2)) + 1e-9) * np.sqrt(np.mean(parts_[0] ** 2)) for p_ in parts_]  # meme niveau
                seg = np.concatenate(parts_, axis=1)
                nbars = nbars * len(starts_)
                n = nbars * B
                prog = next(s[2] for s in sections if s[0] == where)
                ref = chord_chroma([prog[(bar_off + i) % 4] for i in range(nbars)])  # accords ecrits a cet endroit
                shift, cons = bt.best_shift(bt.filt(seg, "high", 110), ref, max_shift=6)
                x = bt.rubberband(seg, tempo=bpm / 115, semitones=shift)
                x = np.pad(x, ((0, 0), (0, max(0, n - x.shape[1]))))[:, :n]
                x = bt.fade(bt.filt(x, "high", 110), 3, 8)
                if label in HALF_SPEED:  # ralenti facon disque : chaque mesure dure f mesures, hauteur baissee
                    from scipy.signal import resample_poly
                    f_ = HALF_SPEED[label]
                    x = resample_poly(x, f_, 1, axis=-1).astype(np.float32)
                    nbars *= f_
                    shift -= int(round(12 * np.log2(f_)))
                if style == "lofi" and CLEAN:  # version propre : juste un passe-bas doux
                    x = bt.filt(x, "low", 9000, order=2)
                elif style == "lofi":
                    x = bt.filt(bt.disguise(x, bpm, nbars, sat_mix=SAT_LOFI), "low", 6000, order=2)
                elif style == "warm":  # boucle pleine, juste adoucie
                    x = bt.filt(bt.filt(x, "high", 150, order=2), "low", 7500, order=2)
                else:  # "radio" : souvenir lointain, bande etroite
                    x = bt.filt(bt.filt(x, "high", 380, order=2), "low", 3200, order=2)
                    if not CLEAN:
                        x = np.tanh(2 * x / (np.abs(x).max() + 1e-9)) * (np.abs(x).max() / 2)
            unit = x.copy()
            n = play_bars * B
            x = bt.tile(x, n)  # la boucle tourne sur toute la duree voulue
            if label in CUTOFF:
                x = reso_lowpass(x, cutoff_curve(n, play_bars, where, B))
            # apparition / disparition en douceur (filtre + volume sur 1 mesure)
            x[:, :B] = bt.sweep(x[:, :B], "low", 300, 9000, curve=1.5) * np.linspace(0, 1, B) ** 1.5
            x[:, n - B:] = bt.sweep(x[:, n - B:], "low", 9000, 300, curve=0.8) * np.linspace(1, 0, B) ** 1.2
            act = np.abs(x).max(0) > 1e-4
            g_ = 10 ** (level / 20) / (np.sqrt(np.mean(x[:, act] ** 2)) + 1e-9)
            x, unit = x * g_, unit * g_
            x = bt.reverb(x, wet=0.35 if not CLEAN else 0.2, seconds=2.4 if not CLEAN else 1.8)
            m = min(x.shape[1], total - a)
            T["nods"][:, a: a + m] += x[:, :m]
            nod_loops.setdefault(f"{label}_{int(round(unit.shape[1] / B))}bars", unit)
            nods_report.append({"sample": label, "section": where, "mesure": bar_off + 1, "mesures": play_bars,
                                "transposition_demi_tons": shift, "effet": style, "debut_s": round(a / SR, 2)})
            bt.log(f"{label} : {where} mesure {bar_off + 1}, {play_bars} mesures, {shift:+d} demi-tons, effet {style}")

    # ---------------- niveaux, sidechain, mix, master
    T = {k: v[:, :end] for k, v in T.items()}
    lv = {"drums": None, "sub": None, "keys": -18, "pad": -23, "lead": -19, "pluck": -24, "vox": -25, "fx": -48 if not CLEAN else None}
    for k, db in lv.items():
        if db is not None:
            act = np.abs(T[k]).max(0) > 1e-4
            r = np.sqrt(np.mean(T[k][:, act] ** 2)) + 1e-9 if act.any() else 1
            T[k] = T[k] * (10 ** (db / 20) / r)
    # ---------------- coupures rythmiques (batterie separee en 3 bandes, a phase nulle)
    if not args.no_cuts:
        dr = T["drums"]
        low = bt.filt(dr, "low", 120)
        high = bt.filt(dr, "high", 6000)
        mid = dr - low - high
        n_ = dr.shape[1]
        gk, gs, gh = np.ones(n_), np.ones(n_), np.ones(n_)
        r = int(0.005 * SR)

        def mute(g, s0, s1):
            s0, s1 = max(0, s0), min(n_, s1)
            g[s0:s1] = 0
            a0 = max(0, s0 - r); g[a0:s0] = np.minimum(g[a0:s0], np.linspace(1, 0, s0 - a0))
            b1 = min(n_, s1 + r); g[s1:b1] = np.minimum(g[s1:b1], np.linspace(0, 1, b1 - s1))

        cut_ranges = []
        for where, bar_i, b0, nbeats, what in CUTS:
            s0 = sec[where][0] + bar_i * B + b0 * beat
            s1 = s0 + nbeats * beat
            if what in ("kick", "stop"):
                mute(gk, s0, s1); cut_ranges.append((s0, s1))
            if what in ("snare", "stop"):
                mute(gs, s0, s1)
            if what in ("hat", "stop"):
                mute(gh, s0, s1)
        T["drums"] = (low * gk + mid * gs + high * gh).astype(np.float32)
        T["sub"] = T["sub"] * gk  # la basse suit le kick
        kick_samples = [k for k in kick_samples if not any(a0 <= k < a1 for a0, a1 in cut_ranges)]
        cuts_report = [{"section": w, "mesure": bi + 1, "temps": b0 + 1, "duree_temps": nb, "coupe": wh}
                       for w, bi, b0, nb, wh in CUTS]
    else:
        cuts_report = []
    T["sub"] = bt.sidechain(T["sub"], kick_samples, depth=0.35, release=0.08)
    for k in ("keys", "pad", "pluck", "vox", "nods"):
        T[k] = bt.sidechain(T[k], kick_samples, depth=0.2, release=0.15)
    coef = {"drums": 1.0, "sub": 0.9, "keys": 0.9, "pad": 0.8, "lead": 0.85, "pluck": 0.8, "vox": 0.8, "fx": 1.0, "nods": 0.85}
    mix = sum(T[k] * coef[k] for k in T)
    gain = 0.89 / (np.max(np.abs(mix)) + 1e-9)
    final = bt.master(mix)
    out.mkdir(parents=True, exist_ok=True)
    names = {"drums": "S1_DRUMS_IcedTea", "sub": "S2_BASS_sub", "keys": "S3_KEYS_epiano", "pad": "S4_PAD",
             "lead": "S5_LEAD_synth", "pluck": "S6_PLUCK_arp", "vox": "S7_VOX_choeurs", "fx": "S8_FX_vinyle",
             "nods": "S9_SAMPLES_StillDre_Cream_Worst_Shook"}
    for k, v in T.items():
        if np.abs(v).max() < 1e-5:
            continue  # piste vide (ex. lead retire)
        bt.save(out / "stems" / f"{names[k]}_{int(bpm)}.wav", v * coef[k] * gain)
    bt.save(out / "morceau_105bpm.wav", final)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "morceau_105bpm.wav"), "-b:a", "320k",
                    str(out / "morceau_105bpm.mp3")], check=True)

    # ---------------- boucles pour Koala (rendues seules, 4 mesures)
    L = out / "loops"
    bt.save(L / "01_DRUMS_IcedTea_105_4bars.wav", drum_loop)
    for label, x in nod_loops.items():
        bt.save(L / f"SAMPLE_{label}_105_Fm.wav", x)
    for nm, prog in (("couplet", VERSE), ("refrain", HOOK), ("pont", BRIDGE)):
        a, _ = sec["couplet1" if nm == "couplet" else "refrain1" if nm == "refrain" else "pont"]
        a = a + (4 * B if nm == "pont" else 0)
        for k in ("keys", "pad", "sub", "lead", "vox", "pluck"):
            seg = T[k][:, a: a + 4 * B]
            if np.max(np.abs(seg)) > 1e-3:
                bt.save(L / f"{k.upper()}_{nm}_105_Fm_4bars.wav", seg)
    a, _ = sec["couplet2"]
    bt.save(L / "PLUCK_arp_couplet2_105_Fm_4bars.wav", T["pluck"][:, a + 8 * B: a + 12 * B])
    a, _ = sec["refrain1"]
    bt.save(L / "LEAD_melodie_refrain_105_Fm_8bars.wav", T["lead"][:, a: a + 8 * B])

    rep = {"bpm": bpm, "tonalite": "Fa mineur", "batterie": {"source": "Iced Tea", "tempo_original": round(src_bpm, 2),
           "kicks_doubles_croches": kicks1}, "structure": marks, "duree_s": round(end / SR, 1),
           "progressions": {"couplet": VERSE, "refrain": HOOK, "pont": BRIDGE}, "clins_doeil": nods_report, "coupures": cuts_report}
    (out / "rapport.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))

    # ---------------- pack Koala (WAV 16 bits)
    k = out / "koala"
    shutil.rmtree(k, ignore_errors=True)
    for f in sorted(L.glob("*.wav")):
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        if np.sqrt(np.mean(y ** 2)) < 1e-3:
            f.unlink()  # boucle vide ou simple queue de reverb (instrument retire)
            continue
        y = y * (10 ** (-1 / 20) / (np.abs(y).max() + 1e-9))
        (k / "1_LOOPS").mkdir(parents=True, exist_ok=True)
        sf.write(str(k / "1_LOOPS" / f.name), y, SR, subtype="PCM_16")
    for f in sorted((out / "stems").glob("*.wav")):
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        (k / "2_STEMS").mkdir(parents=True, exist_ok=True)
        sf.write(str(k / "2_STEMS" / f.name), np.clip(y, -1, 1), SR, subtype="PCM_16")
    y, _ = sf.read(str(out / "morceau_105bpm.wav"), dtype="float32", always_2d=True)
    sf.write(str(k / "2_STEMS" / "S0_MASTER_105.wav"), y, SR, subtype="PCM_16")
    txt = ["PACK KOALA - morceau original 105 BPM, Fa mineur (Fm)", "WAV 16 bits / 44,1 kHz. Tempo du projet : 105 BPM.", "",
           "Accords :", f"  couplet : {' | '.join(VERSE)}", f"  refrain : {' | '.join(HOOK)}", f"  pont    : {' | '.join(BRIDGE)}", "",
           "Structure :"] + [f"  {m['debut_s']:7.2f} s  {m['section']:<9} {m['mesures']} mesures" for m in marks]
    (k / "LISEZMOI.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    for zname, parts in (("koala_105_loops.zip", ["1_LOOPS", "LISEZMOI.txt"]), ("koala_105_stems.zip", ["2_STEMS", "LISEZMOI.txt"])):
        with zipfile.ZipFile(out / zname, "w", zipfile.ZIP_DEFLATED) as z:
            for p in parts:
                pp = k / p
                for f in ([pp] if pp.is_file() else sorted(pp.rglob("*"))):
                    z.write(f, f.relative_to(out))
    bt.log("OK ->", out / "morceau_105bpm.mp3", f"({end / SR:.1f} s)")


if __name__ == "__main__":
    main()
