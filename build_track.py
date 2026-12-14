#!/usr/bin/env python3
"""
Construit un morceau hip-hop a 115 BPM a partir de samples.

Pipeline :
  1. Chaque sample est cale a 115 BPM (rubberband : tempo change, hauteur conservee).
  2. Separation de sources (Demucs) : batterie / basse / voix / reste.
  3. La batterie vient UNIQUEMENT du sample "Iced Tea" (boucle de 4 mesures).
  4. Des boucles melodiques de 4, 8 ou 16 mesures sont extraites des autres samples
     (calees sur les temps forts), puis transposees dans la tonalite du sample principal.
  5. Une basse sub (sinus + legere saturation) suit l'harmonie du sample principal
     et se cale sur les kicks de la batterie Iced Tea.
  6. Arrangement, mixage (sidechain sur le sub), export WAV/MP3 + stems + boucles.

Usage :
  python3 build_track.py samples/ out/ [--bpm 115] [--drums iced] [--main NOM] [--hook NOM]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 44100
AUDIO_EXT = {".wav", ".mp3", ".flac", ".aiff", ".aif", ".m4a", ".ogg"}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# --------------------------------------------------------------------------- utils
def log(*a):
    print("[build]", *a, flush=True)


def load_stereo(path):
    y, _ = librosa.load(path, sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y.astype(np.float32)


def save(path, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.T, SR, subtype="PCM_24")


def filt(y, kind, freq, order=4):
    sos = butter(order, freq, btype=kind, fs=SR, output="sos")
    return sosfiltfilt(sos, y, axis=-1).astype(np.float32)


def fade(y, ms_in=5, ms_out=5):
    y = y.copy()
    n_in, n_out = int(SR * ms_in / 1000), int(SR * ms_out / 1000)
    if n_in:
        y[..., :n_in] *= np.linspace(0, 1, n_in)
    if n_out:
        y[..., -n_out:] *= np.linspace(1, 0, n_out)
    return y


def rubberband(y, tempo=1.0, semitones=0.0):
    """Time-stretch / pitch-shift haute qualite via ffmpeg + librubberband."""
    if abs(tempo - 1) < 1e-4 and abs(semitones) < 1e-3:
        return y
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td, "in.wav"), Path(td, "out.wav")
        sf.write(str(src), y.T, SR, subtype="FLOAT")
        pitch = 2 ** (semitones / 12)
        af = f"rubberband=tempo={tempo:.6f}:pitch={pitch:.6f}:transients=crisp:detector=compound:window=standard"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, str(dst)], check=True)
        out, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    return out.T


def bar_seconds(bpm):
    return 4 * 60.0 / bpm


# --------------------------------------------------------------------------- analyse
def estimate_tempo(y_mono, lo=72, hi=128, prior=93):
    """Tempo fin (0.05 BPM) : autocorrelation de l'enveloppe d'attaques evaluee
    a 1, 2, 4 et 8 temps (la periodicite a la mesure leve l'ambiguite
    double/demi tempo), avec un leger a priori autour du tempo boom-bap."""
    sr = 22050
    y = librosa.resample(y_mono[: SR * 120], orig_sr=SR, target_sr=sr)
    hop = 128
    on = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    on = on - on.mean()
    ac = librosa.autocorrelate(on, max_size=int(9 * 60 * sr / hop / lo) + 2)
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(len(ac))
    bpms = np.arange(lo, hi, 0.05)
    score = np.zeros_like(bpms)
    for mult, w in ((1, 1.0), (2, 1.0), (4, 1.2), (8, 0.8)):
        L = mult * 60 * sr / hop / bpms
        score += w * np.interp(L, lags, ac)
    score -= 0.15 * np.log2(bpms / prior) ** 2 * 4
    return float(bpms[np.argmax(score)])


def find_downbeats(y_mono, bpm):
    """Retourne les instants (s) des temps forts (1er temps de chaque mesure)."""
    low = filt(y_mono, "low", 150)
    onset = librosa.onset.onset_strength(y=y_mono, sr=SR)
    onset_low = librosa.onset.onset_strength(y=low, sr=SR)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, bpm=bpm, tightness=400, units="frames")
    if len(beats) < 8:
        step = 60.0 / bpm
        return np.arange(0, len(y_mono) / SR - bar_seconds(bpm), bar_seconds(bpm)), step
    beat_t = librosa.frames_to_time(beats, sr=SR)
    # Phase de mesure : celle ou les kicks (energie grave) tombent le plus fort
    strength = onset_low[np.clip(beats, 0, len(onset_low) - 1)] + 0.5 * onset[np.clip(beats, 0, len(onset) - 1)]
    phase = int(np.argmax([strength[p::4].mean() for p in range(4)]))
    return beat_t[phase::4], 60.0 / bpm


def best_loop(y, downbeats, bpm, bars_options=(16, 8, 4), prefer=None):
    """Choisit la meilleure boucle (debut sur un temps fort) : energie stable,
    bonne continuite au point de bouclage, et pas dans le silence."""
    mono = y.mean(0)
    bar = bar_seconds(bpm)
    total = len(mono) / SR
    chroma = librosa.feature.chroma_cqt(y=mono, sr=SR, hop_length=1024)
    fr = lambda t: min(int(t * SR / 1024), chroma.shape[1] - 1)
    # niveau de reference : passages forts du fichier (90e centile des mesures)
    nb = int(len(mono) / (bar * SR))
    bar_rms = np.array([np.sqrt(np.mean(b ** 2) + 1e-12) for b in np.array_split(mono[: int(nb * bar * SR)], max(nb, 1))])
    ref = np.percentile(bar_rms, 90)
    best = None
    for bars in bars_options:
        if prefer and bars != prefer:
            continue
        L = bars * bar
        for t0 in downbeats:
            if t0 + L > total - 0.05:
                break
            seg = mono[int(t0 * SR): int((t0 + L) * SR)]
            per_bar = np.array([np.sqrt(np.mean(b ** 2) + 1e-12) for b in np.array_split(seg, bars)])
            if per_bar.min() < 0.15 * per_bar.max():
                continue  # trou / break dans la boucle
            if per_bar.mean() < 0.4 * ref:
                continue  # passage trop faible (intro, fin, silence)
            stability = 1 - min(1, per_bar.std() / (per_bar.mean() + 1e-9))
            # Continuite harmonique : la fin de boucle ressemble-t-elle au debut ?
            a = chroma[:, fr(t0): fr(t0 + bar)].mean(1)
            b = chroma[:, fr(t0 + L - bar): fr(t0 + L)].mean(1)
            cont = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            loud = 20 * np.log10(per_bar.mean() + 1e-9)
            score = 2.0 * stability + 2.0 * cont + 0.05 * loud + 0.15 * np.log2(bars)
            if best is None or score > best[0]:
                best = (score, t0, bars)
    if best is None:  # repli : debut du fichier, plus courte boucle possible
        bars = max(b for b in (4, 2, 1) if b * bar <= total) if total >= bar else 1
        best = (0, downbeats[0] if len(downbeats) else 0.0, bars)
    _, t0, bars = best
    n = int(round(bars * bar * SR))
    s = int(round(t0 * SR))
    loop = y[:, s: s + n]
    if loop.shape[1] < n:
        loop = np.pad(loop, ((0, 0), (0, n - loop.shape[1])))
    return fade(loop, 3, 8), float(t0), int(bars)


KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(y_mono):
    c = librosa.feature.chroma_cqt(y=y_mono, sr=SR).mean(1)
    best = None
    for root in range(12):
        for mode, prof in (("maj", KS_MAJ), ("min", KS_MIN)):
            r = np.corrcoef(c, np.roll(prof, root))[0, 1]
            if best is None or r > best[0]:
                best = (r, root, mode)
    return best[1], best[2]


def semitone_shift(src_root, src_mode, dst_root, dst_mode):
    # Comparer les toniques relatives (ex : La min == Do maj)
    s = src_root if src_mode == "min" else (src_root - 3) % 12
    d = dst_root if dst_mode == "min" else (dst_root - 3) % 12
    k = (d - s) % 12
    return k - 12 if k > 6 else k


def drum_grid(y_mono, guess):
    """Tempo et 1er temps fort d'une piste de batterie.
    On teste les tempos lies a l'estimation (x1, 3/4, 4/3, 2/3, 3/2, 1/2, 2) :
    le bon est celui dont la grille de doubles-croches capte les attaques
    (le charley ternaire/binaire leve l'ambiguite), puis on choisit la phase
    ou le kick tombe sur le 1 et la caisse claire sur 2 et 4."""
    hop = 128
    env = librosa.onset.onset_strength(y=y_mono, sr=SR, hop_length=hop)
    fps = SR / hop

    def fit(bpm):
        step = 60 / bpm / 4 * fps
        best = 0
        for ph in np.linspace(0, step, 24, endpoint=False):
            idx = np.round(np.arange(ph, len(env) - 2, step)).astype(int)
            on = env[idx].sum() + 0.5 * (env[idx - 1].sum() + env[idx + 1].sum())
            best = max(best, on / env.sum())
        return best

    cands = [guess * r for r in (1, 3 / 4, 4 / 3, 2 / 3, 3 / 2, 1 / 2, 2)]
    cands = [c for c in cands if 60 <= c <= 160]
    scores = {c: fit(c) for c in cands}
    top = max(scores.values())
    bpm = min(c for c, s in scores.items() if s >= 0.97 * top)
    # octave : la caisse claire doit tomber sur 2 et 4 (periode = 2 temps)
    crack0 = librosa.onset.onset_strength(y=filt(y_mono, "band", [2000, 5000]), sr=SR, hop_length=hop)
    crack0 = crack0 - crack0.mean()
    ac = librosa.autocorrelate(crack0, max_size=int(2.8 * fps))
    lo_l = int(0.45 * fps)
    period = (lo_l + int(np.argmax(ac[lo_l:]))) / fps
    octs = [b for b in (bpm / 2, bpm, bpm * 2) if 55 <= b <= 170]
    bpm = min(octs, key=lambda b: abs(np.log2((120 / b) / period)))
    # affinage fin (+-1.5 %)
    fine = np.arange(bpm * 0.985, bpm * 1.015, 0.01)
    bpm = float(fine[np.argmax([fit(b) for b in fine])])
    # phase : kick sur 0, caisse claire sur 4 et 12
    step_s = 60 / bpm / 4
    kick = filt(y_mono, "low", 90)
    crack = filt(y_mono, "band", [2000, 5000])
    e_k = librosa.onset.onset_strength(y=kick, sr=SR, hop_length=hop)
    e_c = librosa.onset.onset_strength(y=crack, sr=SR, hop_length=hop)
    # meilleur alignement fin (sous-pas) sur l'enveloppe globale
    offs = np.linspace(0, step_s, 24, endpoint=False)
    def grid_energy(o):
        idx = (np.arange(o, len(env) / fps - 0.1, step_s) * fps).astype(int)
        return env[idx].sum()
    off = offs[int(np.argmax([grid_energy(o) for o in offs]))]
    steps = (np.arange(off, len(env) / fps - 0.1, step_s) * fps).astype(int)
    k = e_k[steps]; c = e_c[steps]
    ph_score = []
    for ph in range(16):
        ph_score.append(k[ph::16].mean() + c[(ph + 4) % 16::16].mean() + c[(ph + 12) % 16::16].mean()
                        - 0.5 * (c[ph::16].mean() + c[(ph + 8) % 16::16].mean()))
    ph = int(np.argmax(ph_score))
    first = off + ph * step_s
    return bpm, first


def reslice(y, src_bpm, first, bpm, pre=0.006):
    """Re-decoupe la batterie a la double-croche et la replace sur la grille
    cible (technique MPC) : aucune attaque n'est etiree."""
    s_src, s_dst = 60 / src_bpm / 4, 60 / bpm / 4
    n_steps = int((y.shape[1] / SR - first) / s_src) - 1
    total = int(n_steps * s_dst * SR)
    out = np.zeros((2, total + SR), np.float32)
    p, L = int(pre * SR), int(s_dst * SR)
    r = int(0.004 * SR)
    for i in range(n_steps):
        a = int(round((first + i * s_src) * SR)) - p
        b = int(round(i * s_dst * SR)) - p
        lo = max(0, -a, -b)
        seg = y[:, a + lo: a + L + p].copy()
        seg[:, -r:] *= np.linspace(1, 0, r)
        out[:, b + lo: b + lo + seg.shape[1]] += seg
    return out[:, :total]


def chroma_vec(y):
    c = librosa.feature.chroma_cqt(y=y.mean(0), sr=SR, bins_per_octave=36)
    v = c.mean(1)
    return v / (np.linalg.norm(v) + 1e-9)


def best_shift(loop, ref_chroma, max_shift=5):
    """Transposition (demi-tons) qui rend la boucle la plus consonante avec la reference."""
    v = chroma_vec(loop)
    best = (-1, 0)
    for k in range(-max_shift, max_shift + 1):
        s = float(np.dot(np.roll(v, k), ref_chroma)) - 0.012 * abs(k)
        if s > best[0]:
            best = (s, k)
    return best[1], best[0]


# --------------------------------------------------------------------------- separation
def demucs_split(y, cache_dir, name):
    """Renvoie dict {drums, bass, vocals, other} (stereo, SR)."""
    out = Path(cache_dir) / name
    stems = {k: out / f"{k}.wav" for k in ("drums", "bass", "vocals", "other")}
    if not all(p.exists() for p in stems.values()):
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        global _DEMUCS
        if "_DEMUCS" not in globals():
            _DEMUCS = get_model("htdemucs")
            _DEMUCS.eval()
        m = _DEMUCS
        wav = torch.from_numpy(librosa.resample(y, orig_sr=SR, target_sr=m.samplerate)) if m.samplerate != SR else torch.from_numpy(y)
        ref = wav.mean(0)
        wav = (wav - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            src = apply_model(m, wav[None], device="cpu", shifts=1, split=True, overlap=0.25, progress=False)[0]
        src = src * ref.std() + ref.mean()
        for i, k in enumerate(m.sources):
            a = src[i].numpy()
            if m.samplerate != SR:
                a = librosa.resample(a, orig_sr=m.samplerate, target_sr=SR)
            save(out / f"{k}.wav", a[:, : y.shape[1]])
    return {k: load_stereo(p)[:, : y.shape[1]] for k, p in stems.items()}


# --------------------------------------------------------------------------- sub bass
def kick_grid(drum_loop, bpm, bars):
    """Positions (en doubles-croches) des kicks dans la boucle de batterie."""
    low = filt(drum_loop.mean(0), "low", 120)
    env = librosa.onset.onset_strength(y=low, sr=SR, hop_length=256)
    times = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, units="time", backtrack=False)
    six = 60.0 / bpm / 4
    steps = sorted({int(round(t / six)) % (bars * 16) for t in times})
    rms = lambda st: np.sqrt(np.mean(low[int(st * six * SR): int((st * six + 0.05) * SR)] ** 2) + 1e-12)
    if steps:
        peak = max(rms(s) for s in steps)
        steps = [s for s in steps if rms(s) > 0.3 * peak]
    if not steps:  # repli : boom-bap classique
        steps = [s + 16 * b for b in range(bars) for s in (0, 7, 10)]
    return steps


def bass_roots_per_bar(bass_stem_loop, bars, fallback_root):
    """Note fondamentale (classe de hauteur) de la basse pour chaque mesure."""
    mono = bass_stem_loop.mean(0)
    roots = []
    for seg in np.array_split(mono, bars):
        if np.sqrt(np.mean(seg ** 2)) < 1e-3:
            roots.append(roots[-1] if roots else fallback_root)
            continue
        c = librosa.feature.chroma_cqt(y=seg, sr=SR, fmin=librosa.note_to_hz("C1"), n_octaves=4, bins_per_octave=36)
        roots.append(int(np.argmax(c.mean(1))))
    return roots


def synth_sub(roots, kicks, bpm, bars, shift=0):
    """Sub 808-style : sinus + harmonique douce, notes declenchees sur les kicks,
    tenues jusqu'au kick suivant, petit glide entre les notes."""
    six = 60.0 / bpm / 4
    n_total = int(round(bars * bar_seconds(bpm) * SR))
    out = np.zeros(n_total, np.float32)
    kicks = sorted(kicks)
    phase = 0.0
    prev_f = None
    for i, st in enumerate(kicks):
        bar_i = min(st // 16, len(roots) - 1)
        pc = (roots[bar_i] + shift) % 12
        midi = 24 + pc if pc >= 4 else 36 + pc  # E1..D#2 : zone sub (41-78 Hz)
        f = librosa.midi_to_hz(midi)
        s = int(st * six * SR)
        e = int(kicks[i + 1] * six * SR) if i + 1 < len(kicks) else n_total
        n = e - s
        if n <= 0:
            continue
        t = np.arange(n) / SR
        glide = 0.03
        f0 = prev_f if prev_f is not None else f
        freq = f + (f0 - f) * np.exp(-t / glide * 3)
        ph = phase + 2 * np.pi * np.cumsum(freq) / SR
        phase = ph[-1]
        tone = np.sin(ph) + 0.12 * np.sin(2 * ph)
        env = np.minimum(1, t / 0.004) * (0.75 + 0.25 * np.exp(-t / 0.15))
        rel = min(n, int(0.02 * SR))
        env[-rel:] *= np.linspace(1, 0, rel)
        out[s:e] += (tone * env).astype(np.float32)
        prev_f = f
    out = np.tanh(1.6 * out) / np.tanh(1.6)
    out = filt(out, "low", 180, order=2)
    return np.stack([out, out])


# --------------------------------------------------------------------------- arrangement
def sweep(y, kind, f0, f1, curve=1.0, block=512):
    """Filtre a frequence de coupure variable (balayage logarithmique f0 -> f1)."""
    from scipy.signal import sosfilt
    n = y.shape[1]
    out = np.empty_like(y)
    zi = None
    for i in range(0, n, block):
        x = (i + block / 2) / n
        f = f0 * (f1 / f0) ** (x ** curve)
        f = min(max(f, 20), SR / 2 - 100)
        sos = butter(2, f, btype=kind, fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], y.shape[0], 2))
        blk, zi_new = sosfilt(sos, y[:, i: i + block], axis=-1, zi=zi)  # zi : (sections, canaux, 2)
        out[:, i: i + block] = blk
        zi = zi_new
    return out.astype(np.float32)


def reverb_ir(seconds=1.8, damp=6000, seed=7):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((2, n)) * np.exp(-t * 6.9 / seconds)
    ir = filt(ir, "low", damp, order=2)
    ir[:, : int(0.012 * SR)] = 0  # pre-delay
    return ir / np.sqrt(np.sum(ir ** 2) / 2)


def reverb(y, wet=0.25, seconds=1.8, damp=6000):
    from scipy.signal import fftconvolve
    ir = reverb_ir(seconds, damp)
    w = np.stack([fftconvolve(y[c], ir[c])[: y.shape[1] + ir.shape[1]] for c in range(2)])
    out = np.zeros_like(w)
    out[:, : y.shape[1]] = y * (1 - wet * 0.5)
    return (out + wet * 0.35 * filt(w, "high", 200, order=2)).astype(np.float32)


def disguise(loop, bpm, bars, sat_mix=0.55):
    """Couleur lo-fi pour rendre un sample moins reconnaissable : pleurage/scintillement
    de bande, saturation, bande passante reduite, reverb. Traite en boucle (3 copies,
    on garde celle du milieu) pour que la boucle reste sans raccord audible."""
    n = loop.shape[1]
    y = np.tile(loop, (1, 3))
    t = np.arange(y.shape[1]) / SR
    L = n / SR
    # pleurage (4 cycles par boucle) + scintillement (~6 Hz) : retard modulé
    d = 0.004 + 0.0018 * np.sin(2 * np.pi * 4 / L * t) + 0.00025 * np.sin(2 * np.pi * round(6 * L) / L * t)
    idx = np.arange(y.shape[1]) - d * SR
    y = np.stack([np.interp(idx, np.arange(y.shape[1]), y[c]) for c in range(2)]).astype(np.float32)
    # saturation a bande
    pk = np.max(np.abs(y)) + 1e-9
    sat = np.tanh(3.0 * y / pk) / np.tanh(3.0) * pk
    y = (1 - sat_mix) * y + sat_mix * sat
    # bande passante "vieux disque" + leger creux dans les mediums
    y = filt(filt(y, "high", 220, order=2), "low", 6500, order=2)
    # reverb en boucle
    y = reverb(y, wet=0.22, seconds=1.4, damp=5000)[:, : 3 * n]
    return y[:, n: 2 * n]


def echo_throw(seg, bpm, beats=1, fb=0.5, reps=7):
    """Echo dub (croche pointee) de la fin d'une boucle, qui deborde sur la suite."""
    beat = int(60 / bpm * SR)
    src = seg[:, -beats * beat:] * np.linspace(0.6, 1, beats * beat)
    dly = int(0.75 * beat)
    out = np.zeros((2, src.shape[1] + dly * reps + SR), np.float32)
    g = 1.0
    x = src
    for r in range(1, reps + 1):
        g *= fb
        x = filt(filt(x, "low", max(800, 6000 / r), order=2), "high", 300, order=2)
        o = r * dly
        # ping-pong
        ch = (r % 2)
        out[ch, o: o + x.shape[1]] += g * x[ch] * 1.3
        out[1 - ch, o: o + x.shape[1]] += g * x[1 - ch] * 0.5
    return reverb(out, wet=0.4, seconds=2.0, damp=4000)[:, : out.shape[1]]


def tile(loop, n):
    reps = int(np.ceil(n / loop.shape[1]))
    return np.tile(loop, (1, reps))[:, :n]


def sidechain(y, kicks_abs, depth=0.6, release=0.12):
    env = np.ones(y.shape[1], np.float32)
    r = int(release * SR)
    curve = 1 - depth * np.exp(-np.arange(r) / (r / 4))
    for k in kicks_abs:
        s = int(k)
        e = min(s + r, len(env))
        if s < len(env):
            env[s:e] = np.minimum(env[s:e], curve[: e - s])
    return y * env


def normalize_rms(y, target_db, max_gain_db=20):
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    return y * min(10 ** (target_db / 20) / rms, 10 ** (max_gain_db / 20))


def limiter(y, ceiling_db=-1.0, look=0.004, release=0.06):
    """Limiteur a look-ahead : gain = min glissant, lisse, puis ecretage de securite."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import lfilter
    ceil = 10 ** (ceiling_db / 20)
    w = int(look * SR) * 2 + 1
    peak = maximum_filter1d(np.abs(y).max(0), size=w)
    g = np.minimum(1.0, ceil / (peak + 1e-9))
    g = minimum_filter1d(g, size=int(release * SR))
    a = np.exp(-1 / (0.25 * release * SR / 4))
    g = lfilter([1 - a], [1, -a], g - 1) + 1
    y = y * g
    return np.clip(y, -ceil, ceil)


def master(y, target_lufs=-10.0):
    import pyloudnorm as pyln
    y = filt(y, "high", 25, order=2)
    meter = pyln.Meter(SR)
    for _ in range(3):
        lufs = meter.integrated_loudness(y.T)
        y = y * 10 ** ((target_lufs - lufs) / 20)
        y = np.tanh(y * 1.1) / 1.1  # saturation douce / glue
        y = limiter(y, -2.6)
    # crete vraie (sur-echantillonnage x4) <= -1 dBTP
    from scipy.signal import resample_poly
    tp = np.max(np.abs(resample_poly(y, 4, 1, axis=-1)))
    y = y * min(1.0, 10 ** (-1.0 / 20) / tp)
    return y.astype(np.float32)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--bpm", type=float, default=115)
    ap.add_argument("--drums", default="iced", help="mot-cle du fichier source de la batterie")
    ap.add_argument("--main", default=None, help="mot-cle du sample principal (couplets)")
    ap.add_argument("--hook", default=None, help="mot-cle du sample du refrain")
    ap.add_argument("--no-key-match", action="store_true")
    ap.add_argument("--exclude", action="append", default=[], help="mot-cle d'un fichier a ignorer")
    ap.add_argument("--tempo", action="append", default=[], help="forcer un tempo : mot-cle=BPM")
    ap.add_argument("--bars", action="append", default=[], help="longueur de boucle : mot-cle=4|8|16")
    ap.add_argument("--start", action="append", default=[], help="debut de boucle dans l'original : mot-cle=secondes")
    ap.add_argument("--shift", action="append", default=[], help="transposition forcee : mot-cle=demi-tons")
    ap.add_argument("--loudest", action="append", default=[], help="mot-cle : prendre la phrase la plus forte (motif ponctuel)")
    args = ap.parse_args()
    # Choix par defaut pour ce morceau (surchargeables en ligne de commande)
    bars_kw = {"d.r.e": 4, "c.r.e.a.m": 4, "ego": 8, "worst": 2}
    start_kw = {"d.r.e": 0.04}          # riff de piano de l'intro de Still D.R.E. (avant la batterie)
    loud_kw = {"worst"}                 # phrases de synthe espacees : on prend la plus forte
    shift_kw = {"d.r.e": 1}             # Still D.R.E. monte d'un demi-ton (meme tonalite que Shook Ones)
    disguise_kw = {"d.r.e"}             # couleur lo-fi pour le rendre moins reconnaissable
    bars_kw.update({k.lower(): int(v) for k, v in (b.rsplit("=", 1) for b in args.bars)})
    start_kw.update({k.lower(): float(v) for k, v in (b.rsplit("=", 1) for b in args.start)})
    loud_kw |= {k.lower() for k in args.loudest}
    shift_kw.update({k.lower(): int(v) for k, v in (b.rsplit("=", 1) for b in args.shift)})
    kw_get = lambda d, p: next((v for k, v in d.items() if k in p.name.lower()), None)

    bpm = args.bpm
    out = Path(args.out)
    cache = out / "_cache"
    import shutil
    for sub_dir in ("loops", "stems"):
        shutil.rmtree(out / sub_dir, ignore_errors=True)
    files = sorted(p for p in Path(args.samples).iterdir() if p.suffix.lower() in AUDIO_EXT)
    files = [p for p in files if not any(k.lower() in p.name.lower() for k in args.exclude)]
    if not files:
        sys.exit(f"Aucun fichier audio dans {args.samples}")
    match = lambda kw: next((p for p in files if kw and kw.lower() in p.stem.lower().replace("_", " ").replace("-", " ")), None)
    drum_file = match(args.drums) or match("iced tea")
    if not drum_file:
        sys.exit("Sample de batterie introuvable (nom contenant 'iced').")
    melodic = [p for p in files if p != drum_file]
    main_file = match(args.main) or (melodic[0] if melodic else drum_file)
    hook_file = match(args.hook) or next((p for p in melodic if p != main_file), main_file)
    extras = [p for p in melodic if p not in (main_file, hook_file)]
    log("batterie :", drum_file.name, "| principal :", main_file.name, "| refrain :", hook_file.name,
        "| extras :", [p.name for p in extras])

    overrides = {}
    for t in args.tempo:
        kw, v = t.rsplit("=", 1)
        f = match(kw)
        if f:
            overrides[f.name] = float(v)
    report = {"bpm": bpm, "samples": {}}
    data = {}
    for p in files:
        y = load_stereo(p)
        if p == drum_file:
            g = overrides.get(p.name) or estimate_tempo(y.mean(0))
            stems0 = demucs_split(y, cache, f"{p.stem}_orig")
            dr = stems0["drums"]
            src_bpm, first = drum_grid(dr.mean(0), g)
            if p.name in overrides:
                src_bpm = overrides[p.name]
            ratio = bpm / src_bpm
            log(f"{p.name}: batterie {src_bpm:.2f} BPM, 1er temps a {first:.3f}s -> re-decoupe a {bpm} BPM")
            y = reslice(dr, src_bpm, first, bpm)
            stems = {"drums": y, "bass": np.zeros_like(y), "vocals": np.zeros_like(y), "other": np.zeros_like(y)}
            downbeats = np.arange(0, y.shape[1] / SR - bar_seconds(bpm), bar_seconds(bpm))
            data[p] = dict(y=y, stems=stems, downbeats=downbeats, key=(0, "min"), ratio=ratio)
            report["samples"][p.name] = {"tempo_original": round(src_bpm, 2), "methode": "re-decoupe double-croche"}
            continue
        src_bpm = overrides.get(p.name) or estimate_tempo(y.mean(0))
        ratio = bpm / src_bpm
        log(f"{p.name}: {src_bpm:.1f} BPM -> x{ratio:.3f}")
        y = rubberband(y, tempo=ratio)
        stems = demucs_split(y, cache, f"{p.stem}_{ratio:.4f}")
        downbeats, _ = find_downbeats(y.mean(0), bpm)
        root, mode = detect_key((stems["other"] + stems["bass"] + 0.5 * stems["vocals"]).mean(0))
        data[p] = dict(y=y, stems=stems, downbeats=downbeats, key=(root, mode), ratio=ratio)
        report["samples"][p.name] = {"tempo_original": round(src_bpm, 2), "ratio": round(ratio, 4),
                                     "tonalite": f"{NOTE_NAMES[root]} {mode}"}

    # ---- Batterie : Iced Tea, boucle de 4 mesures
    d = data[drum_file]
    drum_loop, t0, dbars = best_loop(d["stems"]["drums"], d["downbeats"], bpm, prefer=4)
    report["batterie"] = {"source": drum_file.name, "debut_s_apres_calage": round(t0, 3), "mesures": dbars}

    # ---- Boucles melodiques (sans batterie, sans basse d'origine -> place au sub)
    key_root, key_mode = data[main_file]["key"]
    loops = {}
    roles = [("main", main_file), ("hook", hook_file)] + [(f"extra{i}", e) for i, e in enumerate(extras)]
    for role, p in roles:
        st = data[p]["stems"]
        musical = st["other"] + st["vocals"] + 0.35 * filt(st["bass"], "high", 140)
        want_bars = kw_get(bars_kw, p)
        t_start = kw_get(start_kw, p)
        is_phrase = any(k in p.name.lower() for k in loud_kw)
        if t_start is not None or is_phrase:
            bars = want_bars or 4
            n = int(round(bars * bar_seconds(bpm) * SR))
            if t_start is not None:
                t = t_start / data[p]["ratio"]
            else:
                db = [x for x in data[p]["downbeats"] if (x * SR + n) < musical.shape[1]]
                t = max(db, key=lambda x: np.mean(musical[:, int(x * SR): int(x * SR) + n] ** 2))
            s = int(round(t * SR))
            lp = musical[:, s: s + n]
            lp = fade(np.pad(lp, ((0, 0), (0, n - lp.shape[1]))), 3, 8 if not is_phrase else 60)
        else:
            lp, t, bars = best_loop(musical, data[p]["downbeats"], bpm, prefer=want_bars)
        s, n = int(round(t * SR)), lp.shape[1]
        bass_lp = st["bass"][:, s: s + n]
        bass_lp = np.pad(bass_lp, ((0, 0), (0, n - bass_lp.shape[1])))
        harm = bass_lp if np.sqrt(np.mean(bass_lp ** 2)) > 3e-3 else filt(lp, "low", 400)
        forced = kw_get(shift_kw, p)
        if forced is not None and role != "main":
            shift, cons = forced, float(np.dot(np.roll(chroma_vec(filt(lp, "high", 110)), forced), ref_chroma))
        elif args.no_key_match or role == "main":
            shift, cons = 0, 1.0
            ref_chroma = chroma_vec(filt(lp, "high", 110))
        elif is_phrase and "hook" in loops:
            # motif pose sur les refrains : on l'accorde sur la boucle du refrain
            shift, cons = best_shift(filt(lp, "high", 110), chroma_vec(loops["hook"]["audio"]))
        else:
            shift, cons = best_shift(filt(lp, "high", 110), ref_chroma)
        if shift:
            lp = rubberband(lp, semitones=shift)[:, :n]
        lp = filt(lp, "high", 110)
        if any(k in p.name.lower() for k in disguise_kw):
            save(out / "loops" / f"{role}_{p.stem}_{bars}mes_brut.wav", lp)  # version sans effet
            lp = disguise(lp, bpm, bars)
        roots = [(r + shift) % 12 for r in bass_roots_per_bar(harm, bars, key_root)]
        loops[role] = dict(audio=lp, bars=bars, roots=roots, file=p, shift=shift, cons=cons, phrase=is_phrase)
        report.setdefault("boucles", {})[role] = {
            "source": p.name, "mesures": bars, "debut_s_apres_calage": round(t, 3),
            "debut_s_dans_original": round(t * data[p]["ratio"], 3),
            "transposition_demi_tons": shift, "consonance_avec_principal": round(cons, 3), "notes_sub": [NOTE_NAMES[r] for r in roots]}
        save(out / "loops" / f"{role}_{p.stem}_{bars}mes.wav", lp)
    save(out / "loops" / f"drums_{drum_file.stem}_{dbars}mes.wav", drum_loop)

    # ---- Sub bass : suit l'harmonie de chaque boucle, calee sur les kicks d'Iced Tea
    kicks1 = kick_grid(drum_loop, bpm, dbars)
    subs = {}
    for role, lpd in loops.items():
        nb = lpd["bars"]
        ks = [k + 16 * dbars * r for r in range(int(np.ceil(nb / dbars))) for k in kicks1]
        subs[role] = synth_sub(lpd["roots"], [k for k in ks if k < 16 * nb], bpm, nb)
        save(out / "loops" / f"sub_{role}.wav", subs[role])
    report["sub"] = {"kicks_doubles_croches": kicks1}

    # ---- Arrangement
    def R(kw):
        kw = kw.lower()
        return next((r for r, v in loops.items() if kw in v["file"].stem.lower()), None)
    dre, cream, ego, worst = R("d.r.e"), R("c.r.e.a.m"), R("ego"), R("worst")
    lead = dre or cream or "hook"
    shook = "main"
    # Chaque section : batterie (True/False/"half"), sub (role suivi), cut_end (temps de silence
    # batterie+sub en fin de section), couches = (role, gain, options)
    #   in="hp"   : la boucle s'ouvre (filtre passe-haut qui descend) sur la 1re mesure
    #   in="lp"   : ouverture progressive d'un passe-bas sur toute la section
    #   out="lp"  : la boucle se referme (passe-bas qui descend) sur la derniere mesure
    #   chop=(N,k): on coupe les k derniers temps toutes les N mesures (respiration)
    #   cut=k     : la boucle s'arrete k temps avant la fin de la section
    #   at=[...]  : motif ponctuel (pas de boucle) pose sur ces mesures
    #   bars=(a,b): couche active seulement de la mesure a a b
    #   fade="out": fondu de sortie sur la section
    S = lambda name, bars, drums, sub, layers, cut_end=0: dict(name=name, bars=bars, drums=drums, sub=sub,
                                                              layers=[l for l in layers if l[0]], cut_end=cut_end)
    sections = [
        S("intro", 8, False, None, [(lead, 0.85, dict(in_="lp", out="throw")), (worst, 1.0, dict(at=[4]))]),
        S("couplet1", 16, True, shook, [(shook, 0.8, dict(in_="swell", chop=(8, 2), out="throw"))]),
        S("refrain1", 8, True, lead, [(lead, 1.0, dict(in_="swell", out="throw")), (worst, 1.0, dict(at=[0, 4]))]),
        S("couplet2", 16, True, shook, [(shook, 0.8, dict(in_="swell", chop=(4, 1), out="throw")),
                                         (cream, 0.35, dict(bars=(8, 16), in_="swell2", out="throw"))]),
        S("refrain2", 8, True, lead, [(lead, 1.0, dict(in_="swell", out="throw")), (worst, 1.0, dict(at=[0, 4]))]),
        S("pont", 8, "filtered4", ego or lead, [(ego or lead, 0.8, dict(in_="swell", out="throw")), (worst, 0.9, dict(at=[4]))]),
        S("refrain3", 8, True, lead, [(lead, 1.0, dict(in_="swell")), (worst, 1.0, dict(at=[0, 4]))]),
        S("outro", 8, "fadeout", None, [(lead, 0.85, dict(out="close", fade="out")), (worst, 0.8, dict(at=[0]))]),
    ]
    B = int(round(bar_seconds(bpm) * SR))
    beat = B // 4
    total = sum(s["bars"] for s in sections) * B + 4 * B  # queue de reverb/phrases
    tracks = {k: np.zeros((2, total), np.float32) for k in ["drums", "sub"] + list(loops)}
    drum_n = normalize_rms(drum_loop, -14)
    loop_n = {}
    for k, v in loops.items():
        if v["phrase"]:  # motif : normalise sur la partie jouee, sans plafond (fichier source tres faible)
            a_ = v["audio"]; act = np.abs(a_).max(0) > 0.1 * np.abs(a_).max()
            loop_n[k] = a_ * (10 ** (-17 / 20) / (np.sqrt(np.mean(a_[:, act] ** 2)) + 1e-9))
        else:
            loop_n[k] = normalize_rms(v["audio"], -18)
    sub_n = {k: normalize_rms(v, -17) for k, v in subs.items()}

    def gate(n, ranges):
        g = np.ones(n, np.float32); r = int(0.006 * SR)
        for s0, s1 in ranges:
            s0, s1 = max(0, s0), min(n, s1)
            if s1 <= s0:
                continue
            g[s0:s1] = 0
            a0 = max(0, s0 - r); g[a0:s0] = np.minimum(g[a0:s0], np.linspace(1, 0, s0 - a0))
            b1 = min(n, s1 + r); g[s1:b1] = np.minimum(g[s1:b1], np.linspace(0, 1, b1 - s1))
        return g

    kick_samples = []
    pos = 0
    marks = []
    for sec in sections:
        bars, n = sec["bars"], sec["bars"] * B
        cut_rng = [(n - sec["cut_end"] * beat, n)] if sec["cut_end"] else []
        dr = sec["drums"]
        if dr:
            d0, d1 = (4 * B, n) if dr == "half" else (0, 4 * B) if dr == "first4" else (0, n)
            dseg = np.zeros((2, n), np.float32)
            dseg[:, d0:d1] = tile(drum_n, d1 - d0)
            if dr == "filtered4":  # le beat continue, etouffe, puis s'ouvre
                dseg[:, : 4 * B] = sweep(dseg[:, : 4 * B], "low", 400, 900) * 0.8
                dseg[:, 3 * B: 4 * B] = sweep(dseg[:, 3 * B: 4 * B], "low", 900, 16000, curve=3)
            if dr == "fadeout":
                dseg *= np.concatenate([np.ones(4 * B), np.linspace(1, 0, n - 4 * B) ** 1.5])
            dseg *= gate(n, cut_rng)
            tracks["drums"][:, pos: pos + n] += dseg
            for r in range(int(np.ceil(bars / dbars))):
                for k in kicks1:
                    o = (r * dbars * 16 + k) * B // 16
                    if d0 <= o < d1 and not any(a0 <= o < a1 for a0, a1 in cut_rng):
                        kick_samples.append(pos + o)
        for role, g, o in sec["layers"]:
            if role not in loop_n:
                continue
            src_l = loop_n[role]
            if "at" in o:  # motif ponctuel
                for bi in o["at"]:
                    s0 = pos + bi * B
                    m = min(src_l.shape[1], total - s0)
                    tracks[role][:, s0: s0 + m] += src_l[:, :m] * g
                continue
            seg = tile(src_l, n) * g
            if "bars" in o:
                a0, a1 = o["bars"]
                seg[:, : a0 * B] = 0; seg[:, a1 * B:] = 0
                first = a0
            else:
                first = 0
            if o.get("in_") in ("swell", "swell2"):  # ouverture douce : passe-bas qui s'ouvre + volume qui monte
                L = B * (2 if o["in_"] == "swell2" else 1)
                a0 = first * B
                seg[:, a0: a0 + L] = sweep(seg[:, a0: a0 + L], "low", 350, 16000, curve=1.8) * np.linspace(0.15, 1, L) ** 1.2
            if o.get("in_") == "hp":
                L = B
                seg[:, first * B: first * B + L] = sweep(seg[:, first * B: first * B + L], "high", 1500, 60)
            if o.get("in_") == "lp":
                seg = sweep(seg, "low", 500, 16000, curve=2.0)
            if o.get("out") == "lp":
                seg[:, n - B:] = sweep(seg[:, n - B:], "low", 12000, 350)
            if o.get("out") == "throw":  # fermeture + echo dub qui deborde sur la section suivante
                tail = echo_throw(seg[:, n - 2 * beat: n - beat], bpm, beats=1)
                seg[:, n - B:] = sweep(seg[:, n - B:], "low", 14000, 600, curve=0.7) * np.linspace(1, 0.0, B) ** 0.8
                m = min(tail.shape[1], total - (pos + n - beat))
                tracks[role][:, pos + n - beat: pos + n - beat + m] += tail[:, :m] * g
            if o.get("out") == "close":
                seg = sweep(seg, "low", 14000, 300, curve=1.5)
            if o.get("fade") == "out":
                seg *= np.linspace(1, 0, n) ** 1.3
            rng = list(cut_rng) if role != lead or sec["name"] != "intro" else []
            if "chop" in o:
                N, k = o["chop"]
                rng += [((i + 1) * N * B - k * beat, (i + 1) * N * B) for i in range(bars // N - 1)]
            if "cut" in o:
                rng.append((n - o["cut"] * beat, n))
            seg *= gate(n, rng)
            tracks[role][:, pos: pos + n] += seg
        if sec["sub"]:
            sseg = tile(sub_n[sec["sub"]], n)
            if dr == "half":
                sseg[:, : 4 * B] *= 0
            tracks["sub"][:, pos: pos + n] += sseg * gate(n, cut_rng)
        marks.append({"section": sec["name"], "mesures": bars, "debut_s": round(pos / SR, 2),
                      "couches": [f'{loops[r]["file"].name} ({g}, {o})' for r, g, o in sec["layers"] if r in loops]
                      + ([f"batterie Iced Tea ({dr})"] if dr else []) + ([f"sub ({sec['sub']})"] if sec["sub"] else []),
                      "coupure_fin_temps": sec["cut_end"]})
        pos += n
    # retirer la queue inutile
    end = pos + 2 * B
    tracks = {k: v[:, :end] for k, v in tracks.items()}
    total = end
    tracks["sub"] = sidechain(tracks["sub"], kick_samples, depth=0.35, release=0.08)
    for k in loops:
        tracks[k] = sidechain(tracks[k], kick_samples, depth=0.25, release=0.15)
    mix = tracks["drums"] * 1.0 + tracks["sub"] * 0.9 + sum(tracks[k] * 0.8 for k in loops)
    gain = 1 / (np.max(np.abs(mix)) + 1e-9)
    final = master(mix)
    for k, v in tracks.items():
        name = k if k in ("drums", "sub") else f"{k}_{loops[k]['file'].stem}"
        coef = 1.0 if k == "drums" else 0.9 if k == "sub" else 0.8  # memes coefficients que le mix
        save(out / "stems" / f"{name}.wav", v * coef * gain * 0.89)
    save(out / "morceau_115bpm.wav", final)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "morceau_115bpm.wav"), "-b:a", "320k",
                    str(out / "morceau_115bpm.mp3")], check=True)
    report["structure"] = marks
    report["duree_s"] = round(total / SR, 1)
    (out / "rapport.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log("OK ->", out / "morceau_115bpm.wav", f"({total / SR:.1f} s)")


if __name__ == "__main__":
    main()
