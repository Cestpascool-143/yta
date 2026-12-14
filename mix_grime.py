#!/usr/bin/env python3
"""
Mix + master facon grime UK a partir des stems de out105/stems (leur somme = mix brut).

Batterie : attaques renforcees (transient shaper), caisse claire qui claque (200 Hz corps + 5 kHz),
           compression parallele, air en haut.
Sub      : mono, sature en parallele (harmoniques audibles sur petits haut-parleurs), plus present.
Musique  : (piano, nappe, choeurs, samples) passe-haut 200 Hz, creux a 350 Hz, presence 3 kHz,
           elargissement stereo, sidechain plus marque sur le kick.
Vinyle   : nettement baisse (son plus propre).
Bus      : compression de colle, graves mono sous 120 Hz, saturation legere.
Master   : courbe brillante, ecretage doux + limiteur, -8 LUFS, crete vraie -1 dBTP.

Usage : python3 mix_grime.py out105
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_track as bt  # noqa: E402

SR = bt.SR


# ----------------------------------------------------------------------------- EQ (RBJ)
def biquad(y, kind, f, gain_db=0.0, q=0.707):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / SR
    cw, sw = np.cos(w), np.sin(w)
    al = sw / (2 * q)
    if kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "lowshelf":
        sA = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * cw + sA), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sA)]
        a = [(A + 1) + (A - 1) * cw + sA, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sA]
    elif kind == "highshelf":
        sA = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + sA), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sA)]
        a = [(A + 1) - (A - 1) * cw + sA, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sA]
    else:
        raise ValueError(kind)
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return lfilter(b, a, y, axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- dynamique
def one_pole(x, t):
    k = np.exp(-1 / (t * SR))
    return lfilter([1 - k], [1, -k], x)


def compress(y, thr_db, ratio, attack=0.005, release=0.12, makeup_db=0.0, knee_db=6.0):
    """Compresseur (detection crete lissee, stereo liee)."""
    lvl = np.abs(y).max(0)
    lvl = maximum_filter1d(lvl, size=max(1, int(attack * SR)))
    env = one_pole(lvl, release)
    db = 20 * np.log10(env + 1e-9)
    over = db - thr_db
    gr = np.where(over <= -knee_db / 2, 0,
                  np.where(over >= knee_db / 2, over * (1 - 1 / ratio),
                           (1 - 1 / ratio) * (over + knee_db / 2) ** 2 / (2 * knee_db)))
    g = 10 ** ((makeup_db - gr) / 20)
    return (y * g).astype(np.float32), float(np.percentile(gr[db > thr_db - 20], 95)) if np.any(db > thr_db - 20) else 0.0


def transient(y, amount=0.6, fast=0.0015, slow=0.04, max_gain=2.0):
    """Renforce les attaques : gain = (env rapide / env lente)^amount."""
    a = np.abs(y).max(0)
    ef, es = one_pole(a, fast), one_pole(a, slow)
    g = np.clip((ef / (es + 1e-6)) ** amount, 0.8, max_gain)
    g = one_pole(g, 0.0008)
    return (y * g).astype(np.float32)


def width(y, side_gain_db=2.5, above=300):
    m, s = (y[0] + y[1]) / 2, (y[0] - y[1]) / 2
    s_hi = bt.filt(s, "high", above, order=2)
    s = s + (10 ** (side_gain_db / 20) - 1) * s_hi
    return np.stack([m + s, m - s]).astype(np.float32)


def mono_below(y, f=120):
    low = bt.filt(y, "low", f, order=4)
    lm = low.mean(0, keepdims=True)
    return (y - low + lm).astype(np.float32)


def soft_clip(y, ceiling=0.95):
    return (ceiling * np.tanh(y / ceiling)).astype(np.float32)


def lufs(y):
    import pyloudnorm as pyln
    return pyln.Meter(SR).integrated_loudness(y.T)


def kick_times(drums, bpm=105):
    low = bt.filt(drums.mean(0), "low", 100)
    env = one_pole(np.abs(low), 0.01)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(env, height=0.35 * env.max(), distance=int(0.18 * SR))
    return pk


# ----------------------------------------------------------------------------- main
def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "out105")
    st = {}
    for f in sorted((root / "stems").glob("*.wav")):
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        st[f.stem.split("_")[1].lower()] = y.T
    n = max(v.shape[1] for v in st.values())
    st = {k: np.pad(v, ((0, 0), (0, n - v.shape[1]))) for k, v in st.items()}
    raw = sum(st.values())
    rep = {"avant": {"lufs_mix_brut": float(round(lufs(raw), 1))}}

    # ---- batterie
    d = st["drums"]
    d = biquad(d, "lowshelf", 60, 2.0)
    d = biquad(d, "peak", 210, 1.5, q=1.2)      # corps de la caisse claire
    d = biquad(d, "peak", 450, -2.0, q=1.0)     # carton
    d = biquad(d, "peak", 5200, 3.5, q=0.9)     # claquant
    d = biquad(d, "highshelf", 11000, 2.5)     # air du charleston
    d = transient(d, amount=0.55)
    crush, gr_d = compress(d, thr_db=-30, ratio=8, attack=0.001, release=0.08)
    d = d + 0.45 * crush * (np.abs(d).max() / (np.abs(crush).max() + 1e-9))  # parallele
    d = d / (np.abs(d).max() + 1e-9) * 0.9  # plus d'ecretage : son plus propre
    kicks = kick_times(d)

    # ---- sub
    s = st["bass"].mean(0)
    sat = np.tanh(3.5 * s / (np.abs(s).max() + 1e-9))
    sat = bt.filt(bt.filt(sat, "high", 90, order=2), "low", 900, order=2)  # harmoniques 2-4
    s = s / (np.abs(s).max() + 1e-9) + 0.06 * sat  # juste assez d'harmoniques pour les petits haut-parleurs
    s = bt.filt(s, "high", 28, order=2)
    s = np.stack([s, s])

    # ---- musique
    mus_keys = [k for k in st if k not in ("drums", "bass", "fx")]
    mus = sum(st[k] for k in mus_keys)
    mus = bt.filt(mus, "high", 200, order=2)
    mus = biquad(mus, "peak", 350, -3.0, q=1.0)
    mus = biquad(mus, "peak", 250, -1.5, q=1.2)  # nettoyage du bas-medium (boue)
    mus = biquad(mus, "peak", 3000, 1.5, q=0.8)
    mus = biquad(mus, "highshelf", 9000, 1.0)
    mus = width(mus, 2.5)
    mus, gr_m = compress(mus, thr_db=-24, ratio=2.5, attack=0.01, release=0.2)

    fx = st["fx"] * 10 ** (-10 / 20) if "fx" in st else np.zeros_like(st["drums"])

    # ---- niveaux relatifs (RMS des parties actives) puis sidechain
    def rms_act(y):
        a = np.abs(y).max(0) > 1e-4
        return np.sqrt(np.mean(y[:, a] ** 2)) + 1e-9

    d = d / rms_act(d) * 10 ** (-14 / 20)
    s = s / rms_act(s) * 10 ** (-13.5 / 20)   # sub en avant (grime)
    mus = mus / rms_act(mus) * 10 ** (-17 / 20)
    fx = fx / rms_act(fx) * 10 ** (-50 / 20) if np.abs(fx).max() > 0 else fx
    s = bt.sidechain(s, kicks, depth=0.45, release=0.07)
    mus = bt.sidechain(mus, kicks, depth=0.3, release=0.12)

    # ---- bus
    bus = d + s + mus + fx
    bus = mono_below(bus, 120)
    bus, gr_bus = compress(bus, thr_db=-12, ratio=2, attack=0.01, release=0.1)
    pk = np.abs(bus).max() + 1e-9
    # (saturation de bus retiree : moins de grain)

    # ---- master
    m = biquad(bus, "lowshelf", 45, 1.0)
    m = biquad(m, "peak", 300, -1.0, q=0.8)
    m = biquad(m, "peak", 3500, 1.0, q=0.7)
    m = biquad(m, "highshelf", 12000, 1.5)
    m = bt.filt(m, "high", 22, order=2)
    target = -9.0  # un peu moins fort : moins d'ecretage, son plus propre
    for _ in range(4):
        m = m * 10 ** ((target - lufs(m)) / 20)
        m = bt.limiter(m, -1.6)
    tp = np.max(np.abs(resample_poly(m, 4, 1, axis=-1)))
    m = (m * 10 ** (-1 / 20) / tp).astype(np.float32)  # crete vraie exactement a -1 dBTP

    out = root / "grime"
    out.mkdir(exist_ok=True)
    wav = out / "morceau_105bpm_grime_master.wav"
    sf.write(str(wav), m.T, SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-b:a", "320k",
                    str(out / "morceau_105bpm_grime_master.mp3")], check=True)
    # stems mixes (avant master) pour Koala
    gain = 0.89 / (np.abs(bus).max() + 1e-9)
    for name, y in (("S1_DRUMS_grime", d), ("S2_BASS_sub_grime", s), ("S3_MUSIQUE_grime", mus)):
        sf.write(str(out / f"{name}_105.wav"), np.clip(y * gain, -1, 1).T, SR, subtype="PCM_16")

    tp_db = 20 * np.log10(np.max(np.abs(resample_poly(m, 4, 1, axis=-1))))
    rep["apres"] = {"lufs": float(round(lufs(m), 1)), "crete_vraie_dbtp": float(round(tp_db, 2)),
                    "reduction_gain_bus_db_p95": float(round(gr_bus, 1)), "kicks_detectes": int(len(kicks))}
    # equilibre spectral avant / apres
    def bands(y):
        mm = y.mean(0)
        sp = np.abs(np.fft.rfft(mm[: SR * 60 * 2]))
        fr = np.fft.rfftfreq(len(mm[: SR * 60 * 2]), 1 / SR)
        e = lambda a, b: 10 * np.log10(np.sum(sp[(fr >= a) & (fr < b)] ** 2) + 1e-9)
        tot = 10 * np.log10(np.sum(sp ** 2))
        return {k: float(round(e(a, b) - tot, 1)) for k, (a, b) in
                {"sub_30-80": (30, 80), "grave_80-250": (80, 250), "medium_250-2k": (250, 2000),
                 "presence_2-6k": (2000, 6000), "aigu_6-16k": (6000, 16000)}.items()}
    rep["spectre_avant_db"] = bands(raw)
    rep["spectre_apres_db"] = bands(m)
    (out / "rapport_mix.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
