#!/usr/bin/env python3
"""
Ajoute les dernieres boucles Still D.R.E. par-dessus un morceau existant (greenfield, 105 BPM, Fa mineur).

Chaine d'effets de chaque couche ajoutee :
  distorsion (saturation parallele) -> filtre passe-bas resonant automatise (cut-off)
  -> compression -> reverb ; passe-haut 120 Hz (laisse le sub au morceau) et sidechain sur ses kicks.

Placement (structure du morceau : intro 8 | couplet1 24 | refrain1 12 | couplet2 24 | refrain2 12 |
pont 8 | couplet3 16 | refrain3 12 | outro 8) :
  intro     mes. 1-8   : Still D.R.E. ralenti x4 (propre), le filtre s'ouvre
  couplet1  mes. 9-24  : Still D.R.E. ralenti x4, sous la boucle existante, cut-off qui ondule
  pont      mes. 5-8   : Still D.R.E. mi-vitesse crush/sale, montee du filtre vers le couplet 3
  couplet3  mes. 1-16  : Still D.R.E. ralenti x4, cut-off qui ondule
  outro     mes. 1-8   : Still D.R.E. ralenti x4, le filtre se referme

Usage : python3 greenfield_add.py greenfield/greenfield_morceau_105bpm.mp3 greenfield/
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_track as bt  # noqa: E402
from compose_original import reso_lowpass  # noqa: E402
from mix_grime import compress, lufs  # noqa: E402

SR = bt.SR
BPM = 105
B = int(round(bt.bar_seconds(BPM) * SR))
SECTIONS = [("intro", 8), ("couplet1", 24), ("refrain1", 12), ("couplet2", 24), ("refrain2", 12),
            ("pont", 8), ("couplet3", 16), ("refrain3", 12), ("outro", 8)]
LOOPS = {
    "deep": "out105/loops/SAMPLE_STILLDRE_16bars_105_Fm.wav",                         # ralenti x4, propre
    "dirty": "out105/fx/SAMPLE_STILLDRE_halfspeed_crush_dirty_16bars_105_Fm.wav",     # mi-vitesse x2, crush
}
# (boucle, section, mesure de depart (0 = 1re), nb de mesures, automation du cut-off, ecart sous le morceau en dB)
PLACES = [
    ("deep", "intro", 0, 8, "open", 1),
    ("deep", "couplet1", 8, 16, "wave", 3),
    ("dirty", "pont", 4, 4, "rise", 2),
    ("deep", "couplet3", 0, 16, "wave", 3),
    ("deep", "outro", 0, 8, "close", 2),
]


def cutoff(n, mode):
    t = np.arange(n) / n
    if mode == "open":
        return 300 * (5000 / 300) ** (t ** 1.5)
    if mode == "close":
        return 5000 * (250 / 5000) ** t
    if mode == "rise":
        return 400 * (9000 / 400) ** (t ** 2)
    lfo = 2 ** (0.6 * np.sin(2 * np.pi * np.arange(n) / (4 * B) - np.pi / 2))  # 1 cycle / 4 mesures
    ramp = np.clip(t / 0.25, 0, 1)
    return (700 + 2300 * ramp) * lfo


def distort(y, drive=3.0, mix=0.4):
    pk = np.abs(y).max() + 1e-9
    d = np.tanh(drive * y / pk) / np.tanh(drive) * pk
    return (1 - mix) * y + mix * d


def kicks_of(track):
    low = bt.filt(track.mean(0), "low", 100)
    env = np.abs(low)
    from scipy.signal import lfilter
    k = np.exp(-1 / (0.01 * SR))
    env = lfilter([1 - k], [1, -k], env)
    pk, _ = find_peaks(env, height=0.35 * env.max(), distance=int(0.18 * SR))
    return pk


def rms(y):
    a = np.abs(y).max(0) > 1e-4
    return float(np.sqrt(np.mean(y[:, a] ** 2))) + 1e-9 if a.any() else 1e-9


def main():
    src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    track = bt.load_stereo(str(src))
    n_total = track.shape[1]
    # calage : debut de grille (decalage d'encodage MP3) mesure par correlation avec la version d'origine
    offset = int(round(0.003 * SR))
    starts, b0 = {}, 0
    for name, nb in SECTIONS:
        starts[name] = offset + b0 * B
        b0 += nb
    kicks = kicks_of(track)
    add = np.zeros_like(track)
    rep = []
    loops = {k: bt.load_stereo(v) for k, v in LOOPS.items()}
    for key, where, bar, nbars, mode, under in PLACES:
        n = nbars * B
        a = starts[where] + bar * B
        x = bt.tile(loops[key], n)
        x = bt.filt(x, "high", 120, order=2)
        x = distort(x, drive=3.0 if key == "deep" else 2.0, mix=0.45 if key == "deep" else 0.25)
        x = reso_lowpass(x, cutoff(n, mode), q=2.5)
        x, _ = compress(x, thr_db=20 * np.log10(np.abs(x).max() + 1e-9) - 12, ratio=3, attack=0.008, release=0.15)
        x = bt.fade(x, 20, 400)
        # niveau : sous le morceau de 'under' dB (RMS de la meme zone)
        x = x * (rms(track[:, a: a + n]) * 10 ** (-under / 20) / rms(x))
        x = bt.reverb(x, wet=0.28, seconds=2.2)
        m = min(x.shape[1], n_total - a)
        add[:, a: a + m] += x[:, :m]
        rep.append({"boucle": key, "section": where, "mesure": bar + 1, "mesures": nbars, "cutoff": mode,
                    "sous_le_morceau_dB": under, "debut_s": round(a / SR, 2)})
    add = bt.sidechain(add, kicks, depth=0.2, release=0.1)
    mix = track + add
    # master : meme sonie que l'original, limiteur sans ecretage, crete vraie -1 dBTP
    target = lufs(track)
    m = mix * 10 ** ((target - lufs(mix)) / 20)
    m = bt.limiter(m, -1.4)
    tp = np.max(np.abs(resample_poly(m, 4, 1, axis=-1)))
    m = (m * min(1.0, 10 ** (-1 / 20) / tp)).astype(np.float32)

    outdir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    sf.write(str(outdir / f"{stem}_samples.wav"), m.T, SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(outdir / f"{stem}_samples.wav"), "-b:a", "320k",
                    str(outdir / f"{stem}_samples.mp3")], check=True)
    g = float(np.abs(m).max() / (np.abs(mix).max() + 1e-9))
    sf.write(str(outdir / "STEM_samples_ajoutes_105.wav"), np.clip(add * g, -1, 1).T, SR, subtype="PCM_16")
    info = {"sonie_origine_LUFS": round(float(target), 1), "sonie_finale_LUFS": round(float(lufs(m)), 1),
            "crete_vraie_dBTP": round(float(20 * np.log10(np.max(np.abs(resample_poly(m, 4, 1, axis=-1))))), 2),
            "kicks_detectes": int(len(kicks)), "ajouts": rep}
    (outdir / "rapport_ajouts.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
