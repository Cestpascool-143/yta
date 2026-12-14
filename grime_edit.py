"""
Edit grime (140 BPM) du morceau greenfield + samples Still D.R.E.

- separe le mix (Demucs) : on garde la musique (other + vocals), on jette batterie et basse d'origine
- accelere la musique de 105 a 140 BPM sans changer la tonalite (Fa mineur, rubberband)
- nouvelle batterie grime a partir des one-shots Iced Tea : kick sec, snare sur le 3e temps,
  charleston en croches avec roulements (doubles et triolets), clap synthetique colle a la snare
- basse "eskibeat" : carre filtre + sub sinus, stabs syncopes sur la fondamentale, chute de pitch en fin de phrase
- edits : intro filtree sans kick, arrets avant les refrains, pont en half-time, rewinds ("reload")
- mix/master grime : transitoires, compression, mono sous 120 Hz, sidechain, -9 LUFS, -1 dBTP

Usage :
  python3 grime_edit.py [entree] [dossier_sortie]                      (mix greenfield separe par Demucs)
  python3 grime_edit.py --stems out105_sansdre/stems [dossier_sortie]  (musique sans Still D.R.E. d'origine,
                                                                        remplace par le sample ralenti)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import build_track as bt
from compose_original import ROOT, VERSE, HOOK, BRIDGE, reso_lowpass
from mix_grime import compress, transient, mono_below, width, lufs
from greenfield_add import distort

SR = bt.SR
SRC_BPM, BPM = 105, 140
OFFSET = 0.003                                   # debut de la grille dans le morceau source (s)
B = int(round(bt.bar_seconds(BPM) * SR))
S16 = B / 16
SECTIONS = [("intro", 8, VERSE), ("couplet1", 24, VERSE), ("refrain1", 12, HOOK), ("couplet2", 24, VERSE),
            ("refrain2", 12, HOOK), ("pont", 8, BRIDGE), ("couplet3", 16, VERSE), ("refrain3", 12, HOOK),
            ("outro", 8, VERSE)]
NBARS = sum(s[1] for s in SECTIONS)
ONESHOTS = Path("out105/pack/2_SAMPLES")
# rewinds : (section, mesure) -> la mesure est remplacee par un rembobinage des 2 mesures precedentes
REWINDS = [("refrain1", 11), ("refrain2", 11)]
# sample Still D.R.E. ralenti (mi-vitesse, ton plus bas), recale a 140 BPM
SLOW = {"propre": "out105/fx/SAMPLE_STILLDRE_halfspeed_propre_16bars_105_Fm.wav",
        "dirty": "out105/fx/SAMPLE_STILLDRE_halfspeed_crush_dirty_16bars_105_Fm.wav"}
# (version, section, mesure de depart, nb de mesures, cut-off, ecart sous la musique en dB)
SLOW_PLACES = [("propre", "intro", 4, 4, "open", 3), ("propre", "couplet1", 0, 24, "wave", 1),
               ("dirty", "pont", 4, 4, "rise", 2), ("propre", "couplet3", 0, 16, "wave", 1),
               ("propre", "outro", 0, 6, "close", 3)]


def slow_cutoff(n, mode):
    t = np.arange(n) / n
    if mode == "open":
        return 300 * (6000 / 300) ** (t ** 1.5)
    if mode == "close":
        return 6000 * (250 / 6000) ** t
    if mode == "rise":
        return 400 * (9000 / 400) ** (t ** 2)
    lfo = 2 ** (0.6 * np.sin(2 * np.pi * np.arange(n) / (4 * B) - np.pi / 2))
    return (900 + 2600 * np.clip(t / 0.2, 0, 1)) * lfo


def slow_layer(mus, n):
    """Sample ralenti : HPF, distorsion, cut-off resonant, compression, reverb ; niveau cale sur la musique."""
    loops = {k: bt.rubberband(bt.load_stereo(v), tempo=BPM / SRC_BPM)[:, :16 * B] for k, v in SLOW.items()}
    out = np.zeros((2, n), np.float32)
    for key, sec, bar, nb, mode, under in SLOW_PLACES:
        ln = nb * B
        a = (bar_start(sec) + bar) * B
        x = bt.tile(loops[key], ln)
        x = bt.filt(x, "high", 110, order=2)
        x = distort(x, drive=2.5 if key == "propre" else 1.8, mix=0.35 if key == "propre" else 0.2)
        x = reso_lowpass(x, slow_cutoff(ln, mode), q=2.2)
        x, _ = compress(x, thr_db=20 * np.log10(np.abs(x).max() + 1e-9) - 12, ratio=3, attack=0.008, release=0.15)
        x = bt.fade(x, 20, 300)
        ref = mus[:, a:a + ln]
        r = np.sqrt(np.mean(ref ** 2)) + 1e-9
        x = x * (r * 10 ** (-under / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-9))
        x = bt.reverb(x, wet=0.25, seconds=2.0)
        m = min(x.shape[1], n - a)
        out[:, a:a + m] += x[:, :m]
    return out


def section_bars():
    out, b = [], 0
    for name, nb, prog in SECTIONS:
        for i in range(nb):
            out.append((name, i, nb, prog[i % 4]))
        b += nb
    return out


def bar_start(name):
    b = 0
    for n, nb, _ in SECTIONS:
        if n == name:
            return b
        b += nb
    raise KeyError(name)


# ----------------------------------------------------------------------------- sons
def oneshot(name):
    y = bt.load_stereo(ONESHOTS / f"ONESHOT_{name}_IcedTea.wav").mean(0)
    return y / (np.abs(y).max() + 1e-9)


def clap():
    rng = np.random.default_rng(11)
    n = int(0.18 * SR)
    t = np.arange(n) / SR
    env = np.zeros(n)
    for d in (0.0, 0.009, 0.019):                # 3 claquements rapproches
        k = t >= d
        env[k] += np.exp(-(t[k] - d) / (0.006 if d < 0.019 else 0.05))
    y = bt.filt(rng.standard_normal(n), "band", (900, 4500), order=2) * env
    return (y / np.abs(y).max()).astype(np.float32)


def hit(track, y, pos, gain=1.0):
    s = int(round(pos))
    if s >= track.shape[-1]:
        return
    e = min(s + len(y), track.shape[-1])
    track[s:e] += gain * y[: e - s]


def drums_bus(bars, n):
    kick, snare, hat, clp = oneshot("KICK"), oneshot("SNARE"), oneshot("HAT"), clap()
    hat = bt.filt(hat, "high", 5000, order=2)
    K, S, H = (np.zeros(n, np.float32) for _ in range(3))
    kicks = []
    for b, (sec, i, nb, _) in enumerate(bars):
        t0 = b * B
        last = i == nb - 1
        if sec == "outro" and i >= 6:
            continue
        # --- kick
        if sec in ("intro", "pont"):
            ks = []
        elif sec.startswith("refrain"):
            ks = [0, 3, 10] if i % 2 == 0 else [0, 6, 10, 14]
        else:
            ks = [0, 11] if i % 2 == 0 else [0, 6, 10]
        if last and sec.startswith("couplet"):
            ks = [0]                                     # arret avant le refrain
        for k in ks:
            hit(K, kick, t0 + k * S16, 1.0)
            kicks.append(t0 + k * S16)
        # --- snare (+ clap) sur le 3e temps
        if sec == "intro" and i < 4:
            pass
        elif sec == "pont" and i % 2 == 1:
            pass
        elif last and sec.startswith("couplet"):
            pass
        else:
            hit(S, snare, t0 + 8 * S16, 0.9)
            hit(S, clp, t0 + 8 * S16 + 0.002 * SR, 0.45)
            if i % 4 == 3 and sec != "pont":
                hit(S, snare, t0 + 15 * S16, 0.35)       # ghost avant la mesure suivante
        # --- charleston
        if sec == "pont" and i < 4:
            continue
        if last and sec.startswith("couplet"):
            steps = [(s, 0.5) for s in range(0, 8, 2)]
        else:
            steps = [(s, 0.8 if s % 4 == 0 else 0.5) for s in range(0, 16, 2)]
            if i % 8 == 7:                                # roulement en triolets sur le 4e temps
                steps = [s for s in steps if s[0] < 12] + [(12 + j * 4 / 6, 0.35 + 0.08 * j) for j in range(6)]
            elif i % 4 == 3:                              # roulement en doubles
                steps += [(13, 0.35), (15, 0.4)]
        for s, v in steps:
            hit(H, hat, t0 + s * S16, v)
    pan = lambda y, p: np.stack([y * (1 - max(p, 0)), y * (1 + min(p, 0))])
    drums = pan(K, 0) + pan(S, 0) + pan(H, 0.25) * 0.55
    return drums.astype(np.float32), np.array(kicks), K


def bass_bus(bars, n):
    """Basse eskibeat : carre filtre (octave 2) + sub sinus (octave 1)."""
    out = np.zeros(n, np.float32)
    verse_pat = [(0, 3), (3, 2), (6, 2), (10, 2), (12, 3)]
    hook_pat = [(0, 2), (3, 1), (4, 2), (7, 1), (10, 2), (12, 1), (14, 2)]
    for b, (sec, i, nb, chord) in enumerate(bars):
        if sec in ("intro",) or (sec == "outro" and i >= 4):
            continue
        if i == nb - 1 and sec.startswith("couplet"):
            pat = [(0, 4)]
        elif sec == "pont":
            pat = [(0, 14)]
        else:
            pat = hook_pat if sec.startswith("refrain") else verse_pat
        pc = ROOT[chord]
        midi = 24 + pc if pc >= 4 else 36 + pc
        for j, (st, ln) in enumerate(pat):
            dur = int(ln * S16)
            t = np.arange(dur) / SR
            f = bt.librosa.midi_to_hz(midi + (12 if (j % 3 == 2 and sec.startswith("refrain")) else 0))
            drop = (i % 4 == 3 and j == len(pat) - 1)     # chute de pitch en fin de phrase
            freq = f * (2 ** (-np.linspace(0, 1, dur) ** 2 * 12 / 12) if drop else np.ones(dur))
            ph = 2 * np.pi * np.cumsum(freq) / SR
            sq = np.tanh(4 * np.sin(2 * ph))              # carre arrondi, octave au-dessus
            sub = np.sin(ph)
            env = np.minimum(1, t / 0.003) * np.exp(-t / (0.35 if ln > 2 else 0.18))
            rel = min(dur, int(0.012 * SR))
            env[-rel:] *= np.linspace(1, 0, rel)
            fc = 250 + 1100 * np.exp(-t / 0.06)           # le filtre se referme (attaque "gnarly")
            sq_f = reso_lowpass(np.stack([sq, sq]), fc, q=1.8)[0]
            note = (0.55 * sq_f + 0.9 * sub) * env
            s = int(b * B + st * S16)
            e = min(s + dur, n)
            out[s:e] += note[: e - s]
    out = np.tanh(1.8 * out) / np.tanh(1.8)
    return np.stack([out, out]).astype(np.float32)


# ----------------------------------------------------------------------------- edits
def rewind(src, n_out):
    """Rembobinage facon platine : lecture a l'envers qui accelere, puis petit silence."""
    m = int(n_out * 0.85)
    t = np.linspace(0, 1, m)
    speed = 0.4 + 4.0 * t ** 2
    pos = src.shape[1] - 1 - np.cumsum(speed)
    pos = np.clip(pos, 0, src.shape[1] - 1)
    y = np.stack([np.interp(pos, np.arange(src.shape[1]), ch) for ch in src])
    y *= np.linspace(1, 0.2, m) ** 0.7
    y = bt.filt(y, "high", 150, order=2)
    out = np.zeros((2, n_out), np.float32)
    out[:, :m] = y
    return out


def music_automation(mus, bars):
    """Intro filtree qui s'ouvre, pont assombri, outro qui se referme."""
    # filtre applique seulement sur les passages automatises (pas de filtre pres de Nyquist ailleurs :
    # ca creait des clics), avec fondu de 40 ms vers le signal non filtre
    n = mus.shape[1]
    out = mus.copy()
    xf = int(0.04 * SR)
    zones = [(bar_start("intro") * B, 8 * B, lambda t: 350 * (12000 / 350) ** (t ** 1.6)),
             (bar_start("pont") * B, 8 * B, lambda t: 900 * (12000 / 900) ** (t ** 3)),
             (bar_start("outro") * B, n - bar_start("outro") * B, lambda t: 12000 * (300 / 12000) ** t)]
    for s, ln, curve in zones:
        lead = min(xf, s)
        seg = mus[:, s - lead:min(s + ln + xf, n)]
        t = np.clip((np.arange(seg.shape[1]) - lead) / ln, 0, 1)
        f = reso_lowpass(seg, curve(t), q=1.4)
        w = np.ones(seg.shape[1])
        if lead:
            w[:lead] = np.linspace(0, 1, lead)
        tail = seg.shape[1] - (lead + ln)
        if tail > 0:
            w[-tail:] = np.linspace(1, 0, tail)
        out[:, s - lead:s - lead + seg.shape[1]] = w * f + (1 - w) * seg
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default="greenfield/greenfield_morceau_105bpm_samples.wav")
    ap.add_argument("out", nargs="?", default="greenfield/grime")
    ap.add_argument("--stems", help="dossier de stems 105 (S1 drums / S2 basse ignores) a la place du mix")
    args = ap.parse_args()
    if args.stems and len([x for x in sys.argv[1:] if not x.startswith("-") and x != args.stems]) == 1:
        args.out = args.src                     # avec --stems, un seul chemin = dossier de sortie
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = NBARS * B
    if args.stems:
        files = [f for f in sorted(Path(args.stems).glob("S*.wav")) if not f.name.startswith(("S1_", "S2_"))]
        bt.log("musique :", [f.name for f in files])
        mus = sum(bt.load_stereo(f) for f in files)
    else:
        y = bt.load_stereo(Path(args.src))[:, int(OFFSET * SR):]
        bt.log("separation Demucs")
        st = bt.demucs_split(y, "greenfield/_cache", Path(args.src).stem)
        mus = st["other"] + st["vocals"]
    bt.log("105 -> 140 BPM")
    mus = bt.rubberband(mus, tempo=BPM / SRC_BPM)
    mus = np.pad(mus, ((0, 0), (0, max(0, n - mus.shape[1]))))[:, :n]
    if args.stems:
        bt.log("sample Still D.R.E. ralenti")
        mus = mus + slow_layer(mus, n)

    bars = section_bars()
    drums, kicks, kick_only = drums_bus(bars, n)
    bass = bass_bus(bars, n)
    mus = music_automation(mus, bars)

    # --- mix grime
    drums = transient(drums, 0.5)
    drums, gr_d = compress(drums, -14, 4, attack=0.003, release=0.08, makeup_db=2)
    bass = bt.filt(bass, "low", 2500, order=2)
    bass = bt.sidechain(bass, kicks, depth=0.5, release=0.09)
    mus = bt.filt(mus, "high", 140, order=2)
    mus = bt.filt(mus, "low", 13000, order=2)   # adoucit les residus de charleston d'origine (crete vraie)
    mus = bt.sidechain(mus, kicks, depth=0.3, release=0.12)
    mus = width(mus, 2.0)
    mus, gr_m = compress(mus, -20, 2.5, attack=0.01, release=0.2)
    lv = {"drums": -13.0, "bass": -15.5, "music": -17.5}
    drums = bt.normalize_rms(drums, lv["drums"])
    bass = bt.normalize_rms(bass, lv["bass"])
    mus = bt.normalize_rms(mus, lv["music"])
    mix = mono_below(drums + bass + mus, 120)

    for sec, bi in REWINDS:
        s = (bar_start(sec) + bi) * B
        mix[:, s:s + B] = rewind(mix[:, s - 2 * B:s], B)
        for stem in (drums, bass, mus):
            stem[:, s:s + B] = 0

    mix, gr = compress(mix, -12, 2, attack=0.01, release=0.15)
    master = bt.master(mix, target_lufs=-9.0)

    name = "greenfield_grime_edit_140bpm" + ("_dre_ralenti" if args.stems else "")
    bt.save(out / f"{name}.wav", master)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / f"{name}.wav"), "-b:a", "320k",
                    str(out / f"{name}.mp3")], check=True)
    g = np.max(np.abs(master)) / (np.max(np.abs(mix)) + 1e-9)
    for k, s in (("DRUMS", drums), ("BASS", bass), ("MUSIQUE", mus)):
        bt.save(out / f"STEM_{k}_grime_140.wav", np.clip(s * g, -1, 1))
    rep = {"bpm": BPM, "tonalite": "Fa mineur", "mesures": NBARS, "duree_s": round(n / SR, 2),
           "lufs": round(float(lufs(master)), 1),
           "crete_dBFS": round(float(20 * np.log10(np.abs(master).max())), 2),
           "kicks": int(len(kicks)), "rewinds": [f"{s} mesure {b + 1}" for s, b in REWINDS],
           "sections": [{"section": s, "mesures": nb, "debut_s": round(bar_start(s) * B / SR, 2)}
                        for s, nb, _ in SECTIONS]}
    (out / "rapport_grime.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
