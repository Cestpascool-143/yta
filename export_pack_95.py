#!/usr/bin/env python3
"""
Pack Koala du morceau a 95 BPM (Fa mineur).

A lancer apres :
  python3 compose_original.py samples/ out95 --bpm 95 --skip STILLDRE   (rendu natif 95 BPM)
  python3 dre_replace_105.py + stretch_bpm.py 105 95 ...                 (Still D.R.E. ralenti + master 95)

  pack_95/
    1_ONESHOTS/   batterie (kick, snare, hat, clap), sub (une note par fondamentale),
                  accords piano et nappe (un par accord), chops de samples (1 temps)
    2_DRUMS/      boucles 4 mesures : batterie complete + kick / snare / charleston separes
    3_BASSE_SUB/  boucles 4 mesures du sub (couplet, refrain, pont)
    4_MELODIES/   piano, nappe, choeurs, samples (Still D.R.E. ralenti, CREAM, Worst, Shook Ones)
    5_STEMS/      pistes completes alignees a 0:00 + master
    LISEZMOI.txt  (dont le mode d'emploi Koala)
  -> pack_95_koala.zip (1 a 4) et pack_95_stems.zip (5)
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

import build_track as bt
from compose_original import CH, ROOT, VERSE, HOOK, BRIDGE, CUTS, epiano, pad_note, hz
from grime_edit import clap

SR = bt.SR
BPM = 95
STEP = 60 / BPM / 4
B = int(round(bt.bar_seconds(BPM) * SR))
NOTE = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def w16(path, y, normalize=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, np.float32)
    if y.ndim == 1:
        y = np.stack([y, y])
    if normalize:
        y = y * (10 ** (-1 / 20) / (np.abs(y).max() + 1e-9))
    sf.write(str(path), np.clip(y, -1, 1).T, SR, subtype="PCM_16")


def fit(y, n):
    """Longueur exacte en echantillons (boucles calees a la mesure pres)."""
    return np.pad(y, ((0, 0), (0, max(0, n - y.shape[1]))))[:, :n]


def sub_note(pc, dur=1.6):
    midi = 24 + pc if pc >= 4 else 36 + pc
    t = np.arange(int(dur * SR)) / SR
    f = hz(midi)
    y = np.sin(2 * np.pi * f * t) + 0.12 * np.sin(4 * np.pi * f * t)
    y *= np.minimum(1, t / 0.004) * (0.75 + 0.25 * np.exp(-t / 0.15))
    y = np.tanh(1.6 * y)
    return bt.fade(bt.filt(np.stack([y, y]), "low", 180, order=2), 2, 250), midi


FR = {"stop": "STOP", "kick": "sansKICK", "snare": "sansSNARE", "hat": "sansHAT"}


def cut_variants():
    """Regroupe les coupures du morceau par phrase de 4 mesures -> variantes uniques (position dans la boucle)."""
    groups = {}
    for sec, bar, b0, nb, what in CUTS:
        groups.setdefault((sec, bar // 4), []).append((bar % 4, b0, nb, what))
    seen, out = set(), []
    for (sec, ph), cuts in groups.items():
        sig = tuple(sorted(cuts))
        if sig in seen:
            continue
        seen.add(sig)
        parts = []
        for bar, b0, nb, what in sig:
            if nb < 4:
                pos = f"m{bar + 1}t{b0 + 1}" + (f"-{b0 + nb}" if nb > 1 else "")
            else:
                last = min(4, bar + nb // 4)  # une coupure qui deborde la boucle s'arrete a la mesure 4
                pos = f"m{bar + 1}" + (f"-m{last}" if last > bar + 1 else "")
            parts.append(f"{FR[what]}_{pos}")
        out.append(("refrain" if sec.startswith("refrain") else "couplet", "_".join(parts), sig))
    return out


def apply_cuts(drums, sub, cuts, beat):
    """Coupe kick (graves), snare (mediums), charleston (aigus) ou tout ; la basse suit le kick."""
    n = drums.shape[1]
    gk, gs, gh = (np.ones(n, np.float32) for _ in range(3))
    f = int(0.005 * SR)
    for bar, b0, nb, what in cuts:
        s0 = (bar * 4 + b0) * beat
        s1 = min(n, s0 + nb * beat)
        for g, on in ((gk, what in ("kick", "stop")), (gs, what in ("snare", "stop")), (gh, what in ("hat", "stop"))):
            if on:
                g[s0:s1] = 0
    from scipy.ndimage import uniform_filter1d
    gk, gs, gh = (uniform_filter1d(g, f) for g in (gk, gs, gh))
    low = bt.filt(drums, "low", 120)
    high = bt.filt(drums, "high", 6000)
    d = low * gk + (drums - low - high) * gs + high * gh
    return d, (sub * gk if sub is not None else None)


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "out95")
    P = Path(sys.argv[2] if len(sys.argv) > 2 else "pack_95")
    shutil.rmtree(P, ignore_errors=True)
    L = src / "loops"
    ren = lambda f: f.name.replace("_105", "_95")

    # ---------------- 1 : one-shots
    d = bt.load_stereo(L / "01_DRUMS_IcedTea_105_4bars.wav")
    for name, step, length in (("KICK", 0, 2), ("SNARE", 4, 2.5), ("HAT", 2, 1)):
        a, n = int(step * STEP * SR), int(length * STEP * SR)
        w16(P / "1_ONESHOTS" / f"DRUM_{name}_IcedTea.wav", bt.fade(d[:, a:a + n], 1, 15))
    w16(P / "1_ONESHOTS" / "DRUM_CLAP.wav", clap())
    for chord in dict.fromkeys(VERSE + HOOK + BRIDGE):
        y, midi = sub_note(ROOT[chord])
        w16(P / "1_ONESHOTS" / f"SUB_{NOTE[midi % 12]}{midi // 12 - 1}.wav", y)
    for chord in dict.fromkeys(VERSE + HOOK + BRIDGE):
        notes = CH[chord]
        ep = sum(np.pad(epiano(hz(m), 1.2, 0.8), (0, 0)) for m in notes)
        w16(P / "1_ONESHOTS" / f"KEYS_accord_{chord}.wav", bt.fade(np.stack([ep, ep]), 2, 200))
        pd = sum(pad_note(hz(m), 2.0) for m in notes)
        pd = bt.filt(pd, "low", 3500, order=2)
        w16(P / "1_ONESHOTS" / f"PAD_accord_{chord}.wav", bt.fade(np.stack([pd, pd * 0.97]), 20, 600))
    chops = {"CREAM": L / "SAMPLE_CREAM_4bars_105_Fm.wav", "WORST": L / "SAMPLE_WORST_4bars_105_Fm.wav",
             "SHOOKONES": L / "SAMPLE_SHOOKONES_4bars_105_Fm.wav"}
    dre95 = {}
    for k, f in (("STILLDRE_ralenti", "out105/fx/SAMPLE_STILLDRE_halfspeed_propre_16bars_105_Fm.wav"),
                 ("STILLDRE_ralenti_crush", "out105/fx/SAMPLE_STILLDRE_halfspeed_crush_dirty_16bars_105_Fm.wav")):
        dre95[k] = fit(bt.rubberband(bt.load_stereo(f), tempo=BPM / 105), 16 * B)
    beat = B // 4
    for k, f in chops.items():
        y = bt.load_stereo(f)
        for i in range(4):
            w16(P / "1_ONESHOTS" / f"CHOP_{k}_{i + 1}.wav", bt.fade(y[:, i * 2 * beat:(i * 2 + 1) * beat], 2, 30))
    for i in range(4):
        y = dre95["STILLDRE_ralenti"]
        w16(P / "1_ONESHOTS" / f"CHOP_STILLDRE_ralenti_{i + 1}.wav",
            bt.fade(y[:, i * 4 * beat:(i * 4 + 2) * beat], 2, 40))

    # ---------------- 2 : drums
    d = fit(d, 4 * B)
    w16(P / "2_DRUMS" / "DRUMS_IcedTea_95_4mesures.wav", d)
    low = bt.filt(d, "low", 120)
    high = bt.filt(d, "high", 6000)
    w16(P / "2_DRUMS" / "DRUMS_KICK_seul_95_4mesures.wav", low)
    w16(P / "2_DRUMS" / "DRUMS_SNARE_medium_95_4mesures.wav", d - low - high)
    w16(P / "2_DRUMS" / "DRUMS_HATS_aigus_95_4mesures.wav", high)

    # variantes avec les coupures du morceau (sur une boucle de 4 mesures) + la basse qui suit
    subs = {k: fit(bt.load_stereo(L / f"SUB_{k}_105_Fm_4bars.wav"), 4 * B) for k in ("couplet", "refrain")}
    for kind, name, cuts in cut_variants():
        dv, sv = apply_cuts(d, subs[kind], cuts, B // 4)
        w16(P / "2_DRUMS" / "VARIANTES_COUPURES" / f"DRUMS_{kind}_{name}_95_4mesures.wav", dv)
        if any(w in ("kick", "stop") for *_, w in cuts):
            w16(P / "3_BASSE_SUB" / "VARIANTES_COUPURES" / f"SUB_{kind}_{name}_95_Fm_4mesures.wav", sv)

    # ---------------- 3 : sub
    for f in sorted(L.glob("SUB_*.wav")):
        w16(P / "3_BASSE_SUB" / ren(f).replace("Fm_4bars", "Fm_4mesures"), fit(bt.load_stereo(f), 4 * B))

    # ---------------- 4 : melodies
    for f in sorted(L.glob("*.wav")):
        if f.name.startswith(("KEYS_", "PAD_", "VOX_", "SAMPLE_")):
            w16(P / "4_MELODIES" / ren(f).replace("4bars", "4mesures"), fit(bt.load_stereo(f), 4 * B))
    for k, y in dre95.items():
        w16(P / "4_MELODIES" / f"SAMPLE_{k}_95_Fm_16mesures.wav", y)

    # boucle de refrain complete (toutes les pistes du rendu 95 : drums, sub, piano, nappe, choeurs, CREAM)
    stems = [bt.load_stereo(f) for f in sorted((src / "stems").glob("S*.wav"))]
    full = sum(stems)
    melo = sum(bt.load_stereo(f) for f in sorted((src / "stems").glob("S*.wav")) if not f.name.startswith(("S1_", "S2_")))
    r0 = (8 + 24) * B  # refrain 1
    for tag, y in (("complet", full), ("sans_drums_ni_sub", melo)):
        w16(P / "4_MELODIES" / f"REFRAIN_{tag}_95_Fm_4mesures.wav", y[:, r0:r0 + 4 * B])
        w16(P / "4_MELODIES" / f"REFRAIN_{tag}_95_Fm_12mesures.wav", y[:, r0:r0 + 12 * B])

    # ---------------- 5 : stems
    for f in sorted((src / "stems").glob("*.wav")):
        if f.name.startswith("S9_"):
            name = "S9_SAMPLES_Cream_Worst_Shook_95.wav"
        else:
            name = f.name
        w16(P / "5_STEMS" / name, bt.load_stereo(f), normalize=False)
    g = Path("greenfield/95bpm")
    w16(P / "5_STEMS" / "S10_STILLDRE_ralenti_95.wav", bt.load_stereo(g / "STEM_STILLDRE_ralenti_95.wav"), normalize=False)
    w16(P / "5_STEMS" / "S0_MASTER_95.wav",
        bt.load_stereo(g / "greenfield1_morceau_95bpm_dre_derniere_version.wav"), normalize=False)

    # ---------------- LISEZMOI
    def listing(folder):
        out = []
        for f in sorted((P / folder).rglob("*.wav")):
            dur = sf.info(str(f)).duration
            bars = dur / (4 * 60 / BPM)
            tag = f"{bars:.0f} mesures" if abs(bars - round(bars)) < 0.01 and bars >= 1 else f"{dur:.2f} s"
            out.append(f"  {f.relative_to(P / folder)}   ({tag})")
        return out

    txt = ["PACK KOALA - morceau 95 BPM - Fa mineur (Fm) - WAV 16 bits / 44,1 kHz", "",
           "Accords (1 par mesure) :",
           "  couplet : " + " | ".join(VERSE), "  refrain : " + " | ".join(HOOK), "  pont    : " + " | ".join(BRIDGE),
           "Structure (mesures) : intro 8, couplet1 24, refrain1 12, couplet2 24, refrain2 12, pont 8,",
           "                      couplet3 16, refrain3 12, outro 8  (124 mesures, 5 min 13 environ)", ""]
    for folder in ("1_ONESHOTS", "2_DRUMS", "3_BASSE_SUB", "4_MELODIES", "5_STEMS"):
        txt += [folder] + listing(folder) + [""]
    txt += ["Notes :",
            "  - Toutes les boucles demarrent sur le 1er temps et durent exactement 4 (ou 16) mesures a 95 BPM.",
            "  - SUB_xx : note de sub a jouer en mode clavier (la note est dans le nom).",
            "  - VARIANTES_COUPURES : m = mesure, t = temps (ex. STOP_m4t3-4 = tout coupe sur les temps 3-4",
            "    de la 4e mesure ; sansHAT_m4 = sans charleston sur toute la 4e mesure). Les SUB du meme nom",
            "    suivent les coupures du kick : a lancer en meme temps que la batterie.",
            "  - REFRAIN_complet : toutes les pistes (refrain 1) ; REFRAIN_sans_drums_ni_sub : pour garder vos drums.",
            "  - CHOP_xx : un temps de chaque sample, pour jouer des chops sur les pads.",
            "  - 5_STEMS : toutes les pistes commencent a 0:00 ; le master S0 est la version finale du morceau.",
            "    Les stems S1-S9 sont un rendu direct a 95 BPM : ils peuvent differer legerement du master."]
    (P / "LISEZMOI.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")

    for zname, parts in (("pack_95_koala.zip", ["1_ONESHOTS", "2_DRUMS", "3_BASSE_SUB", "4_MELODIES", "LISEZMOI.txt"]),
                         ("pack_95_stems.zip", ["5_STEMS", "LISEZMOI.txt"])):
        with zipfile.ZipFile(P.parent / zname, "w", zipfile.ZIP_DEFLATED) as z:
            for p in parts:
                pp = P / p
                for f in ([pp] if pp.is_file() else sorted(pp.rglob("*.wav"))):
                    z.write(f, Path(P.name) / f.relative_to(P))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
