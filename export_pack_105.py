#!/usr/bin/env python3
"""
Pack complet de la version 105 BPM (a lancer apres compose_original.py et mix_grime.py).

  out105/pack/
    1_LOOPS/          boucles des instruments composes (batterie, piano, nappe, sub, choeurs)
    2_SAMPLES/        boucles de samples (Still D.R.E., C.R.E.A.M., Worst Comes to Worst, Shook Ones)
                      + coups isoles (kick, caisse claire, charleston Iced Tea, note de sub en Fa)
    3_STEMS/          pistes completes du mix de base (alignees a 0:00, somme = mix)
    4_STEMS_GRIME/    pistes mixees style grime + master grime
    LISEZMOI.txt
  -> pack_105_loops_samples.zip, pack_105_stems.zip, pack_105_stems_grime.zip

WAV 16 bits / 44,1 kHz.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_track as bt  # noqa: E402

SR = bt.SR
BPM = 105
STEP = 60 / BPM / 4


def w16(path, y, normalize):
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, np.float32)
    if y.ndim == 1:
        y = np.stack([y, y])
    if normalize:
        y = y * (10 ** (-1 / 20) / (np.abs(y).max() + 1e-9))
    sf.write(str(path), np.clip(y, -1, 1).T, SR, subtype="PCM_16")


def read(f):
    y, _ = sf.read(str(f), dtype="float32", always_2d=True)
    return y.T


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "out105")
    P = root / "pack"
    shutil.rmtree(P, ignore_errors=True)
    rep = json.loads((root / "rapport.json").read_text())
    lines = []

    # 1 + 2 : boucles (deja normalisees a -1 dBFS dans out105/koala/1_LOOPS)
    for f in sorted((root / "koala" / "1_LOOPS").glob("*.wav")):
        dest = P / ("2_SAMPLES" if f.name.startswith("SAMPLE_") else "1_LOOPS") / f.name
        w16(dest, read(f), normalize=True)
    # coups isoles a 105 BPM
    d = read(root / "loops" / "01_DRUMS_IcedTea_105_4bars.wav")
    for name, step, length in (("ONESHOT_KICK_IcedTea", 0, 2), ("ONESHOT_SNARE_IcedTea", 4, 2), ("ONESHOT_HAT_IcedTea", 2, 1)):
        a, n = int(step * STEP * SR), int(length * STEP * SR)
        w16(P / "2_SAMPLES" / f"{name}.wav", bt.fade(d[:, a: a + n], 1, 15), normalize=True)
    note = bt.fade(bt.synth_sub([5], [0], BPM, 1)[:, : int(1.6 * SR)], 2, 250)  # Fa 1 (43,7 Hz)
    w16(P / "2_SAMPLES" / "ONESHOT_SUB_note_F1.wav", note, normalize=True)

    # 3 : stems du mix de base
    for f in sorted((root / "koala" / "2_STEMS").glob("*.wav")):
        w16(P / "3_STEMS" / f.name, read(f), normalize=False)
    # 4 : stems grime
    g = root / "grime"
    for f in sorted(g.glob("S[0-9]_*_grime_105.wav")):
        w16(P / "4_STEMS_GRIME" / f.name, read(f), normalize=False)

    # LISEZMOI
    def listing(folder):
        out = []
        for f in sorted((P / folder).glob("*.wav")):
            i = sf.info(str(f))
            bars = i.duration / (4 * 60 / BPM)
            tag = f"{bars:.0f} mesures" if abs(bars - round(bars)) < 0.01 and bars >= 1 else f"{i.duration:.2f} s"
            out.append(f"  {f.name}   ({tag})")
        return out

    head = ["PACK 105 BPM - Fa mineur (Fm) - WAV 16 bits / 44,1 kHz",
            "Tempo du projet Koala : 105 BPM. Boucles calees sur le 1er temps, longueur exacte en mesures.",
            "Desactiver le time-stretch des pads (ou le regler a 105).", "",
            "Accords : couplet " + " | ".join(rep["progressions"]["couplet"]),
            "          refrain " + " | ".join(rep["progressions"]["refrain"]),
            "          pont    " + " | ".join(rep["progressions"]["pont"]), ""]
    for folder, title in (("1_LOOPS", "1_LOOPS (instruments composes)"),
                          ("2_SAMPLES", "2_SAMPLES (boucles de samples traitees + coups isoles)"),
                          ("3_STEMS", "3_STEMS (mix de base, toutes les pistes demarrent a 0:00)"),
                          ("4_STEMS_GRIME", "4_STEMS_GRIME (mix style grime + master)")):
        lines += [title] + listing(folder) + [""]
    lines += ["Notes :",
              "  SAMPLE_STILLDRE : riff d'intro de Still D.R.E. a mi-vitesse (une octave plus bas), lo-fi leger.",
              "  SAMPLE_WORST    : deux phrases alternees (A puis B, 2 mesures chacune).",
              "  ONESHOT_SUB_note_F1 : note racine Fa 1, a jouer en chromatique (racine = F1).", "",
              "Structure :"]
    lines += [f"  {s['debut_s']:7.2f} s  {s['section']:<9} {s['mesures']} mesures" for s in rep["structure"]]
    (P / "LISEZMOI.txt").write_text("\n".join(head + lines) + "\n", encoding="utf-8")

    for zname, parts in (("pack_105_loops_samples.zip", ["1_LOOPS", "2_SAMPLES"]),
                         ("pack_105_stems.zip", ["3_STEMS"]),
                         ("pack_105_stems_grime.zip", ["4_STEMS_GRIME"])):
        with zipfile.ZipFile(root / zname, "w", zipfile.ZIP_DEFLATED) as z:
            for p in parts:
                for f in sorted((P / p).glob("*.wav")):
                    z.write(f, f.relative_to(root))
            z.write(P / "LISEZMOI.txt", (P / "LISEZMOI.txt").relative_to(root))
    print("\n".join(head + lines))


if __name__ == "__main__":
    main()
