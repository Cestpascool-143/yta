#!/usr/bin/env python3
"""
Exporte un pack pour Koala Sampler a partir de out/ (genere par build_track.py).

  out/koala/
    1_LOOPS/     boucles calees a 115 BPM, coupees pile sur les mesures, normalisees a -1 dBFS
    2_ONESHOTS/  kick, caisse claire, charley (Iced Tea) + note de sub (Si bemol 1) a jouer en chromatique
    3_STEMS/     pistes completes du morceau (toutes demarrent a 0:00, balance du mix conservee)
    LISEZMOI.txt
  out/koala_loops_oneshots.zip  (leger, pour le telephone)
  out/koala_stems.zip           (pistes completes)

WAV 16 bits / 44,1 kHz stereo.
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

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
BPM = 115
SR = bt.SR
STEP = 60 / BPM / 4  # double-croche


def write(path, y, normalize=True, peak_db=-1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, np.float32)
    if y.ndim == 1:
        y = np.stack([y, y])
    if normalize:
        y = y * (10 ** (peak_db / 20) / (np.max(np.abs(y)) + 1e-9))
    else:
        pk = np.max(np.abs(y))
        if pk > 0.999:
            y = y * (0.999 / pk)
    sf.write(str(path), y.T, SR, subtype="PCM_16")
    return path


def find(folder, pattern):
    hits = sorted(OUT.joinpath(folder).glob(pattern))
    return hits[0] if hits else None


def main():
    rep = json.loads((OUT / "rapport.json").read_text())
    b = rep["boucles"]
    k = OUT / "koala"
    shutil.rmtree(k, ignore_errors=True)
    L, O, S = k / "1_LOOPS", k / "2_ONESHOTS", k / "3_STEMS"
    lines = []

    # ---------------- LOOPS
    loops = [
        ("drums_*", "01_DRUMS_IcedTea_115_4bars"),
        ("main_*", f"02_SHOOKONES_115_Bbm_{b['main']['mesures']}bars"),
        ("hook_*_4mes.wav", "03_STILLDRE_piano_LOFI_115_Bbm_4bars"),
        ("hook_*_brut.wav", "04_STILLDRE_piano_CLEAN_115_Bbm_4bars"),
        ("extra0_*", f"05_CREAM_synth_115_{b['extra0']['mesures']}bars"),
        ("extra1_*", f"06_EGO_115_{b['extra1']['mesures']}bars"),
        ("extra2_*", f"07_WORSTCOMESTOWORST_phrase_115_{b['extra2']['mesures']}bars"),
        ("sub_main.wav", f"08_SUB_couplet_ShookOnes_115_{b['main']['mesures']}bars"),
        ("sub_hook.wav", "09_SUB_refrain_StillDre_115_4bars"),
        ("sub_extra1.wav", f"10_SUB_pont_Ego_115_{b['extra1']['mesures']}bars"),
    ]
    lines.append("1_LOOPS  (115 BPM, debut sur le 1er temps, longueur exacte en mesures)")
    for pat, name in loops:
        f = find("loops", pat)
        if not f:
            continue
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        write(L / f"{name}.wav", y.T)
        lines.append(f"  {name}.wav   ({y.shape[0] / SR:.3f} s)")

    # ---------------- ONE-SHOTS (decoupes dans la boucle Iced Tea a 115 BPM)
    d, _ = sf.read(str(find("loops", "drums_*")), dtype="float32", always_2d=True)
    d = d.T
    lines.append("\n2_ONESHOTS")
    for name, step, length in (("11_KICK_IcedTea", 0, 2), ("12_SNARE_IcedTea", 4, 2), ("13_HAT_IcedTea", 2, 1)):
        a, n = int(step * STEP * SR), int(length * STEP * SR)
        hit = bt.fade(d[:, a: a + n], 1, 15)
        write(O / f"{name}.wav", hit)
        lines.append(f"  {name}.wav")
    # note de sub : Si bemol 1 (58 Hz), meme timbre que la basse du morceau
    note = bt.synth_sub([10], [0], BPM, 1)[:, : int(1.6 * SR)]
    note = bt.fade(note, 2, 250)
    write(O / "14_SUB_note_Bb1.wav", note)
    lines.append("  14_SUB_note_Bb1.wav   (note racine Si bemol 1 : a mapper en chromatique, racine = Bb1)")

    # ---------------- STEMS (balance du mix conservee, pas de normalisation individuelle)
    stems = [
        ("drums.wav", "S1_DRUMS"),
        ("sub.wav", "S2_BASS_sub"),
        ("main_*", "S3_SHOOKONES"),
        ("hook_*", "S4_STILLDRE_lofi"),
        ("extra0_*", "S5_CREAM"),
        ("extra1_*", "S6_EGO"),
        ("extra2_*", "S7_WORSTCOMESTOWORST"),
    ]
    lines.append("\n3_STEMS  (morceau complet, tous alignes a 0:00, avant mastering)")
    for pat, name in stems:
        f = find("stems", pat)
        if not f:
            continue
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        write(S / f"{name}_115.wav", y.T, normalize=False)
        lines.append(f"  {name}_115.wav")
    m, _ = sf.read(str(OUT / "morceau_115bpm.wav"), dtype="float32", always_2d=True)
    write(S / "S0_MASTER_115.wav", m.T, normalize=False)
    lines.append("  S0_MASTER_115.wav   (mix final masterise, pour reference)")

    # ---------------- structure
    lines.append("\nSTRUCTURE DU MORCEAU (115 BPM, 1 mesure = 2,087 s)")
    for s in rep["structure"]:
        lines.append(f"  {s['debut_s']:7.2f} s  {s['section']:<9} {s['mesures']} mesures")
    head = [
        "PACK KOALA - beat 115 BPM, tonalite Si bemol mineur (Bbm)",
        "Format : WAV 16 bits, 44,1 kHz, stereo.",
        "Dans Koala : regler le tempo du projet a 115 BPM. Les boucles sont deja calees :",
        "desactiver le time-stretch des pads (ou le laisser a 115) pour qu'elles tombent pile.",
        "",
    ]
    (k / "LISEZMOI.txt").write_text("\n".join(head + lines) + "\n", encoding="utf-8")

    # ---------------- zips
    for zname, parts in (("koala_loops_oneshots.zip", [L, O, k / "LISEZMOI.txt"]),
                         ("koala_stems.zip", [S, k / "LISEZMOI.txt"])):
        with zipfile.ZipFile(OUT / zname, "w", zipfile.ZIP_DEFLATED) as z:
            for p in parts:
                for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                    z.write(f, f.relative_to(k.parent))
    print("\n".join(head + lines))


if __name__ == "__main__":
    main()
