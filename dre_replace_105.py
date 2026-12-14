"""
Morceau 105 BPM (greenfield1) avec le Still D.R.E. remplace par la derniere version du sample
(mi-vitesse, ton plus bas : out105/fx).

Le DRE d'origine etant fondu dans le MP3, on repart des stems rendus sans lui
(compose_original.py --skip STILLDRE -> out105_sansdre/stems) et on ajoute le sample ralenti avec
la meme chaine que greenfield_add : HPF, distorsion, cut-off resonant, compression, reverb, sidechain.

Usage : python3 dre_replace_105.py [stems] [dossier_sortie] [reference_sonie.mp3]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import build_track as bt
from compose_original import reso_lowpass
from greenfield_add import distort, cutoff, B, SECTIONS
from mix_grime import compress, lufs, kick_times

SR = bt.SR
SLOW = {"propre": "out105/fx/SAMPLE_STILLDRE_halfspeed_propre_16bars_105_Fm.wav",
        "dirty": "out105/fx/SAMPLE_STILLDRE_halfspeed_crush_dirty_16bars_105_Fm.wav"}
# (version, section, mesure de depart, nb de mesures, cut-off, ecart sous la musique (hors batterie/basse) en dB)
PLACES = [("propre", "intro", 4, 4, "open", 3), ("propre", "couplet1", 0, 24, "wave", 1),
          ("dirty", "pont", 4, 4, "rise", 2), ("propre", "couplet3", 0, 16, "wave", 1),
          ("propre", "outro", 0, 6, "close", 3)]


def main():
    stems = Path(sys.argv[1] if len(sys.argv) > 1 else "out105_sansdre/stems")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "greenfield/dre_derniere_version")
    ref = sys.argv[3] if len(sys.argv) > 3 else "greenfield/greenfield1_morceau_105bpm_samples.mp3"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(stems.glob("S*.wav"))
    st = {f.name: bt.load_stereo(f) for f in files}
    full = sum(st.values())
    drums = next(v for k, v in st.items() if k.startswith("S1_"))
    music = sum(v for k, v in st.items() if not k.startswith(("S1_", "S2_")))
    n = full.shape[1]
    starts, b0 = {}, 0
    for name, nb in SECTIONS:
        starts[name] = b0 * B
        b0 += nb
    loops = {k: bt.load_stereo(v) for k, v in SLOW.items()}
    add = np.zeros_like(full)
    rep = []
    for key, sec, bar, nb, mode, under in PLACES:
        ln = nb * B
        a = starts[sec] + bar * B
        x = bt.tile(loops[key], ln)
        x = bt.filt(x, "high", 110, order=2)
        x = distort(x, drive=2.5 if key == "propre" else 1.8, mix=0.35 if key == "propre" else 0.2)
        x = reso_lowpass(x, cutoff(ln, mode), q=2.2)
        x, _ = compress(x, thr_db=20 * np.log10(np.abs(x).max() + 1e-9) - 12, ratio=3, attack=0.008, release=0.15)
        x = bt.fade(x, 20, 300)
        r = np.sqrt(np.mean(music[:, a:a + ln] ** 2)) + 1e-9
        x = x * (r * 10 ** (-under / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-9))
        x = bt.reverb(x, wet=0.25, seconds=2.0)
        m = min(x.shape[1], n - a)
        add[:, a:a + m] += x[:, :m]
        rep.append({"version": key, "section": sec, "mesure": bar + 1, "mesures": nb, "cutoff": mode,
                    "debut_s": round(a / SR, 2)})
    kicks = kick_times(drums)
    add = bt.sidechain(add, kicks, depth=0.25, release=0.1)
    mix = full + add
    target = lufs(bt.load_stereo(ref)) if Path(ref).exists() else -11.0
    m = mix
    for _ in range(4):                      # gain -> limiteur -> crete vraie, jusqu'a la sonie de reference
        m = bt.limiter(m * 10 ** ((target - lufs(m)) / 20), -1.6)
        tp = np.max(np.abs(resample_poly(m, 4, 1, axis=-1)))
        m = (m * min(1.0, 10 ** (-1 / 20) / tp)).astype(np.float32)
    name = "greenfield1_morceau_105bpm_dre_derniere_version"
    bt.save(out / f"{name}.wav", m)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / f"{name}.wav"), "-b:a", "320k",
                    str(out / f"{name}.mp3")], check=True)
    g = float(np.abs(m).max() / (np.abs(mix).max() + 1e-9))
    bt.save(out / "STEM_STILLDRE_ralenti_105.wav", np.clip(add * g, -1, 1))
    info = {"sonie_reference_LUFS": round(float(target), 1), "sonie_LUFS": round(float(lufs(m)), 1),
            "crete_vraie_dBTP": round(float(20 * np.log10(np.max(np.abs(resample_poly(m, 4, 1, axis=-1))))), 2),
            "kicks": int(len(kicks)), "placements": rep}
    (out / "rapport.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
