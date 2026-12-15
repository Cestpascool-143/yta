"""
Change le tempo d'un morceau (et de ses stems) sans changer la tonalite (rubberband, transitoires nettes).
La sonie et la crete vraie (-1 dBTP) du morceau sont conservees.

Usage : python3 stretch_bpm.py <bpm_source> <bpm_cible> <dossier_sortie> <morceau> [stems...]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import build_track as bt
from mix_grime import lufs


def main():
    src_bpm, dst_bpm, out = float(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    files = [Path(p) for p in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True)
    ratio = dst_bpm / src_bpm
    tag = f"{int(dst_bpm)}bpm"
    for i, f in enumerate(files):
        y = bt.load_stereo(f)
        z = bt.rubberband(y, tempo=ratio)
        if i == 0:  # morceau principal : meme sonie, crete vraie <= -1 dBTP
            target = lufs(y)
            for _ in range(3):
                z = bt.limiter(z * 10 ** ((target - lufs(z)) / 20), -1.6)
                tp = np.max(np.abs(resample_poly(z, 4, 1, axis=-1)))
                z = z * min(1.0, 10 ** (-1 / 20) / tp)
        name = f.stem.replace("105bpm", tag).replace("_105", f"_{int(dst_bpm)}")
        if name == f.stem:
            name += f"_{tag}"
        bt.save(out / f"{name}.wav", np.clip(z, -1, 1).astype(np.float32))
        if i == 0:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / f"{name}.wav"), "-b:a", "320k",
                            str(out / f"{name}.mp3")], check=True)
            print(f"{name}: {y.shape[1] / bt.SR:.1f} s -> {z.shape[1] / bt.SR:.1f} s, "
                  f"{lufs(z):.1f} LUFS (origine {target:.1f})")
        else:
            print(f"{name}: ok")


if __name__ == "__main__":
    main()
