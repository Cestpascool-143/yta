# Beat hip-hop 115 BPM — collage de samples

`build_track.py` construit un morceau à **115 BPM** à partir d'un dossier de samples :

| Étape | Ce qui est fait |
|---|---|
| Batterie | Prise **uniquement dans Iced Tea**. Tempo d'origine détecté sur une grille de doubles-croches (71,5 BPM, caisse claire sur 2 et 4), puis **re-découpée à la double-croche** sur la grille 115 BPM (façon MPC, les attaques ne sont pas étirées). Boucle de 4 mesures. |
| Samples | Calés à 115 BPM (rubberband, hauteur conservée), séparés par Demucs (batterie et basse d'origine retirées), boucles de **4, 8 ou 16 mesures** démarrant sur un temps fort. |
| Tonalité | Chaque boucle est transposée de la valeur qui la rend la plus consonante avec la boucle principale (Shook Ones). |
| Sub | Sinus + légère saturation, notes qui suivent la basse de chaque boucle, déclenchées sur les kicks d'Iced Tea, avec un sidechain léger. |
| Master | Normalisation ~-12 LUFS, limiteur, crête vraie ≤ -1 dBTP. |

## Utilisation

```bash
pip install -r requirements.txt   # + ffmpeg compilé avec librubberband
python3 build_track.py samples/ out/ --main shook --hook "d.r.e"
```

Options : `--bpm 115`, `--drums iced`, `--tempo "mot-clé=BPM"` (forcer un tempo),
`--bars "mot-clé=8"` (longueur de boucle), `--start "mot-clé=secondes"` (début de boucle dans l'original), `--loudest mot-clé` (prendre la phrase la plus forte comme motif ponctuel), `--no-key-match`, `--exclude mot-clé` (ignorer un fichier).

Les rôles des refrains sont attribués par mot-clé : dès qu'un fichier contenant `D.R.E` avec la mélodie (piano/cordes) est présent dans `samples/` (sans `--exclude`), il devient la mélodie des refrains et C.R.E.A.M. passe en couche synthé.

## Sorties (`out/`)

- `morceau_115bpm.wav` / `.mp3` : le morceau final
- `stems/` : batterie, sub et une piste par sample
- `loops/` : chaque boucle extraite (4/8/16 mesures) et chaque boucle de sub
- `rapport.json` : tempos d'origine, points de départ des boucles dans les originaux, transpositions, notes du sub, structure

## Structure actuelle (171 s, -10,7 LUFS)

Principe : un seul thème mélodique à la fois (pas d'effet mash-up), des respirations et des coupures franches entre les thèmes.

| Début | Section | Mesures | Contenu |
|---|---|---|---|
| 0:00 | Intro | 8 | Riff piano de l'intro de Still D.R.E., le filtre s'ouvre progressivement ; phrase Worst Comes to Worst mesure 5 ; le piano s'arrête sur le dernier temps |
| 0:17 | Couplet 1 | 16 | Shook Ones (entrée filtrée) + batterie + sub ; Shook Ones coupé 2 temps à la mesure 8 ; dernière mesure qui se referme, batterie et sub coupés sur les 2 derniers temps |
| 0:50 | Refrain 1 | 8 | Still D.R.E. + phrases Worst Comes to Worst (mesures 1 et 5) + batterie + sub ; 1 temps de silence avant le couplet |
| 1:07 | Couplet 2 | 16 | Shook Ones (respiration d'1 temps toutes les 4 mesures) ; synthé C.R.E.A.M. discret sur la 2e moitié ; même sortie que le couplet 1 |
| 1:40 | Refrain 2 | 8 | Still D.R.E. + Worst Comes to Worst toutes les 2 mesures + batterie + sub |
| 1:57 | Pont | 8 | Ego seul, batterie et sub sur la 2e moitié ; phrase Worst Comes to Worst mesure 5 ; dernière mesure en break |
| 2:14 | Refrain 3 | 8 | Still D.R.E. + Worst Comes to Worst + batterie + sub |
| 2:30 | Outro | 8 | Still D.R.E. qui se referme en fondu, batterie sur les 4 premières mesures |

Boucles : Shook Ones 8 mesures (0:08,8 de l'original), Still D.R.E. 4 mesures du riff d'intro (0:00, piano seul), C.R.E.A.M. 4 mesures (1:04,7, -3 demi-tons), Ego 8 mesures (0:15,6), Worst Comes to Worst phrase de 2 mesures (la plus forte du fichier, accordée sur Still D.R.E.).
