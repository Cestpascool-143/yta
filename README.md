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
`--bars "mot-clé=8"` (longueur de boucle), `--start "mot-clé=secondes"` (début de boucle dans l'original), `--loudest mot-clé` (prendre la phrase la plus forte comme motif ponctuel), `--shift "mot-clé=demi-tons"` (transposition forcée), `--no-key-match`, `--exclude mot-clé` (ignorer un fichier).

Les rôles des refrains sont attribués par mot-clé : dès qu'un fichier contenant `D.R.E` avec la mélodie (piano/cordes) est présent dans `samples/` (sans `--exclude`), il devient la mélodie des refrains et C.R.E.A.M. passe en couche synthé.

## Sorties (`out/`)

- `morceau_115bpm.wav` / `.mp3` : le morceau final
- `stems/` : batterie, sub et une piste par sample
- `loops/` : chaque boucle extraite (4/8/16 mesures) et chaque boucle de sub
- `rapport.json` : tempos d'origine, points de départ des boucles dans les originaux, transpositions, notes du sub, structure

## Structure actuelle (171 s, -10,7 LUFS)

Principe : un seul thème mélodique à la fois, le beat ne s'arrête jamais, les thèmes entrent par une ouverture de filtre et sortent par une fermeture de filtre + écho dub (croche pointée, ping-pong, réverb) qui déborde sur la section suivante.

Still D.R.E. : riff de piano de l'intro (4 mesures), monté d'un demi-ton (Si♭ mineur, comme Shook Ones) et déguisé (pleurage de bande, saturation, bande passante réduite, réverb).

| Début | Section | Mesures | Contenu |
|---|---|---|---|
| 0:00 | Intro | 8 | Piano Still D.R.E. qui s'ouvre progressivement ; phrase Worst Comes to Worst mesure 5 ; sortie en écho |
| 0:17 | Couplet 1 | 16 | Shook Ones (entrée filtrée) + batterie + sub ; respiration de 2 temps mesure 8 ; sortie en écho |
| 0:50 | Refrain 1 | 8 | Still D.R.E. + Worst Comes to Worst (mesures 1 et 5) + batterie + sub |
| 1:07 | Couplet 2 | 16 | Shook Ones (respiration d'1 temps toutes les 4 mesures) ; synthé C.R.E.A.M. qui entre sur 2 mesures en 2e moitié |
| 1:40 | Refrain 2 | 8 | Still D.R.E. + Worst Comes to Worst (mesures 1 et 5) + batterie + sub |
| 1:57 | Pont | 8 | Ego ; batterie étouffée 4 mesures puis qui s'ouvre ; Worst Comes to Worst mesure 5 |
| 2:14 | Refrain 3 | 8 | Still D.R.E. + Worst Comes to Worst + batterie + sub |
| 2:30 | Outro | 8 | Still D.R.E. qui se referme en fondu, batterie qui s'éteint sur les 4 dernières mesures |

## Export pour Koala Sampler

```bash
python3 export_koala.py out
```

Produit `out/koala_loops_oneshots.zip` (boucles + one-shots, ~17 Mo) et `out/koala_stems.zip` (pistes complètes, ~93 Mo),
en WAV 16 bits / 44,1 kHz, avec un `LISEZMOI.txt` (tempo, tonalité, structure). Les boucles sont normalisées à -1 dBFS ;
les stems gardent la balance exacte du mix (leur somme redonne le mix avant mastering).

## Version originale 105 BPM (`compose_original.py`)

```bash
python3 compose_original.py samples/ out105/
```

Morceau entièrement composé et synthétisé (aucune mélodie samplée) en **Fa mineur à 105 BPM**, sur la batterie Iced Tea
re-découpée à 105 BPM et la basse sub :

- Couplets : Fm9 | Dbmaj9 | Bbm9 | C7(b9) — piano électrique FM type Rhodes, accords syncopés, couleur bande
- Refrains : Dbmaj9 | Eb(add9) | Cm7 | Fm9 — nappe de dents-de-scie, mélodie au synthé lead (portamento, vibrato, écho), chœurs synthétiques « ah »
- Pont : Bbm9 | Bbm9 | Gbmaj7 | C7(b9) — chœurs « ou », batterie étouffée qui s'ouvre
- Couplet 2 : arpège de notes pincées sur la 2e moitié ; craquements de vinyle en texture

Sorties : `out105/morceau_105bpm.mp3`, `stems/`, `loops/`, `koala_105_loops.zip`, `koala_105_stems.zip`.

### Boucles de samples (version 105 BPM)

Les boucles sont recalées à 105 BPM, accordées sur les accords écrits à l'endroit où elles jouent, avec entrée/sortie
par filtre + volume sur 1 mesure. Les couplets et refrains tournent sur des boucles longues pour poser un texte dessus :

| Où | Sample | Durée | Traitement |
|---|---|---|---|
| Intro, mesures 5-8 | Riff piano de l'intro de Still D.R.E. | 4 mesures | lo-fi, discret |
| Couplet 1 | Riff piano Still D.R.E. | 16 mesures | lo-fi ; piano électrique en accords tenus discrets |
| Refrains 1, 2, 3 | Synthé C.R.E.A.M. (-1 demi-ton) | 8 mesures chacun | adouci ; plus de lead synthé, de nappe ni de piano |
| Couplet 2 | Phrase Worst Comes to Worst (-3 demi-tons) | 16 mesures | adouci ; piano électrique léger, plus d'arpège |
| Pont, mesures 1-4 | Shook Ones | 4 mesures | « radio », discret |
| Outro, mesures 1-4 | Riff piano Still D.R.E. | 4 mesures | lo-fi, discret |

`--no-nods` pour la version sans samples. Le lead synthé et l'arpège sont désactivés (`USE_LEAD`, `USE_ARP`).
