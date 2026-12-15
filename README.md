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

### Structure (version 105 BPM, 124 mesures, 4 min 48)

| Début | Section | Mesures | Boucle de sample |
|---|---|---|---|
| 0:00 | Intro | 8 | Still D.R.E. discret (mesures 5-8) |
| 0:18 | Couplet 1 | 24 | Still D.R.E. à mi-vitesse (8 mesures, une octave plus bas, lo-fi léger) + piano électrique en accords tenus |
| 1:13 | Refrain 1 | 12 | C.R.E.A.M. |
| 1:40 | Couplet 2 | 24 | Worst Comes to Worst (2 phrases alternées, 0:00,9 et 0:34,8 de l'original, +4 demi-tons) + piano électrique léger |
| 2:35 | Refrain 2 | 12 | C.R.E.A.M. |
| 3:02 | Pont | 8 | Shook Ones discret, chœurs « ou », batterie étouffée |
| 3:21 | Couplet 3 | 16 | Still D.R.E. (lo-fi) + piano électrique léger |
| 3:57 | Refrain 3 | 12 | C.R.E.A.M. |
| 4:25 | Outro | 8 | Still D.R.E. discret, batterie qui s'éteint |

Les boucles sont recalées à 105 BPM, accordées sur les accords écrits à l'endroit où elles jouent
(C.R.E.A.M. -1 demi-ton, Worst Comes to Worst +4, Still D.R.E. et Shook Ones tels quels), entrée/sortie par filtre + volume.

### Coupures rythmiques

La batterie est séparée en 3 bandes (graves = kick, médiums = caisse claire, aigus = charleston) ; la basse sub suit le kick.
Coupures (table `CUTS` dans `compose_original.py`, `--no-cuts` pour les retirer) :

- **Arrêts complets avec reprise** (batterie + basse) : fins des mesures 8 et 24 du couplet 1, 8/16/24 du couplet 2, 8/16 du couplet 3, fin des refrains 1 et 2
- **Charleston coupé** : couplet 1 mes. 12-13, refrain 1 mes. 4, couplet 2 mes. 20, refrain 2 mes. 6, couplet 3 mes. 1 et 12, refrain 3 mes. 8
- **Caisse claire coupée** : couplet 1 mes. 16, refrain 1 mes. 8 (temps 3-4), couplet 2 mes. 13-14, couplet 3 mes. 1 et 12, refrain 3 mes. 12
- **Kick + basse coupés** : couplet 1 mes. 16 et 20, couplet 2 mes. 1-2 (le couplet démarre sans kick ni basse, reprise mesure 3), couplet 2 mes. 20, refrain 3 mes. 4

## Mix et master style grime UK (`mix_grime.py`)

```bash
python3 mix_grime.py out105
```

À partir des stems de `out105/stems` :

- **Batterie** : grave du kick +2 dB, corps de caisse claire à 210 Hz, carton à 450 Hz retiré, claquant à 5,2 kHz +3,5 dB, air à 11 kHz,
  renforcement des attaques, compression parallèle, crêtes arrondies (facteur de crête 11,8 → 14 dB).
- **Sub** : mono, saturation parallèle (harmoniques 90-900 Hz audibles sur téléphone), plus en avant, sidechain marqué sur le kick.
- **Musique** (piano, nappe, chœurs, samples) : passe-haut 200 Hz, creux à 350 Hz, présence 3 kHz, élargissement stéréo, sidechain.
- **Vinyle** baissé de 6 dB.
- **Bus** : graves mono sous 120 Hz, compression de colle, saturation légère.
- **Master** : présence 3,5 kHz, air 12 kHz, limiteur sans écrêtage → **-10,3 LUFS, -1,0 dBTP** (version « moins de grain » : plus d'écrêtage sur la batterie ni le master, saturation du sub et de l'effet lo-fi réduites, vinyle baissé).

Sorties : `out105/grime/morceau_105bpm_grime_master.mp3` / `.wav`, stems mixés (batterie, sub, musique) et `koala_105_grime.zip`.

## Effets sur une boucle (`fx_dirty.py`)

```bash
python3 fx_dirty.py out105/pack/2_SAMPLES/SAMPLE_STILLDRE_8bars_105_Fm.wav out105/fx/SAMPLE_STILLDRE_halfspeed_crush_dirty_16bars_105_Fm.wav
```

Vitesse divisée par 2 façon disque (2 fois plus long, une octave plus bas, reste en Fa mineur), effet crush
(8 bits, 11 kHz, 70 % mélangé) et effet « beat dirty » (saturation asymétrique, médiums 700 Hz-2,5 kHz en avant,
bande 70 Hz-6,5 kHz, souffle, craquements, compression). Traitement bouclé : pas de raccord audible.
Options : `--speed 0.5`, `--bits 8`, `--crush-sr 11025`.

### Still D.R.E. : boucle externe + cut-off

`EXTERNAL_LOOPS` dans `compose_original.py` remplace la boucle Still D.R.E. par
`out105/fx/SAMPLE_STILLDRE_halfspeed_propre_16bars_105_Fm.wav` (mi-vitesse x2, version propre de `fx_dirty.py` :
`--bits 10 --crush-sr 16000 --crush-mix 0.3 --drive 1.8 --noise 0.25`), passée dans un **filtre passe-bas résonant
automatisé** (`CUTOFF`) : ouverture 350 Hz → 3,5 kHz sur l'intro, sur les couplets ouverture 500 Hz → 4,2 kHz
puis ondulation lente (toutes les 4 mesures) et fermeture sur les 2 dernières mesures, fermeture 3,5 kHz → 300 Hz sur l'outro.

### Passe de nettoyage (`CLEAN = True` dans `compose_original.py`)

- Craquements de vinyle supprimés (piste S8 retirée)
- Still D.R.E. repris directement depuis le sample séparé, ralenti 4 fois (= deux mi-vitesses, deux octaves plus bas),
  **sans** lo-fi, crush ni saturation ; seul le filtre passe-bas résonant automatisé (cut-off) est conservé
- Shook Ones « radio » sans saturation
- Piano électrique sans effet de bande, trémolo réduit
- Réverbs allégées (piano 0,12, nappe 0,22, chœurs 0,28, samples 0,2)
- Mix grime : saturation du sub réduite (0,06), creux supplémentaire à 250 Hz sur la partie mélodique
- Mesure : aigus parasites sur la 1re mesure de l'intro -46 dB → -105 dB

## greenfield_add.py — ajout des derniers samples sur un morceau existant

`python3 greenfield_add.py greenfield/greenfield_morceau_105bpm.mp3 greenfield/`

Repart d'un rendu 105 BPM (Fa mineur) et y superpose les dernières loops Still D.R.E.
(version ralentie propre + version half-speed crush/dirty) :
intro 1-8 (le filtre s'ouvre), couplet 1 mesures 9-24 et couplet 3 1-16 (filtre qui ondule),
pont 5-8 (version dirty, filtre qui monte), outro 1-8 (le filtre se ferme).

Chaîne par couche : HPF 120 Hz → distorsion tanh → passe-bas résonant automatisé (cut-off) →
compression 3:1 → reverb 2,2 s (28 %) → sidechain léger sur les kicks détectés.
Master : sonie alignée sur l'original, limiteur, true peak ≤ −1 dBTP.
Sorties : `greenfield_morceau_105bpm_samples.wav/.mp3`, `STEM_samples_ajoutes_105.wav`, `rapport_ajouts.json`.

## grime_edit.py — édit grime 140 BPM

`python3 grime_edit.py greenfield/greenfield_morceau_105bpm_samples.wav greenfield/grime`

- Sépare le mix avec Demucs, garde la musique (other + vocals), accélère de 105 à 140 BPM sans changer la tonalité.
- Nouvelle batterie grime (one-shots Iced Tea + clap) : snare sur le 3e temps, kicks syncopés,
  charleston en croches avec roulements doubles et en triolets.
- Basse eskibeat (carré filtré + sub) sur les fondamentales, avec une chute de pitch en fin de phrase.
- Édits :
  - intro filtrée sans kick ;
  - arrêt sur la dernière mesure des couplets ;
  - pont en half-time ;
  - rewinds à la fin des refrains 1 et 2.
- Master −9,7 LUFS, −1 dBTP.

Sorties : `greenfield_grime_edit_140bpm.wav/.mp3`, plus les stems drums, basse et musique.

Variante sans le Still D.R.E. d'origine, remplacé par le sample ralenti :

    python3 compose_original.py samples/ out105_sansdre --skip STILLDRE
    python3 grime_edit.py --stems out105_sansdre/stems greenfield/grime_dre_ralenti

La musique est reconstruite à partir des stems 105 (sans Demucs, donc sans résidus de l'ancienne batterie).
Le sample mi-vitesse (`out105/fx`) est recalé à 140 BPM et passe par la chaîne : distorsion, cut-off résonant,
compression, reverb.
- Version propre : intro, couplet 1, couplet 3, outro.
- Version crush/dirty : fin du pont.

## dre_replace_105.py — greenfield1 avec la dernière version du Still D.R.E.

`python3 dre_replace_105.py out105_sansdre/stems greenfield/dre_derniere_version greenfield/greenfield1_morceau_105bpm_samples.mp3`

Reprend le morceau à 105 BPM à partir des stems sans DRE d'origine. Le sample mi-vitesse (version propre ; crush/dirty dans le pont) est ajouté avec distorsion, cut-off, compression, reverb et sidechain. Sonie alignée sur la référence, −1 dBTP.

## stretch_bpm.py — changement de tempo

`python3 stretch_bpm.py 105 95 greenfield/95bpm <morceau.wav> [stems...]`

Change le tempo sans toucher à la tonalité (rubberband). La sonie d'origine est conservée, −1 dBTP.

## export_pack_95.py — pack Koala 95 BPM

    python3 compose_original.py samples/ out95 --bpm 95 --skip STILLDRE
    python3 export_pack_95.py out95 greenfield/pack95/pack_95

Contenu :
- One-shots : batterie, clap, notes de sub, accords piano/nappe, chops de samples.
- Boucles drums complètes et séparées (kick, snare, charleston).
- Boucles de sub et de mélodies.
- Stems alignés à 0:00, avec le master.

Le fichier LISEZMOI.txt est inclus.
