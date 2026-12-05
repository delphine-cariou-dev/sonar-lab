# 🔊 Ping & Seek — cache-cache acoustique sous la thermocline

*TP interactif de traitement du signal sonar (dépôt `sonar-lab`).*

Application Python interactive pour explorer, pas à pas, la chaîne complète d'un
**sonar actif** : de l'environnement océanique (bathymétrie, température,
salinité, houle) jusqu'au signal reçu, au filtrage adapté et à la détection.

> Projet personnel de préparation à un poste d'ingénieur·e d'études en
> traitement du signal sonar.

## Principe

1. On choisit un point sur une **carte bathymétrique** (avec champs T/S à un instant t).
2. On indique l'**immersion** du sonar et les paramètres d'émission (fréquence, impulsion CW/LFM…).
3. Le simulateur trace les **rayons acoustiques** dans le profil de célérité local,
   calcule les **pertes de propagation**, la **réverbération** (surface, fond, volume),
   le **bruit ambiant** et l'**écho d'une cible**.
4. On fait varier **T, S, Hs** (houle Copernicus) et on compare à une référence.

## Modèles physiques

| Phénomène | Modèle |
|---|---|
| Célérité | Mackenzie (1981) |
| Absorption | Francois & Garrison (1982) |
| Propagation | Tracé de rayons 2D (équations de BELLHOP), fond incliné, TL incohérent |
| Réflexion de surface | Kirchhoff / Eckart (σ = Hs/4) |
| Réflexion de fond | Rayleigh fluide/fluide, sédiments vase → roche |
| Rétrodiffusion | Lambert (fond), Chapman-Harris (surface), Sv constant (volume) |
| Bruit ambiant | Wenz / Coates (vent dérivé de Hs, Pierson-Moskowitz) |
| Détection | Filtre adapté, CA-CFAR, Albersheim |

## Données

* **Synthétique** (par défaut) : environnement inspiré du Golfe de Gascogne
  (plateau, talus, canyons, panache de la Loire, eau méditerranéenne vers 1000 m), été/hiver.
* **Copernicus Marine**, autour de la Bretagne, via `scripts/telecharger_copernicus.py`
  (compte gratuit requis) :
  * `IBI_ANALYSISFORECAST_PHY_005_001` (1/36°) : température, salinité, bathymétrie ;
  * `IBI_ANALYSISFORECAST_WAV_005_005` (1/36°) : Hs (`VHM0`), période pic, direction ;
  * option `--produit glo` : équivalents globaux à 1/12°.

```bash
copernicusmarine login                                   # une seule fois
python scripts/telecharger_copernicus.py --date 2026-11-15             # zone Bretagne
python scripts/telecharger_copernicus.py --zone iroise --date 2026-08-15
python scripts/apercu_donnees.py data/bretagne_ibi_20261115.nc        # vérification visuelle
```

Zones prédéfinies : `bretagne` (−8/−1.8°E, 46/49.5°N), `iroise` (front d'Ouessant),
`talus` (talus continental et plaine abyssale), ou `--bbox` libre.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python app.py                    # puis ouvrir http://127.0.0.1:8050
```

## Structure

```
sonar_tp/
  physics.py       formules d'acoustique sous-marine
  environment.py   environnement synthétique + lecture NetCDF Copernicus
  propagation.py   tracé de rayons, champ de TL
  signals.py       impulsions, synthèse du signal reçu, filtre adapté, CFAR
  simulation.py    orchestration d’un ping (frégate -> sous-marin)
  display.py       écran PPI (vue « radar » du sonar)
  method_text.py   explications et équations affichées dans l’interface
  audio.py         son du ping (émission + échos transposés à leur fréquence réelle)
  figures.py       figures Plotly
app.py             interface Dash
assets/style.css   thème de l’interface
sonar_tp/submarine.py  dimensions et silhouette du sous-marin
sonar_tp/ship.py   frégate (sonar de coque), géométrie distance / relèvement / aspect
scripts/           téléchargement Copernicus + aperçu des données
docs/TP.md         énoncé du TP, étape par étape
tests/             tests unitaires
```

## Feuille de route

- [x] Formules physiques (célérité, absorption, bruit, interfaces)
- [x] Environnement synthétique
- [x] Tracé de rayons + TL
- [x] Synthèse du signal reçu (écho, bruit)
- [ ] Réverbération (surface, fond, volume)
- [x] Filtre adapté, CFAR, bilan sonar
- [x] Interface Dash : positionnement du sous-marin (carte, immersion, cap, vue de côté, profils)
- [x] Interface Dash : placement de la frégate (sonar de coque), coupe frégate → sous-marin
- [x] Interface Dash : ping du sonar de coque et visualisation du signal reçu
- [x] Écran PPI (vue radar) du résultat de ping
- [x] Script de téléchargement Copernicus (T/S, bathymétrie, Hs) + aperçu
- [x] Données Copernicus sélectionnables dans l’interface
- [x] Sonar remorqué à immersion variable (VDS), comparaison avec le sonar de coque
- [ ] Pour aller plus loin : réverbération, milieu dépendant de la distance, Doppler, formation de voies

## Détection par apprentissage profond

Voir [`ml/README.md`](ml/README.md) : génération de milliers d’images PPI simulées
(sous-marin, épaves, bancs de poissons), petit CNN PyTorch, comparaison au CFAR.

## Références

* R. J. Urick, *Principles of Underwater Sound*, 3ᵉ éd.
* X. Lurton, *An Introduction to Underwater Acoustics*, Springer.
* F. B. Jensen et al., *Computational Ocean Acoustics*, Springer.
* M. B. Porter, *The BELLHOP Manual and User's Guide*.
