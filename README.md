# 🔊 Sonar Lab — TP interactif de traitement du signal sonar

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
* **Copernicus Marine** : `GLOBAL_ANALYSISFORECAST_PHY_001_024` (T, S, bathymétrie)
  et `GLOBAL_ANALYSISFORECAST_WAV_001_027` (Hs = `VHM0`), via le script
  `scripts/telecharger_copernicus.py` (compte Copernicus gratuit requis).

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
  signals.py       impulsions, synthèse du signal reçu, filtre adapté, CFAR   (à venir)
  simulation.py    orchestration d'un ping                                     (à venir)
  figures.py       figures Plotly                                              (à venir)
app.py             interface Dash                                              (à venir)
scripts/           téléchargement Copernicus
docs/TP.md         énoncé du TP, étape par étape
tests/             tests unitaires
```

## Feuille de route

- [x] Formules physiques (célérité, absorption, bruit, interfaces)
- [x] Environnement synthétique
- [ ] Tracé de rayons + TL
- [ ] Synthèse du signal reçu (écho, réverbération, bruit)
- [ ] Filtre adapté, CFAR, bilan sonar
- [ ] Interface Dash
- [ ] Données Copernicus (T/S + Hs)
- [ ] Pour aller plus loin : milieu dépendant de la distance, Doppler, formation de voies

## Références

* R. J. Urick, *Principles of Underwater Sound*, 3ᵉ éd.
* X. Lurton, *An Introduction to Underwater Acoustics*, Springer.
* F. B. Jensen et al., *Computational Ocean Acoustics*, Springer.
* M. B. Porter, *The BELLHOP Manual and User's Guide*.
