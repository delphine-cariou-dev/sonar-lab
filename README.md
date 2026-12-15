# 🔊 Ping & Seek — cache-cache acoustique sous la thermocline

*Simulateur pédagogique de sonar actif (dépôt `sonar-lab`).*

Application Python interactive (Dash / Plotly) pour comprendre, pas à pas, comment on
détecte un **sous-marin** ou une **mine** avec un sonar : de l'environnement océanique
(bathymétrie, température, salinité, houle) jusqu'au signal reçu, au filtre adapté, à la
détection CFAR, aux écrans opérateur (PPI, waterfall, SAS) et à la classification par IA.

> Projet personnel de préparation à un entretien d'ingénieure d'études en traitement du
> signal sonar. **Outil pédagogique** : modèles simplifiés, aucune validation sur données
> réelles.

## Deux modes

| Mode | Scène | Ce qu'on regarde |
|---|---|---|
| **Lutte anti-sous-marine** | frégate (sonar de coque ou sonar remorqué à immersion variable, VDS) et sous-marin, données Copernicus été / hiver | propagation, bilan sonar, signal reçu, PPI, waterfall, image SAS, détection IA |
| **Chasse aux mines** | drone avec sonar latéral / SAS au-dessus d'un fond avec mines cylindriques, mines tronconiques et rochers | image sonar et ombres portées, détection, classification par règles puis par CNN, son du ping |

## Déroulé type (lutte anti-sous-marine)

1. **La mer** : choisir les données (été ou hiver). Champs affichables sur la carte :
   bathymétrie, température, salinité, célérité, houle Hs, vent calculé.
2. **Placer** le sous-marin (immersion, cap, vitesse) et la frégate, sur la carte ou dans
   la vue zoomée. Scénario par défaut : frégate en eau profonde, sous-marin à **11 km** et
   **100 m** d'immersion, **20 nœuds**.
3. **Régler le sonar** : coque ou remorqué (immersion, longueur de remorque), fréquence,
   niveau source, impulsion CW ou LFM, durée, bande, site, ouverture. Houle et bruit
   ambiant sont pris en compte par défaut.
   Le bouton **« Réglages conseillés »** propose des réglages pour suivre un sous-marin
   dont on connaît la position :
   * immersion du remorqué : balayage de 20 à 300 m par **tracé de rayons**, on garde
     l'immersion qui minimise les pertes sans rebond sur le fond ; le sonar de coque n'est
     conseillé que s'il fait presque aussi bien ;
   * fréquence (0,5 à 20 kHz) : meilleur compromis entre absorption (aller-retour) et bruit
     ambiant de Wenz, à la distance du sous-marin ;
   * bande LFM ≈ f0/3 (la plus large qu'un transducteur émet), durée la plus longue qui
     évite la zone aveugle, site géométrique, ouverture verticale 12°.
4. **Ping** : l'appli ouvre l'onglet **Bilan sonar** avec l'équation du sonar chiffrée
   (SE = SL − 2·TL + TS − (NL − DI) − DT) et le verdict détecté / non détecté.

### Onglets de résultats

| Onglet | Contenu |
|---|---|
| Signal reçu | signal brut, sortie du filtre adapté, seuil CFAR, échos détectés |
| Écran PPI | vue « radar » du ping, zone aveugle (cercle) |
| Waterfall | pings successifs empilés dans le temps : relèvement-temps et distance-temps ; le sous-marin trace une oblique, une épave une verticale |
| Image SAS | données brutes avant focalisation et image focalisée par rétroprojection |
| Bilan sonar | équation du sonar avec les valeurs du ping, seuil de détection |
| Pertes selon la profondeur | TL en fonction de l'immersion à la distance du sous-marin |
| Trajets | familles de trajets (rebonds surface / fond) qui atteignent le sous-marin |
| Comparaison | comparaison avec un ping figé comme référence |
| IA | détection par CNN (PPI + SAS), seuil de Neyman-Pearson réglable (Pfa 5 % ou 1 %), colonne « pourquoi » |

Chaque figure est accompagnée de ses **équations** et d'infobulles.

## Modèles physiques

| Phénomène | Modèle |
|---|---|
| Célérité | Mackenzie (1981) |
| Vent | déduit de Hs, mer pleinement développée (Pierson-Moskowitz) |
| Propagation | tracé de rayons 2D inspiré de BELLHOP (réfraction, Snell-Descartes), fond incliné, TL incohérent |
| Absorption | Francois & Garrison (1982) |
| Surface | réflexion, pertes par diffusion sur la surface agitée (Kirchhoff / Eckart, σ = Hs/4) |
| Fond | réflexion Rayleigh fluide / fluide, sédiments de la vase à la roche |
| Bruit ambiant | Wenz (vent, trafic), indice de directivité de l'antenne |
| Cible | TS = 10 + 15·|sin(aspect)| dB |
| Détection | filtre adapté, CA-CFAR (Pfa = 10⁻⁶), seuil d'Albersheim |
| Chasse aux mines | rétrodiffusion du fond (Lambert), ombres portées, speckle multi-vues |

**Non modélisés** : diffraction (les zones d'ombre sont trop « franches »), interférences
dans TL, effet Doppler, réverbération en lutte anti-sous-marine, pistage (pas de filtre de
Kalman). L'ouverture du faisceau est réglée en degrés, indépendamment de la fréquence.
L'image SAS est idéalisée : navigation parfaite, milieu homogène, cible immobile.

## Détection et classification par IA

Voir [`ml/README.md`](ml/README.md).

* **Lutte anti-sous-marine** : milliers de scènes simulées avec leurres (épaves, bancs de
  poissons), CNN sur vignettes. Étude d'ablation sur le jeu de test :

  | Entrées | AUC | Pd à Pfa 5 % | Pd à Pfa 1 % |
  |---|---|---|---|
  | Caractéristiques expertes + régression logistique | 0,71 | 11 % | — |
  | PPI | 0,929 | 64 % | 46 % |
  | PPI + SAS | 0,999 | 99,8 % | 98,3 % |
  | PPI + SAS + profondeur | 0,999 | 99,8 % | 97,9 % |

  La profondeur n'apporte rien : elle est calculée et affichée, mais pas donnée au réseau.
  Le gain du SAS est une **borne haute** (vignette idéalisée).
* **Chasse aux mines** : CNN (`ml/mines_cnn.py`) contre règles sur les ombres, à fausses
  alarmes égales : Pd 99,9 % contre 65 % sur tous les fonds, 98 % contre 30 % sur fond
  rocheux.

## Données

* **Copernicus Marine**, autour de la Bretagne, via `scripts/telecharger_copernicus.py`
  (compte gratuit requis) :
  * `IBI_ANALYSISFORECAST_PHY_005_001` (1/36°) : température, salinité, bathymétrie ;
  * `IBI_ANALYSISFORECAST_WAV_005_005` (1/36°) : Hs (`VHM0`), période pic, direction ;
  * option `--produit glo` : équivalents globaux à 1/12°.
* **Synthétique** : utilisé seulement si aucun fichier Copernicus n'est présent dans `data/`.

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
python -m pytest tests           # tests unitaires
```

## Structure

```
app.py               interface Dash (deux modes, callbacks)
assets/style.css     thème de l'interface
sonar_tp/
  physics.py         formules d'acoustique sous-marine (célérité, absorption, bruit, interfaces, vent)
  environment.py     données Copernicus (NetCDF) ou environnement synthétique
  propagation.py     tracé de rayons, champ de TL, trajets vers la cible
  signals.py         impulsions CW / LFM, synthèse du signal reçu, filtre adapté, CFAR
  simulation.py      orchestration d'un ping ; trajets atteignant le sous-marin (réglages conseillés)
  display.py         écran PPI
  figures.py         figures Plotly (carte, coupes, bilan, PPI, waterfall, SAS, chasse aux mines)
  equations.py       équations affichées sous chaque figure
  method_text.py     infobulles et explications
  audio.py           son du ping (émission + échos)
  mines.py           chasse aux mines : fond, mines, rochers, image sonar, règles
  ship.py            frégate (sonar de coque, VDS), géométrie distance / relèvement / aspect
  submarine.py       dimensions et silhouette du sous-marin
ml/
  waterfall.py       pings successifs pour l'onglet Waterfall (même scène que l'onglet IA)
  sas.py             image SAS (rétroprojection)
  infer2.py          détection IA dans l'appli (CNN, seuil de Neyman-Pearson)
  ...                génération des données, entraînement, évaluation (voir ml/README.md)
scripts/             téléchargement Copernicus + aperçu des données
tests/               tests unitaires
```

## Feuille de route

- [x] Formules physiques, données Copernicus été / hiver, vent calculé
- [x] Tracé de rayons, TL, zones d'ombre
- [x] Filtre adapté, CFAR, bilan sonar avec l'équation du sonar chiffrée
- [x] Sonar de coque et sonar remorqué à immersion variable
- [x] Écrans opérateur : PPI, waterfall, image SAS
- [x] Réglages conseillés par tracé de rayons et compromis absorption / bruit
- [x] Détection IA (PPI + SAS) et seuil de Neyman-Pearson
- [x] Mode chasse aux mines, classification par règles puis par CNN
- [ ] Valider les pertes de propagation contre BELLHOP (via `arlpy` ou `aubellhop`)
- [ ] Pistage des contacts (filtre de Kalman), effet Doppler
- [ ] Réverbération en lutte anti-sous-marine, faisceau lié à la taille d'antenne

## Ce qui existe déjà

Ce simulateur refait, en simplifié, des briques existantes : le tracé de rayons
**BELLHOP** (Acoustics Toolbox, M. B. Porter) et les **aides à la décision tactique**
des marines, qui prédisent la portée de détection et conseillent l'immersion du sonar et
l'impulsion. L'objectif n'est pas d'innover mais de comprendre la chaîne de bout en bout.

## Références

* R. J. Urick, *Principles of Underwater Sound*, 3ᵉ éd.
* X. Lurton, *An Introduction to Underwater Acoustics*, Springer.
* F. B. Jensen et al., *Computational Ocean Acoustics*, Springer.
* M. B. Porter, *The BELLHOP Manual and User's Guide*.
