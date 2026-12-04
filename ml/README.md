# Détection de sous-marin par apprentissage profond (images PPI simulées)

Objectif : à partir d'une image d'écran sonar (PPI traité), décider si un
sous-marin est présent, **mieux que le détecteur classique (CFAR)** à taux de
fausse alarme égal.

## Pourquoi ce n'est pas trivial

Si les images « sans sous-marin » ne contenaient que du bruit, un simple seuil
suffirait. On ajoute donc des **leurres** aussi brillants que le sous-marin :

| Objet | Modèle | Ce qui le distingue |
|---|---|---|
| Sous-marin | 3 points brillants (avant, kiosque, arrière) sur 100 m·\|cos(aspect)\|, vraies arrivées multitrajets du tracé de rayons | forme allongée, échos multiples rapprochés |
| Épave | 2-3 points sur 20-60 m, posée sur le fond | quasi ponctuelle, un seul trajet |
| Banc de poissons | 20-40 diffuseurs sur 80-300 m | tache diffuse, fluctuante |

Chaque objet est atténué au hasard pour que son RSB (après filtre adapté, par
échantillon) tombe entre 16 et 36 dB : **la luminosité ne suffit plus**, il faut
reconnaître la forme. Résultat attendu pour la référence CFAR : AUC ≈ 1 sans
leurre, ≈ 0,65 avec leurres.

## Données

- Une **scène** = un vrai ping (environnement Copernicus, tracé de rayons, bruit,
  sonar de coque ou remorqué, positions et immersion aléatoires). On ne garde que
  les scènes où le sous-marin est physiquement atteignable et dans l'image.
- Chaque scène donne 8 images : avec / sans sous-marin, leurres et bruit retirés à
  chaque fois. Avec et sans sous-marin partagent donc la même scène : seule la
  présence du sous-marin change (pas de biais caché entre les deux classes).
- Image **polaire** 128 relèvements × 128 distances (0-8 km), RSB local en dB
  ramené dans [0, 1].
- Jeux train / val / test issus de **graines différentes**, donc de scènes
  différentes : pas de fuite de données.

## Modèle

Petit CNN (`ml/model.py`, ~0,3 M paramètres) : 4 blocs de deux convolutions 3×3,
**padding circulaire en relèvement** (0° = 360°), max-pooling, puis max + moyenne
globales et deux couches denses. Perte `BCEWithLogitsLoss`, Adam, réduction du
pas d'apprentissage sur plateau, arrêt anticipé sur l'AUC de validation.
Augmentation : rotation circulaire et miroir en relèvement (jamais en distance).

## Commandes (depuis la racine du dépôt)

```bash
# 1. Données (~8 min pour 400 scènes)
python ml/generate.py data/ml/train --scenes 400 --images 8 --seed 0
python ml/generate.py data/ml/val   --scenes 80  --images 8 --seed 1
python ml/generate.py data/ml/test  --scenes 80  --images 8 --seed 2

# 2. Entraînement
python ml/train.py data/ml --epochs 25

# 3. Évaluation face au CFAR
python ml/evaluate.py data/ml/test data/ml/runs/cnn/best.pth
```

Test de **changement de domaine** : entraîner sur une saison, tester sur l'autre.

```bash
python ml/generate.py data/ml_aout/train --scenes 400 --seed 0 --env bretagne_ibi_20260815.nc
python ml/generate.py data/ml_aout/val   --scenes 80  --seed 1 --env bretagne_ibi_20260815.nc
python ml/generate.py data/ml_aout/test_novembre --scenes 80 --seed 2 --env bretagne_ibi_20261115.nc
```

## Métriques

- **Courbe ROC et AUC** : probabilité de détection (Pd) en fonction du taux de
  fausse alarme (Pfa), indépendante du seuil.
- **Pd à Pfa = 5 % et 1 %** : le point de fonctionnement d'un opérateur.
- **AUC sans / avec leurres** : où le CNN apporte quelque chose.
- **Pd en fonction du RSB** : à partir de quel RSB chaque détecteur « voit ».

## Limites (à dire en entretien)

- **Écart simulation-réalité** (*sim-to-real gap*) : le réseau apprend notre
  simulateur. Des différences de modélisation entre sous-marin et leurres
  (multitrajets calculés pour le sous-marin, trajet moyen pour les leurres)
  peuvent servir de raccourci (*shortcut learning*). Remèdes : modèles de leurres
  plus riches, randomisation de domaine, puis données réelles et ajustement fin.
- Pas encore de réverbération ni de cibles en mouvement (Doppler, suivi sur
  plusieurs pings), qui sont les vrais indices opérationnels.
