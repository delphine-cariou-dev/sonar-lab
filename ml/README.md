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

---

## Version 2 · chaîne à deux étages (CFAR puis classification de vignettes)

### Pourquoi une v2

La v1 (un CNN sur l'écran complet 128×128) plafonnait (AUC 0,72). Quatre causes :

1. **Résolution** : une case de 62,5 m contient tout le sous-marin, qui ressemble alors à n'importe quel point brillant.
2. **Raccourci (*shortcut learning*)** : les classes n'avaient pas les mêmes niveaux, donc « brillant = banc » marchait à l'entraînement.
3. **Bruit d'étiquettes (*label noise*)** : certaines images « avec sous-marin » ne le montraient pas.
4. **Hors distribution (*out-of-distribution*)** : un vrai ping à 55 dB ne ressemblait à rien de connu.

### Ce qui change

| | v1 | v2 |
|---|---|---|
| Question posée | « y a-t-il un sous-marin dans l'écran ? » | ① CFAR : « y a-t-il un écho ? » ② CNN : « quel objet ? » |
| Entrée du réseau | écran 128×128, cases de 62,5 m × 2,8° | vignette 32×64, cases de 4 m × 1° |
| Classes | 2 | 4 : bruit, sous-marin, épave, banc |
| Niveaux | 16-36 dB, différents par classe | 14-55 dB, **même plage pour toutes les classes** |
| Trajets multiples | sous-marin seulement | **même modèle pour tous les objets** (`ml/objects.py`) |
| Impulsions | celle du ping | CW 100 ms, LFM 200 ms · 1 kHz, LFM 1 s · 500 Hz |
| Référence | CFAR (écho le plus fort) | descripteurs experts + régression logistique (`ml/features.py`) |

### Fichiers

- `ml/objects.py` : formes des objets (points brillants), communes au jeu de données et à l'appli.
- `ml/patches.py` : rendu des écrans et vignettes (faisceau, filtre adapté, bruit).
- `ml/generate_patches.py` : jeu de vignettes équilibré + `apercu.png`.
- `ml/model_patch.py` : `PatchCNN` (noyaux 3×5, plus longs en distance).
- `ml/train_patches.py` : entraînement, choix du meilleur modèle par l'AUC « sous-marin contre le reste ».
- `ml/features.py` : la référence « opérateur » (longueur de l'écho, points brillants, étendue…).
- `ml/evaluate_patches.py` : matrice de confusion, ROC, Pd à Pfa 5 % et 1 %, origine des fausses alarmes, Pd selon le RSB (CW contre LFM).
- `ml/infer2.py` : la chaîne complète sur le ping de l'appli (onglet IA).

### Commandes (depuis la racine du dépôt)

```bash
python ml/generate_patches.py data/ml2/train --n 24000 --seed 0
python ml/generate_patches.py data/ml2/val --n 4000 --seed 1
python ml/generate_patches.py data/ml2/test --n 4000 --seed 2
python ml/train_patches.py data/ml2 --epochs 30
python ml/evaluate_patches.py data/ml2/test data/ml2/runs/cnn_vignettes/best.pth
python app.py
```

L'onglet IA utilise automatiquement le dernier `data/ml2*/runs/*/best.pth`, et le seuil à Pfa 5 % de l'évaluation.

### Questions à se poser sur les résultats

- Le CNN fait-il mieux que les descripteurs experts ? Si non, le deep learning n'apporte rien ici.
- Les fausses alarmes viennent-elles surtout des épaves ? Un sous-marin vu par le travers (*broadside*) est court en distance, comme une épave.
- La CW (100 ms, soit 75 m de résolution) est-elle nettement moins bonne que la LFM (0,75 à 1,5 m) ?

---

## Version 3 · PPI + SAS + profondeur + bathymétrie

La v2 confondait surtout sous-marins et épaves. Or une épave est **posée sur le fond**, un sous-marin
est **en pleine eau**. La v3 donne au réseau trois sources :

| Entrée | Contenu | Ce qu'elle apporte |
|---|---|---|
| `ppi` | vignette PPI 32 × 64 (1° × 4 m) | forme en distance |
| `sas` | vignette SAS 64 × 64 (2 m), recentrée sur l'écho le plus fort du faisceau | forme en distance **et** en travers |
| `depth` | profondeur estimée (antenne verticale de 6 m, formation de voies en site), profondeur du fond, hauteur au-dessus du fond | posé sur le fond ou en pleine eau |

Profondeur des objets à la génération : épave sur le fond, sous-marin entre 15 m et le fond (500 m max),
banc n'importe où. Fond tiré entre 60 et 3 000 m. Les échos multitrajets arrivent avec l'angle de
leur « image » (surface ou fond) : leur profondeur apparente est fausse, comme en vrai. Le reflet en
surface arrive en même temps que l'écho direct (miroir de Lloyd) : seule l'antenne verticale, qui voit
un pic par trajet, permet de garder le bon.

### Commandes (étude d'ablation : que rapporte chaque source ?)

```bash
python ml/generate_patches.py data/ml3/train --n 24000 --seed 0
python ml/generate_patches.py data/ml3/val --n 4000 --seed 1
python ml/generate_patches.py data/ml3/test --n 4000 --seed 2
python ml/train_patches.py data/ml3 --inputs ppi --epochs 30
python ml/train_patches.py data/ml3 --inputs ppi,sas --epochs 30
python ml/train_patches.py data/ml3 --inputs ppi,sas,depth --epochs 30
python ml/evaluate_patches.py data/ml3/test data/ml3/runs
```

L'onglet IA utilise le modèle entraîné en dernier.
