r"""
Textes explicatifs (Markdown + LaTeX/MathJax) du panneau « Comment c'est calculé »
et des infobulles de l'interface.
"""

# ---------------------------------------------------------------------------
# Panneau « Comment c'est calculé »
# ---------------------------------------------------------------------------
GRILLE = r"""
#### 1. Géométrie : une coupe verticale 2D

On ne calcule pas tout l'océan en 3D : on se place dans le **plan vertical qui contient la frégate et le
sous-marin** (relèvement frégate → sous-marin). Les coordonnées sont la distance horizontale $r$ et la
profondeur $z$ (positive vers le bas). Hypothèse « N×2D » : l'énergie se propage dans ce plan, avec une
symétrie cylindrique autour de la verticale de la source.

* **Bathymétrie** $z_b(r)$ : lue dans la grille Copernicus (interpolation bilinéaire) en ~700 points le
  long de la coupe ; le fond peut être incliné.
* **Célérité** $c(z)$ : calculée à partir du profil $T(z)$, $S(z)$ **au point de la frégate** (équation de
  Mackenzie), prolongé sous son fond par le profil du point le plus profond de la coupe. Le milieu est
  supposé **stratifié** : $c$ ne dépend que de $z$.

#### 2. Les rayons

Le sonar émet un **éventail de rayons** de $-85°$ à $+85°$. Chaque rayon suit les équations de
l'acoustique géométrique (forme utilisée par BELLHOP), en abscisse curviligne $s$ :

$$
\frac{dr}{ds} = c\,\xi,\qquad \frac{dz}{ds} = c\,\zeta,\qquad
\frac{d\xi}{ds} = 0,\qquad \frac{d\zeta}{ds} = -\frac{1}{c^2}\frac{dc}{dz}
$$

avec $\xi = \cos\theta / c$ et $\zeta = \sin\theta / c$. La conservation de $\xi$ est la **loi de
Snell-Descartes** : $\cos\theta / c = \text{cte}$. Un rayon se courbe donc toujours **vers les
célérités faibles** — d'où la zone d'ombre sous une thermocline. Intégration numérique :
**Runge-Kutta d'ordre 2** (point milieu) avec un pas $\Delta s$ constant ; le temps de trajet
s'accumule par $d\tau = ds / c$.

Chaque rayon transporte une **fraction de la puissance émise**, pondérée par le diagramme vertical du sonar
$B(\theta)$ (gaussien, $-3$ dB à $\pm$ ouverture/2, lobes secondaires à $-25$ dB) :

$$
E_0 = B(\theta_0)\,\frac{\cos\theta_0\,\Delta\theta}{2}
$$

#### 3. La grille de pertes (TL)

Le champ de pertes est calculé sur une **grille régulière** de $N_r \times N_z$ cellules rectangulaires
$(\Delta r, \Delta z)$ dans la coupe. Méthode du **comptage de rayons (densité d'énergie)** : chaque pas de
chaque rayon dépose son énergie $E\,\Delta s$ dans la cellule qu'il traverse :

$$
H_{ij} = \sum_{\text{pas dans la cellule } (i,j)} E\,\Delta s
$$

Une cellule à la distance $r$ représente en réalité un **anneau** de volume $2\pi r\,\Delta r\,\Delta z$
(symétrie cylindrique). L'intensité relative à celle mesurée à 1 m dans l'axe vaut :

$$
\frac{I}{I_0}(r,z) = \frac{2\,H}{r\,\Delta r\,\Delta z}
\qquad\Longrightarrow\qquad TL = -10\log_{10}\frac{I}{I_0}
$$

La grille est ensuite **lissée** (filtre gaussien, $\sigma$ = 1,2 cellule) pour atténuer le bruit
d'échantillonnage dû au nombre fini de rayons. Contrôle : en milieu isocélère sans fond, on retrouve
$TL = 20\log_{10} R$ à moins de 1 dB (test unitaire du dépôt).

C'est un modèle **incohérent** : on additionne des intensités, pas des pressions. Il n'y a donc pas de
figures d'interférence (convergences, franges de Lloyd), seulement les tendances moyennes.

#### 4. La zone d'ombre

Une cellule est **éclairée** si au moins un rayon y passe **sans avoir touché le fond** (trajet direct
ou réfléchi en surface). Les autres cellules d'eau forment la **zone d'ombre** (grisé sur la coupe) : on
ne peut y recevoir que de l'énergie renvoyée par le fond, plus faible et arrivant en retard (erreur de
distance). Le masque est légèrement lissé pour éviter les trous dus au nombre fini de rayons.

#### 5. Les trajets qui atteignent le sous-marin

On place une **fenêtre** de $\pm w_r$ en distance et de $\pm w_z$ en profondeur autour du sous-marin. Les
pas de rayons qui y tombent sont **regroupés par signature** (nombre de réflexions en surface $n_S$ et sur
le fond $n_F$). Chaque famille $k$ donne une intensité $I_k$ (même formule que la grille, sur la fenêtre)
et un temps de trajet moyen $\tau_k$. Ce sont les trajets colorés de la coupe.
"""

INTERFACES = r"""
#### Absorption (Francois & Garrison, 1982)

L'eau de mer absorbe le son par relaxation chimique (acide borique, sulfate de magnésium) et par viscosité :

$$
\alpha = \frac{A_1 P_1 f_1 f^2}{f_1^2 + f^2} + \frac{A_2 P_2 f_2 f^2}{f_2^2 + f^2} + A_3 P_3 f^2
\quad\text{(dB/km, } f \text{ en kHz)}
$$

les coefficients dépendant de $T$, $S$, $z$ et du pH. Le long d'un rayon : $E \leftarrow E\cdot 10^{-\alpha\,\Delta s/10}$. Ordre de grandeur : ~0,06 dB/km à 1 kHz, ~0,4 dB/km à 7 kHz, ~3 dB/km à 30 kHz.
C'est la raison pour laquelle **la portée diminue quand la fréquence augmente**.

#### Célérité (Mackenzie, 1981)

$$
c = 1448{,}96 + 4{,}591\,T - 5{,}304\cdot10^{-2}T^2 + 2{,}374\cdot10^{-4}T^3 + 1{,}340\,(S-35)
+ 1{,}630\cdot10^{-2}z + 1{,}675\cdot10^{-7}z^2 - 1{,}025\cdot10^{-2}\,T(S-35) - 7{,}139\cdot10^{-13}\,T z^3
$$

Sensibilités : environ $+3$ à $+4$ m/s par °C, $+1{,}3$ m/s par psu, $+1{,}6$ m/s par 100 m.
**La température domine** près de la surface, **la pression** en profondeur.

#### Surface agitée (houle)

Réflexion spéculaire $\theta \to -\theta$, avec une perte d'énergie liée à la rugosité (modèle de
Kirchhoff/Eckart), où $\sigma = H_s/4$ est l'écart-type de l'élévation de la surface :

$$
|R_{coh}|^2 = \exp\!\left(-4k^2\sigma^2\sin^2\theta\right),\qquad k = \frac{2\pi f}{c}
$$

Une fraction $\eta = 0{,}5$ de l'énergie diffusée est supposée rester dans le guide :
$|R|^2 = |R_{coh}|^2 + \eta\,(1 - |R_{coh}|^2)$. Le **paramètre de Rayleigh** $P = 2k\sigma\sin\theta$ dit si
la surface est « lisse » ($P \ll 1$) ou « rugueuse » ($P \gg 1$). Case non cochée : surface plane, $|R|^2 = 1$.

#### Fond (Rayleigh, fluide/fluide)

Réflexion sur le fond incliné : le vecteur directeur $\mathbf t$ du rayon est réfléchi par rapport à la
normale locale $\mathbf n$ :

$$
\mathbf t' = \mathbf t - 2(\mathbf t\cdot\mathbf n)\,\mathbf n
$$

La perte dépend de l'angle rasant $\theta$, du contraste de densité $m = \rho_2/\rho_1$ et d'indice
$n = c_1/c_2$ (complexe pour tenir compte de l'atténuation du sédiment) :

$$
R(\theta) = \frac{m\sin\theta - \sqrt{n^2 - \cos^2\theta}}{m\sin\theta + \sqrt{n^2 - \cos^2\theta}}
$$

Sédiment par défaut : sable ($c_2$ = 1700 m/s, $\rho_2$ = 1,95, 0,8 dB/λ). En dessous de l'**angle
critique** $\theta_c = \arccos(c_1/c_2) \approx 28°$, la réflexion est presque totale.
"""

SIGNAL = r"""
#### Écho du sous-marin

Chaque écho combine une famille de trajets à l'aller ($k$) et une au retour ($l$) :

$$
P_{kl} = SL\cdot I_k\cdot I_l\cdot TS,\qquad t_{kl} = \tau_k + \tau_l
$$

en grandeurs linéaires. En dB, en sommant toutes les familles, on retrouve l'**équation du sonar actif** :

$$
EL = SL - 2\,TL + TS
$$

L'**index de cible** générique du sous-marin dépend de l'aspect $a$ (0° = vu de l'avant) :
$TS(a) = 10 + 15\,|\sin a|$ dB, soit environ +10 dB par l'avant ou l'arrière et +25 dB par le travers
(réflexion spéculaire sur la coque).

#### Signal reçu (bande de base)

On travaille sur l'**enveloppe complexe** autour de $f_0$ : inutile d'échantillonner la porteuse, seule la
bande utile compte ($f_e \ge 4B$). Impulsions :

* **CW** : $s(t) = 1$ sur une durée $T$ (bande $\approx 1/T$) ;
* **LFM** : $s(t) = e^{\,j\pi (B/T)\,t^2}$ (balayage linéaire de la fréquence sur la bande $B$).

$$
x(t) = \sum_{k,l} \sqrt{P_{kl}}\;e^{j\varphi_{kl}}\;s(t - t_{kl}) \;+\; n(t)
$$

avec des phases $\varphi_{kl}$ aléatoires (sommation incohérente) et $n(t)$ un bruit complexe gaussien.

#### Filtre adapté

On corrèle le signal reçu avec la réplique de l'impulsion émise :

$$
y(t) = \frac{1}{E_s}\int x(u)\,s^*(u - t)\,du,\qquad E_s = \int |s|^2
$$

La normalisation fait ressortir un écho d'amplitude $A$ avec l'amplitude $A$ au pic. Le gain en rapport
signal/bruit vaut $10\log_{10}(B\,T)$ (nul en CW, environ 27 dB pour une LFM de 1 kHz et 500 ms). La
**résolution en distance** vaut $cT/2$ en CW et $c/2B$ en LFM.
"""

BRUIT = r"""
#### Bruit ambiant (courbes de Wenz, forme de Coates)

Densités spectrales en dB re 1 µPa²/Hz, $f$ en kHz, $w$ vitesse du vent en m/s, $s$ activité du trafic :

$$
N_{turb} = 17 - 30\log f,\qquad N_{trafic} = 40 + 20(s - 0{,}5) + 26\log f - 60\log(f + 0{,}03)
$$
$$
N_{vent} = 50 + 7{,}5\sqrt{w} + 20\log f - 40\log(f + 0{,}4),\qquad N_{therm} = -15 + 20\log f
$$

Le vent est déduit de la houle locale par la relation de **Pierson-Moskowitz** (mer pleinement développée) :
$H_s \approx 0{,}21\,U^2/g \Rightarrow U = \sqrt{g\,H_s/0{,}21}$.

Bruit dans la bande, après le gain de directivité de l'antenne :

$$
NL_B = NL + 10\log_{10} B - DI,\qquad DI \approx 10\log_{10}\frac{41\,253}{\theta_h\,\theta_v}
$$

#### Détection

* **CA-CFAR** : le seuil s'adapte au bruit local, estimé par la moyenne de $N$ cellules de part et d'autre
  de la cellule testée (en excluant des cellules de garde) :
  $\text{seuil} = \alpha\cdot\overline{P},\; \alpha = N\left(P_{fa}^{-1/N} - 1\right)$, avec $P_{fa} = 10^{-6}$.
* **Excès de signal** : $SE = (EL - NL_B) + 10\log(BT) - DT$. Le seuil de détection $DT$ vient de la
  formule d'**Albersheim** ($P_d$ = 50 %, $P_{fa}$ = $10^{-6}$, cible non fluctuante) :
  $DT \approx 11{,}2$ dB. Détecté si $SE > 0$.

#### Écran PPI : brut et traité

360 faisceaux de 1°. L'écho est vu par chaque faisceau avec le gain aller-retour du diagramme horizontal
(gaussien, $-3$ dB à $\pm\theta_h/2$). Le bruit est indépendant d'un faisceau à l'autre. Distance affichée :
$r = c\,t/2$ avec $c$ = 1500 m/s.

* **Brut** : enveloppe $|x(t)|^2$, bruit dans toute la bande d'échantillonnage $f_e$.
* **Traité** : filtre adapté (gain $10\log_{10}(f_e T)$ sur un bruit blanc), puis **normalisation** par le
  bruit local
$$
\tilde P(r) = \frac{P(r)}{\frac{1}{N}\sum_{\text{entraînement}} P(r_i)}
$$
  et seuil CFAR. L'écran affiche alors le RSB local en dB : fond $\approx 0$ dB, écho au-dessus.
"""

LIMITES = r"""
#### Hypothèses et limites (à connaître pour l'entretien)

* **Milieu stratifié** : $c(z)$ est pris à la frégate ; les variations horizontales (fronts, tourbillons)
  ne sont pas prises en compte le long de la coupe. Extension : profils dépendant de la distance.
* **Rayons + intensités incohérentes** : pas d'interférences ; les rayons sont fiables quand la longueur
  d'onde est petite devant les échelles du milieu (ici $\lambda$ ≈ 20 cm à 7 kHz). En basse fréquence ou par
  petits fonds, on utiliserait plutôt des **modes normaux** (KRAKEN) ou l'**équation parabolique** (RAM).
* **Caustiques et zones d'ombre** : la densité de rayons y est mal estimée (infinie ou nulle) ; le lissage
  et le nombre fini de rayons limitent ces artefacts. BELLHOP utilise des **faisceaux gaussiens** pour cela.
* **Coupe 2D** : pas de propagation hors du plan (réflexion sur un fond incliné latéralement).
* **Cible ponctuelle** à TS constant pour un aspect donné ; pas de Doppler (sous-marin et frégate immobiles).
* **Pas encore de réverbération** (surface, fond, volume) : c'est souvent elle, plutôt que le bruit, qui
  limite un sonar actif.
* **Paramètres génériques** : niveaux, fréquences et dimensions sont des ordres de grandeur publics, pas
  les caractéristiques d'un matériel réel.
"""

SECTIONS = [
    ("grille", "Grille & rayons", GRILLE),
    ("interfaces", "Absorption & interfaces", INTERFACES),
    ("signal", "Écho & signal", SIGNAL),
    ("bruit", "Bruit & détection", BRUIT),
    ("limites", "Hypothèses & limites", LIMITES),
]

# ---------------------------------------------------------------------------
# Infobulles (texte brut, avec retours à la ligne)
# ---------------------------------------------------------------------------
TIPS = {
    "speed": "Vitesse du sous-marin, le long de son cap. Un seul ping ne la voit pas (pas d'effet Doppler ici) ;\n"
             "elle apparaît dans l'onglet Waterfall : plus il va vite, plus sa trace est oblique.\n"
             "Changer la vitesse demande de relancer le ping.",
    "neyman": "Critère de Neyman-Pearson : on choisit d'abord le taux de fausses alarmes toléré (Pfa),\n"
              "puis le seuil η sur P(sous-marin) qui le respecte, ce qui maximise la détection.\n"
              "Pfa 5 % : seuil bas, on rate très peu de sous-marins mais plus de fausses alertes.\n"
              "Pfa 1 % : seuil plus haut, moins de fausses alertes. Seuils lus sur le jeu de test.",
    "mcm_seabed": "Type de fond : sable fin (lisse), rides de sable (stries régulières), fond rocheux\n"
                  "(blocs qui font eux aussi des ombres : le cas difficile), ou relief réel Litto3D\n"
                  "(MNT LIDAR 1 m du SHOM et de l'IGN, à télécharger dans data/litto3d/).",
    "mcm_mines": "Mines posées sur le fond : cylindrique couchée (2 m × 0,53 m) ou tronconique\n"
                 "(base 1 m, 0,6 m de haut). Coque métallique lisse : reflet spéculaire.",
    "mcm_rocks": "Rochers de 0,6 à 2,2 m de large et 0,3 à 1,1 m de haut : leurres naturels,\n"
                 "ils font un reflet et une ombre comme une mine.",
    "mcm_alt": "Hauteur du drone au-dessus du fond. Plus haut : ombres plus courtes\n"
               "(L = h·y/(H − h)). Règle pratique : environ 10 % de la portée.",
    "mcm_freq": "Plus haute : meilleure résolution (λ = c/f plus petit) mais absorption plus forte,\n"
                "donc portée plus courte (≈ 35 dB/km à 100 kHz, ≈ 120 dB/km à 500 kHz).",
    "mcm_looks": "Moyennage incohérent de N pings (multi-look) : le chatoiement (speckle)\n"
                 "est divisé par √N. Le niveau moyen ne change pas.",
    "mcm_views": "Nombre de passes sur la même zone : 1, 2 (deux côtés opposés) ou 4 (quatre caps).\n"
                 "Une ombre cachée sous un angle apparaît sous un autre. Les détections\n"
                 "des passes sont regroupées par position puis classées.",
    "mcm_sas": "SAS = Synthetic Aperture Sonar (sonar à synthèse d'ouverture) : on combine\n"
               "de façon cohérente les pings successifs pour simuler une longue antenne.\n"
               "Résolution D/2 ≈ 25 cm, la même à toutes les distances.",
    "mcm_lat": "Sonar latéral classique (side-scan) : une image ligne par ligne, un ping par ligne.\n"
               "Le faisceau s'élargit avec la distance : résolution r·λ/D (1,5 m à 100 m, 100 kHz).",
    "mcm_rules": "Règles d'expert : hauteur par l'ombre 0,35-0,65 m, étendue ≤ 2,6 m,\n"
                 "ombre régulière, reflet ≥ 6 dB. 4/4 = type mine, 3/4 = à vérifier.",
    "mcm_cnn": "CNN = Convolutional Neural Network (réseau de neurones convolutif).\n"
               "Il regarde la vignette reflet + ombre de chaque détection et donne p(mine).\n"
               "Entraîné sur des levés simulés (ml/mines_generate.py puis ml/mines_cnn.py).",
    "mcm_truth": "Croix = position réelle des objets (cyan : mine cylindrique, rose : tronconique, blanc : rocher),\n"
                 "pour vérifier les détections. Un vrai opérateur ne l'a pas.",
    "mcm_sound": "Les pings de la passe 1, un par mètre. Chaque ping : tic d'émission, silence de l'eau,\n"
                 "puis le fond qui arrive à t = 2r/c. Reflet d'objet = clic ; ombre = trou.\n"
                 "Ultrasons transposés à 1,5 kHz et ralentis ×3 pour être audibles.",
    "ia": "Chaîne à deux étages. ① CFAR : sur l'écran complet, les échos au-dessus d'un seuil\n"
          "réglé pour Pfa = 1e-5 par case deviennent des candidats (6 au plus). ② CNN : une vignette haute\n"
          "résolution (32 faisceaux de 1° × 64 cases de 4 m) de chaque candidat est classée en\n"
          "bruit / sous-marin / épave / banc. Objets aux niveaux physiques du ping (plafond 55 dB).\n"
          "Modèle : ml/train_patches.py (données : ml/generate_patches.py).",
    "shadow": "Zone d'ombre (grisé, contour pointillé) : eau qu'aucun rayon n'atteint\n"
              "sans avoir rebondi sur le fond (trajets directs et réfléchis en surface).\n"
              "Calculée par le tracé de rayons de ce ping : elle dépend du type de sonar,\n"
              "de son immersion, du profil de célérité et de la bathymétrie.\n"
              "Un sous-marin dans l'ombre n'est atteint que par le fond (écho faible, distance faussée).",
    "sound": "Le signal simulé est transposé à sa vraie fréquence (audible) : s(t) = Re{x(t)·e^(j2πf₀t)}.\n"
             "Début : l'impulsion émise. Puis le signal reçu, en temps réel :\n"
             "les échos arrivent après 2R/c (≈ 1,3 s par km).\n"
             "Gain automatique : le bruit est calé à un niveau faible et constant,\n"
             "un écho ressort d'autant plus que son RSB est grand.",
    "sonar": "Sonar de coque : antenne dans un dôme sous l'étrave, ~7 m, moyenne fréquence.\n"
             "Sonar remorqué à immersion variable : corps émetteur tiré derrière la frégate,\n"
             "descendu à la profondeur voulue (sous la thermocline), basse fréquence, LFM longue.\n"
             "Choisir un type charge des réglages génériques (modifiables).",
    "vds_depth": "Immersion du corps remorqué.\nLe placer sous la thermocline supprime la zone d'ombre\n"
                 "qui protège un sous-marin profond du sonar de coque.",
    "tow": "Longueur de remorque : le corps est à cette distance dans le sillage de la frégate.\n"
           "(Simplification : la caténaire du câble n'est pas modélisée.)",
    "f0": "Fréquence centrale f₀.\nAbsorption α(f) croît vite avec f (Francois-Garrison) :\n"
          "~0,4 dB/km à 7 kHz, ~3 dB/km à 30 kHz.\nLongueur d'onde λ = c / f₀.",
    "sl": "Niveau source SL, en dB re 1 µPa à 1 m, dans l'axe du faisceau.\n"
          "SL = 170,8 + 10 log P(W) + DI pour une puissance acoustique P.",
    "pulse": "CW : fréquence pure, bande ≈ 1/T, résolution δr = c·T/2, pas de gain de compression.\n"
             "LFM : balayage de la bande B, résolution δr = c/2B, gain du filtre adapté 10 log(B·T).",
    "tp": "Durée d'impulsion T.\nPlus T est long, plus l'énergie émise est grande (E = P·T).\n"
          "En CW cela dégrade la résolution (c·T/2).\n"
          "Zone aveugle : on n'écoute pas pendant l'émission (c·T/2 devant le sonar) ;\n"
          "l'appli coupe la détection jusqu'à c·(T + 0,2 s) (cercle rouge sur le PPI et la vue zoomée).",
    "bw": "Bande B de la LFM (ignorée en CW).\nRésolution δr = c/2B ; gain 10 log(B·T).",
    "tilt": "Site (inclinaison) du faisceau vertical, positif vers le bas.\n"
            "Diagramme : B(θ) = 10^(−0,3·((θ − site)/(ouverture/2))²), plancher −25 dB.",
    "bwv": "Ouverture verticale à −3 dB.\nIntervient dans les rayons (poids B(θ)) et dans DI ≈ 10 log(41253/(θh·θv)).",
    "houle": "Surface rugueuse : |R|² = exp(−4k²σ²sin²θ) avec σ = Hs/4 (Kirchhoff/Eckart),\n"
             "plus 50 % de l'énergie diffusée conservée.",
    "bruit": "Bruit ambiant de Wenz (vent déduit de Hs, trafic moyen).\n"
             "NL_B = NL + 10 log B − DI ; détection si SE = EL − NL_B + 10 log(BT) − DT > 0.",
    "TL": "Pertes de propagation aller (dB), au sous-marin.\n"
          "TL = −10 log(I/I₀), I estimée par densité d'énergie des rayons.\n"
          "Repère : 20 log R (sphérique) + α·R.",
    "TS": "Index de cible : TS = 10 + 15·|sin(aspect)| dB.\n+10 dB par l'avant ou l'arrière, +25 dB par le travers.",
    "EL": "Niveau d'écho reçu (dB re 1 µPa).\nEL = SL − 2·TL + TS (somme de tous les trajets aller × retour).",
    "SNR": "Rapport signal/bruit après filtre adapté :\nRSB = EL − NL_B + 10 log(B·T).",
    "SE": "Excès de signal : SE = RSB − DT.\nDT ≈ 11,2 dB (Albersheim, Pd 50 %, Pfa 1e-6). Détecté si SE > 0.",
    "gisement": "Angle du sous-marin par rapport à l'avant de la frégate\n(négatif à bâbord, positif à tribord).",
    "aspect": "Angle sous lequel la frégate voit le sous-marin :\n0° = de face, 90° = par le travers, 180° = de l'arrière.\nModifie TS.",
    "situation": "Couche de surface : profondeur du maximum de célérité (couche mélangée).\n"
                 "Thermocline : gradient de célérité le plus négatif.\n"
                 "Sous la couche, le sous-marin est souvent dans la zone d'ombre du sonar de coque.",
    "celerite": "Célérité locale (Mackenzie) à l'immersion du sous-marin.",
    "section": "Coupe verticale le long du relèvement frégate → sous-marin.\n"
               "TL : grille régulière Nr × Nz, densité d'énergie des rayons, lissée.\n"
               "Voir le panneau « Comment c'est calculé ».",
}
