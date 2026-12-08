# 🌿 PlantCare AI — Mini-projet Data Mining

**Diagnostic des maladies des plantes à partir d'images de feuilles, par des algorithmes de Data Mining**

| | |
|---|---|
| **Étudiante** | Boudour Bouzayani |
| **Classe** | 3DNI2 |
| **Module** | Data Mining — 2026 |
| **Algorithmes** | Régression logistique (classification supervisée), K-Means (clustering non supervisé), ACP |

---

## 1. Description du projet

PlantCare AI est une application web (Spring Boot + Angular) qui aide un jardinier ou un agriculteur à identifier la maladie d'une plante : l'utilisateur envoie une photo de feuille et reçoit le diagnostic, son niveau de confiance et une fiche de conseils.

Ce mini-projet ajoute à l'application un **moteur de diagnostic basé sur des algorithmes de Data Mining vus en cours** :

1. chaque image est transformée en un **vecteur de caractéristiques** (couleur et texture de la feuille) ;
2. les données sont nettoyées et réduites (**imputation, standardisation, ACP**) ;
3. une **régression logistique** prédit la maladie (classification supervisée) ;
4. un **K-Means** regroupe les images sans connaître leurs classes, pour étudier la structure naturelle des données (clustering non supervisé) ;
5. le modèle est servi par une **API FastAPI** appelée par l'application.

## 2. Jeu de données

- **PlantVillage** (dossier `raw/color`) : **51 540 images**, **36 classes** (maladies et feuilles saines), **14 espèces**.
- Nettoyage : vérification des images corrompues, suppression de 15 doublons (empreinte MD5).
- Découpage stratifié : 70 % entraînement, 15 % validation, 15 % test.

> Le jeu de données n'est pas inclus dans ce dépôt (trop volumineux). Il est disponible publiquement : https://github.com/spMohanty/PlantVillage-Dataset

## 3. Démarche Data Mining

```
Image → caractéristiques (couleur, texture) → Imputer → StandardScaler → ACP (95 %)
                                                                     ├─► Régression logistique → maladie
                                                                     └─► K-Means → groupes (pureté, ARI)
```

### 3.1 Extraction des caractéristiques
Chaque image est résumée par un vecteur numérique décrivant sa couleur et sa texture. On obtient un tableau *individus × variables* (une ligne par image), enregistré dans `caracteristiques.npz`.

### 3.2 Prétraitement
| Étape | Rôle |
|---|---|
| `SimpleImputer` | remplace les valeurs manquantes par la moyenne |
| `StandardScaler` | ramène chaque variable à une moyenne de 0 et un écart-type de 1 |
| `PCA(0.95)` | résume les variables corrélées en composantes qui conservent 95 % de la variance |

### 3.3 Classification supervisée — Régression logistique
Le modèle apprend un poids par caractéristique et par classe, calcule un score par classe puis le transforme en probabilité. L'option `class_weight="balanced"` compense le déséquilibre entre les classes.

### 3.4 Clustering non supervisé — K-Means
Le K-Means place K centroïdes, affecte chaque image au centroïde le plus proche, recalcule chaque centroïde comme la moyenne de son groupe et répète jusqu'à convergence. La **méthode du coude** est tracée pour K = 2 à 40. Le modèle final utilise **K = 36**, le nombre de classes réelles, afin de comparer directement les groupes aux maladies avec la **pureté** et l'**ARI** (Adjusted Rand Index). Le clustering est appliqué aux composantes de l'ACP de l'ensemble d'entraînement.

## 4. Résultats

| Algorithme | Mesure | Résultat |
|---|---|---|
| Régression logistique | Exactitude (test) | **74,65 %** |
| K-Means | K retenu | **36** (nombre de classes réelles) |
| K-Means | Pureté des clusters | **35,5 %** |
| K-Means | ARI (accord avec les vraies classes) | **0,185** |

![Méthode du coude](captures/methode_coude.png)

**Analyse.** La courbe d'inertie diminue régulièrement, sans coude net (ralentissement vers K ≈ 10 à 16) : avec des caractéristiques de couleur et de texture, les images ne forment pas de groupes bien séparés, car plusieurs maladies présentent des symptômes visuels proches. Les indicateurs du K-Means le confirment : une pureté de 35,5 % et un ARI de 0,185 montrent que les groupes trouvés sans étiquettes ne correspondent que partiellement aux maladies.

La classification supervisée est donc plus adaptée au diagnostic : en apprenant à partir des vraies classes, la régression logistique atteint 74,65 %. Ce score reste inférieur à celui d'un CNN, qui apprend lui-même ses caractéristiques à partir des pixels. Le K-Means sert ici à analyser la structure des données.

## 5. Structure du dépôt

```
PlantCare_DataMining/
├── notebooks/
│   └── data_mining.ipynb      # extraction, prétraitement, régression logistique, K-Means
├── models/
│   └── modele_dm.joblib       # pipeline entraîné (imputer + scaler + ACP + régression)
├── service/
│   ├── main.py                # serveur FastAPI (routes /health et /predict)
│   └── ia.py                  # extraction des caractéristiques et prédiction
├── captures/                  # captures d'écran pour ce README
├── lancer_service_dm.bat      # lancement du service sous Windows
├── requirements.txt
└── README.md
```

## 6. Installation

**Prérequis :** Python 3.13, Git.

```bash
git clone https://github.com/boudourbouzayani/plantcare-datamining.git
cd PlantCare_DataMining
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## 7. Utilisation

### 7.1 Reproduire l'étude
1. Télécharger PlantVillage et indiquer son chemin dans la première cellule du notebook.
2. Ouvrir `notebooks/data_mining.ipynb` et exécuter toutes les cellules (**Run All**).

### 7.2 Lancer le service de diagnostic
Double-cliquer sur `lancer_service_dm.bat`, ou :

```bash
cd service
..\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

- Vérifier le service : http://localhost:8000/health
- Documentation interactive : http://localhost:8000/docs

### 7.3 Exemple d'appel

```bash
curl -X POST http://localhost:8000/predict -F "file=@feuille.jpg"
```

Réponse (extrait) :

```json
{
  "classe": "Tomato___Late_blight",
  "plante": "Tomato",
  "maladie": "Late blight",
  "sain": false,
  "confiance": 0.81,
  "fiable": true,
  "top3": [ { "classe": "Tomato___Late_blight", "confiance": 0.81 } ]
}
```

## 8. Intégration dans l'application

Le service respecte le même contrat d'API que le moteur CNN de PlantCare AI (port 8000, `POST /predict`). Le backend Spring Boot l'appelle donc **sans aucune modification**, et l'interface Angular affiche le diagnostic, le top 3 et une carte des symptômes.

```
Angular (4200) → Spring Boot (8080) → Service Data Mining FastAPI (8000)
```

![Résultat dans l'application](captures/app_resultat.png)

## 9. Technologies

Python · NumPy · pandas · scikit-learn · OpenCV / Pillow · Matplotlib · FastAPI · Uvicorn · Spring Boot · Angular · PostgreSQL

## 10. Limites et perspectives

- Les caractéristiques sont choisies à la main : elles ne capturent pas toute l'information (forme fine des lésions).
- Les images de PlantVillage sont prises en laboratoire ; les photos réelles (fond naturel) sont plus difficiles.
- Pistes : enrichir les caractéristiques (texture GLCM, forme des taches), comparer d'autres classifieurs vus en cours.
