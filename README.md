# [AMIS] Projet Réseaux de Neurones

## Classification de Chiffres Manuscrits avec CNN

---

### Informations du Projet

| Élément        | Description                                               |
| -------------- | --------------------------------------------------------- |
| **Module**     | Réseaux de Neurones Artificiels                           |
| **Formation**  | Master 2 AMIS                                             |
| **Université** | UVSQ - Université de Versailles Saint-Quentin-en-Yvelines |
| **Année**      | 2025-2026                                                 |

---

## Table des Matières

1. [Introduction](#1-introduction)
2. [Présentation du Dataset MNIST](#2-présentation-du-dataset-mnist)
3. [Architecture du Projet](#3-architecture-du-projet)
4. [Architecture du Modèle CNN](#4-architecture-du-modèle-cnn)
5. [Installation et Utilisation](#5-installation-et-utilisation)
6. [Résultats Obtenus](#6-résultats-obtenus)
7. [Conclusion](#7-conclusion)
8. [Références](#8-références)

---

## 1. Introduction

### 1.1 Contexte

Ce projet implémente un système de reconnaissance de chiffres manuscrits utilisant un **Réseau de Neurones Convolutif (CNN)** sur le célèbre dataset **MNIST**. Les CNN sont particulièrement adaptés au traitement d'images grâce à leur capacité à apprendre automatiquement des caractéristiques hiérarchiques spatiales.

### 1.2 Objectifs

- Comprendre le fonctionnement des réseaux de neurones convolutifs
- Implémenter un pipeline complet de machine learning
- Atteindre une haute précision sur le dataset MNIST
- Analyser les performances et identifier les sources d'erreurs

### 1.3 Pourquoi les CNN ?

| Caractéristique       | Avantage                                      |
| --------------------- | --------------------------------------------- |
| **Convolution**       | Extraction automatique de features spatiales  |
| **Partage de poids**  | Réduction du nombre de paramètres             |
| **Invariance locale** | Robustesse aux petites translations           |
| **Hiérarchie**        | Apprentissage de features simples → complexes |

### 1.4 Technologies Utilisées

| Technologie        | Rôle                       |
| ------------------ | -------------------------- |
| Python 3.8+        | Langage de programmation   |
| TensorFlow/Keras   | Framework de Deep Learning |
| NumPy              | Calcul numérique           |
| Matplotlib/Seaborn | Visualisation              |
| Scikit-learn       | Métriques d'évaluation     |

---

## 2. Présentation du Dataset MNIST

### 2.1 Description

Le dataset **MNIST** (Modified National Institute of Standards and Technology) est un standard dans le domaine de l'apprentissage automatique.

```
┌─────────────────────────────────────────────────────────────┐
│                    DATASET MNIST                            │
├─────────────────────────────────────────────────────────────┤
│  Images d'entraînement    : 60,000                          │
│  Images de test           : 10,000                          │
│  Dimensions               : 28 × 28 pixels                  │
│  Canaux                   : 1 (niveaux de gris)             │
│  Classes                  : 10 (chiffres 0-9)               │
│  Valeurs des pixels       : 0-255 → normalisé 0-1           │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Distribution des Classes

Le dataset est relativement équilibré avec une répartition uniforme des classes.

![Distribution des Classes](results/figures/distribution_classes.png)

### 2.3 Échantillons du Dataset

![Échantillons MNIST](results/figures/echantillons_mnist.png)

### 2.4 Exemples par Classe (0-9)

![Exemples par Classe](results/figures/exemples_par_classe.png)

### 2.5 Prétraitement des Données

1. **Normalisation** : Division par 255 pour obtenir des valeurs entre 0 et 1
2. **Reshaping** : Ajout d'une dimension pour le canal `(28, 28)` → `(28, 28, 1)`

---

## 3. Architecture du Projet

### 3.1 Structure des Fichiers

```
simple-reconnaissance-de-chiffres/
│
├── main.ipynb      # Notebook principal
├── README.md                  # Documentation (ce fichier)
├── requirements.txt           # Dépendances Python
│
├── models/                    # Modèles sauvegardés
│   ├── best_model.keras       # Meilleur modèle (checkpoint)
│   └── mnist_cnn_final.keras  # Modèle final
│
└── results/                   # Résultats d'exécution
    ├── training_history.csv   # Historique d'entraînement
    ├── evaluation_results.json # Métriques d'évaluation
    └── figures/               # Visualisations générées
        ├── distribution_classes.png
        ├── echantillons_mnist.png
        ├── exemples_par_classe.png
        ├── courbes_apprentissage.png
        ├── matrice_confusion.png
        ├── metriques_par_classe.png
        ├── erreurs_classification.png
        └── predictions_correctes.png
```

### 3.2 Contenu du Notebook

| Section                   | Description                               |
| ------------------------- | ----------------------------------------- |
| 1. Introduction           | Présentation du projet et objectifs       |
| 2. Importation            | Chargement des bibliothèques              |
| 3. Chargement des données | Récupération et exploration du dataset    |
| 4. Prétraitement          | Normalisation, reshaping et visualisation |
| 5. Construction du modèle | Définition de l'architecture CNN          |
| 6. Entraînement           | Configuration et exécution                |
| 7. Évaluation             | Métriques et analyse des erreurs          |
| 8. Sauvegarde             | Export du modèle et des résultats         |
| 9. Conclusion             | Résumé et perspectives                    |

---

## 4. Architecture du Modèle CNN

### 4.1 Structure du Réseau

```
┌─────────────────────────────────────────────────────────────┐
│                    ARCHITECTURE CNN                         │
├─────────────────────────────────────────────────────────────┤
│  Input Layer     : (28, 28, 1)                              │
│       ↓                                                     │
│  Conv2D          : 32 filtres, 3×3, ReLU                    │
│       ↓                                                     │
│  Conv2D          : 64 filtres, 3×3, ReLU                    │
│       ↓                                                     │
│  MaxPooling2D    : 2×2                                      │
│       ↓                                                     │
│  Dropout         : 25%                                      │
│       ↓                                                     │
│  Flatten                                                    │
│       ↓                                                     │
│  Dense           : 128 neurones, ReLU                       │
│       ↓                                                     │
│  Dropout         : 50%                                      │
│       ↓                                                     │
│  Dense           : 10 neurones, Softmax                     │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Hyperparamètres

| Paramètre        | Valeur | Description              |
| ---------------- | ------ | ------------------------ |
| `CONV_FILTERS_1` | 32     | Filtres 1ère couche conv |
| `CONV_FILTERS_2` | 64     | Filtres 2ème couche conv |
| `KERNEL_SIZE`    | (3, 3) | Taille du noyau          |
| `POOL_SIZE`      | (2, 2) | Taille du pooling        |
| `DENSE_UNITS`    | 128    | Neurones couche dense    |
| `DROPOUT_CONV`   | 0.25   | Dropout après conv       |
| `DROPOUT_DENSE`  | 0.5    | Dropout après dense      |
| `BATCH_SIZE`     | 128    | Taille des mini-batches  |
| `EPOCHS`         | 20     | Nombre max d'epochs      |
| `LEARNING_RATE`  | 0.001  | Taux d'apprentissage     |

### 4.3 Composants Techniques

#### Couches Convolutives (Conv2D)

- Appliquent des filtres pour détecter des motifs (bords, textures, formes)
- Filtres 3×3 : bon équilibre entre champ récepteur et paramètres
- Progression 32 → 64 : features de plus en plus abstraites

#### MaxPooling2D

- Réduit la dimensionnalité spatiale de moitié
- Apporte une invariance aux petites translations
- Réduit le surapprentissage

#### Dropout

- **25% après convolutions** : Régularisation légère
- **50% après couche dense** : Régularisation plus forte
- Force le réseau à apprendre des représentations robustes

### 4.4 Callbacks

| Callback              | Rôle                                                |
| --------------------- | --------------------------------------------------- |
| **EarlyStopping**     | Arrête si `val_loss` ne s'améliore pas (patience=5) |
| **ModelCheckpoint**   | Sauvegarde le meilleur modèle                       |
| **ReduceLROnPlateau** | Réduit le LR si stagnation (factor=0.5)             |

---

## 5. Installation et Utilisation

### 5.1 Prérequis

- Python 3.8 ou supérieur
- pip (gestionnaire de packages Python)

### 5.2 Installation des Dépendances

```bash
# Cloner ou télécharger le projet
cd projet-amis-cnn

# Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### 5.3 Exécution

```bash
# Lancer Jupyter Notebook
jupyter notebook main.ipynb
```

Puis exécuter toutes les cellules séquentiellement (Kernel → Restart & Run All).

---

## 6. Résultats Obtenus

### 6.1 Performance du Modèle

```
┌─────────────────────────────────────────────────────────────┐
│                   RÉSULTATS FINAUX                          │
├─────────────────────────────────────────────────────────────┤
│  Test Accuracy      : 98.07%                                │
│  Test Loss          : 0.0649                                │
│  Epochs effectuées  : 12 (arrêt anticipé)                   │
│  Erreurs sur test   : 98 / 10,000 images                    │
│  Temps total        : ~3.2 minutes                          │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 Courbes d'Apprentissage

Les courbes montrent une bonne convergence avec un faible écart entre entraînement et validation, indiquant une bonne généralisation.

![Courbes d'Apprentissage](results/figures/courbes_apprentissage.png)

### 6.3 Matrice de Confusion

La matrice de confusion permet d'identifier les classes les plus souvent confondues.

![Matrice de Confusion](results/figures/matrice_confusion.png)

### 6.4 Métriques par Classe

![Métriques par Classe](results/figures/metriques_par_classe.png)

### 6.5 Exemples de Prédictions Correctes

![Prédictions Correctes](results/figures/predictions_correctes.png)

### 6.6 Analyse des Erreurs

Les erreurs se concentrent principalement sur des chiffres ambigus ou mal formés.

![Erreurs de Classification](results/figures/erreurs_classification.png)

### 6.7 Sources d'Erreurs Typiques

1. **Confusion 4 ↔ 9** : Formes similaires
2. **Confusion 3 ↔ 8** : Boucles similaires
3. **Confusion 7 ↔ 1** : Style d'écriture variable
4. **Écritures atypiques** : Chiffres mal formés

---

## 7. Conclusion

### 7.1 Résumé

Ce projet a permis de développer un **Réseau de Neurones Convolutif (CNN)** capable de reconnaître des chiffres manuscrits avec une précision de **98.07%**.

**Points clés :**

- Architecture CNN efficace avec couches convolutives et pooling
- Extraction automatique de caractéristiques spatiales
- Utilisation de techniques de régularisation (Dropout)
- Entraînement optimisé avec callbacks (EarlyStopping, ReduceLROnPlateau)

### 7.2 Pistes d'Amélioration

Pour améliorer encore les performances :

1. **Data Augmentation** : Rotation, translation, zoom des images
2. **Architectures plus profondes** : Ajouter des blocs convolutifs
3. **Batch Normalization** : Meilleure convergence
4. **Optimisation des hyperparamètres** : Grid Search ou Random Search

---

## 8. Références

### Articles Scientifiques

1. LeCun, Y., et al. (1998). **"Gradient-based learning applied to document recognition."** Proceedings of the IEEE.

2. Krizhevsky, A., et al. (2012). **"ImageNet classification with deep convolutional neural networks."** NeurIPS.

### Ressources en Ligne

- **Dataset MNIST** : http://yann.lecun.com/exdb/mnist/
- **Documentation TensorFlow** : https://www.tensorflow.org/
- **Documentation Keras** : https://keras.io/

---

## Licence

Ce projet est réalisé dans le cadre du module "Réseaux de Neurones Artificiels" du Master 2 AMIS à l'UVSQ.
