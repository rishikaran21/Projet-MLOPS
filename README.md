# 💳 Projet MLOps — Prédiction de Défaut de Crédit

> **DU Sorbonne Data Analytics**
> Date : Avril 2026

---

## 📋 Table des matières

- [Présentation](#présentation)
- [Technologies utilisées](#technologies-utilisées)
- [Dataset](#dataset)
- [Structure du projet](#structure-du-projet)
- [Pipeline MLOps](#pipeline-mlops)
- [Résultats](#résultats)
- [Lancer le projet](#lancer-le-projet)

---

## Présentation

Ce projet implémente un pipeline **MLOps complet** pour prédire le risque de **défaut de crédit** d'un client bancaire à partir de ses informations financières.

L'objectif est de comparer plusieurs modèles de classification, de tracer et comparer leurs performances via **MLflow**, puis de déployer le meilleur modèle dans une application **Streamlit** conteneurisée avec **Docker**.

**Pipeline complet :**
- Exploration & nettoyage des données
- Entraînement de 3 modèles avec tracking MLflow (Régression Logistique, Random Forest, XGBoost)
- Sélection automatique du meilleur modèle via F1-Score
- Déploiement dans une application Streamlit
- Conteneurisation avec Docker

---

## Technologies utilisées

| Outil | Rôle |
|---|---|
| [Python 3](https://www.python.org/) | Langage principal |
| [MLflow](https://mlflow.org/) | Tracking des expériences et gestion des modèles |
| [Scikit-learn](https://scikit-learn.org/) | Régression Logistique, Random Forest |
| [XGBoost](https://xgboost.readthedocs.io/) | Meilleur modèle de classification |
| [Streamlit](https://streamlit.io/) | Application web de prédiction |
| [Docker](https://www.docker.com/) | Conteneurisation de l'application |
| [Pandas](https://pandas.pydata.org/) | Manipulation des données |
| [Joblib](https://joblib.readthedocs.io/) | Sauvegarde des modèles |

---

## Dataset

Le dataset `Loan_Data.csv` contient des informations financières sur des clients bancaires.

**Variable cible :** `default` (1 = défaut de paiement, 0 = pas de défaut)

**Features utilisées après nettoyage :**

| Feature | Description |
|---|---|
| `loan_amt_outstanding` | Montant du prêt restant dû |
| `income` | Revenu annuel du client |
| `years_employed` | Nombre d'années d'emploi |
| `fico_score` | Score de crédit FICO |

> ⚠️ La colonne `credit_lines_outstanding` a été retirée car elle causait du **data leakage** (corrélation quasi-parfaite avec la cible, scores entre 0.98 et 1.0 impossibles en conditions réelles).

> ⚠️ Le fichier `Loan_Data.csv` n'est **pas inclus** dans ce dépôt. Placez-le dans le dossier `Data/`.

---

## Structure du projet

```
📁 MLOps_Loan_Default/
│
├── Notebook/
│   └── exploration.ipynb         # Exploration, nettoyage, détection du data leakage
│
├── Src/
│   ├── preprocessing.py          # Préparation des données (split, scaling)
│   ├── train.py                  # Entraînement Régression Logistique + MLflow
│   ├── train_rf.py               # Entraînement Random Forest + MLflow
│   ├── train_xgboost.py          # Entraînement XGBoost + MLflow + sauvegarde
│   └── select_best.py            # Sélection automatique du meilleur modèle
│
├── models/
│   ├── xgb_model.pkl             # Meilleur modèle sauvegardé (XGBoost)
│   └── scaler.pkl                # StandardScaler sauvegardé
│
├── Data/
│   └── Loan_Data.csv             # ⚠️ Non inclus dans le repo
│
├── app.py                        # Application Streamlit
├── Dockerfile                    # Conteneurisation Docker
├── requirements.txt              # Dépendances Python
└── .gitignore
```

---

## Pipeline MLOps

### Étape 1 — Exploration & Nettoyage (`exploration.ipynb`)
- Analyse de la distribution des classes
- Détection du **data leakage** : la colonne `credit_lines_outstanding` corrélée quasi-parfaitement avec la cible → retirée
- Visualisation de la matrice de corrélation

---

### Étape 2 — Preprocessing (`Src/preprocessing.py`)
- Sélection des 4 features finales
- Split train/test (80/20)
- Normalisation avec `StandardScaler`

---

### Étape 3 — Entraînement & Tracking MLflow

**3 modèles entraînés et trackés automatiquement :**

**Régression Logistique** (`train.py`) — 3 variantes testées :
- Sans pénalité
- Avec pénalité L1 (Lasso)
- Avec pénalité L2 (Ridge)

**Random Forest** (`train_rf.py`) — hyperparamètres variés

**XGBoost** (`train_xgboost.py`) — 2 variantes testées :
- `max_depth=3`
- `max_depth=6`

Chaque run MLflow logue automatiquement : `accuracy`, `recall`, `precision`, `f1_score`

---

### Étape 4 — Sélection du meilleur modèle (`Src/select_best.py`)

Le script compare automatiquement tous les runs MLflow et sélectionne le modèle avec le **meilleur F1-Score** :

```
CLASSEMENT GÉNÉRAL DES MODÈLES :
-------------------------------------------
Nom du Modèle     Accuracy  Recall  Precision  F1-Score
XGB_depth_6       ...       ...     ...        ← GAGNANT
```

---

### Étape 5 — Application Streamlit (`app.py`)

L'application propose 2 pages :

**Page Accueil :**
- Présentation du projet
- Tableau comparatif de tous les modèles MLflow en temps réel

**Page Prédiction :**
- Saisie des informations client (montant prêt, revenu, années d'emploi, FICO score)
- Prédiction instantanée avec probabilité de défaut
- Résultat visuel : ✅ Faible risque ou ⚠️ Risque élevé

---

## Résultats

**Meilleur modèle : XGBoost (max_depth=6)**

Sélectionné automatiquement via MLflow sur la base du **F1-Score** — la métrique la plus pertinente pour un problème de détection de défaut de crédit (équilibre entre précision et rappel).

---

## Lancer le projet

### 1. Cloner le dépôt

```bash
git clone https://github.com/rishikaran21/Projet-MLOps-LoanDefault.git
cd Projet-MLOps-LoanDefault
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Placer le dataset

Mettre `Loan_Data.csv` dans le dossier `Data/`.

### 4. Lancer le serveur MLflow

```bash
mlflow server --host 127.0.0.1 --port 8080
```

### 5. Entraîner les modèles

```bash
cd Src
python train.py          # Régression Logistique
python train_rf.py       # Random Forest
python train_xgboost.py  # XGBoost
python select_best.py    # Voir le classement
```

### 6. Lancer l'application Streamlit

```bash
streamlit run app.py
```

### 7. Ou lancer via Docker

```bash
docker build -t loan-default-app .
docker run -p 8501:8501 loan-default-app
```

L'application est accessible sur `http://localhost:8501`

---

*Projet réalisé dans le cadre du DU Sorbonne Data Analytics — Avril 2026*
