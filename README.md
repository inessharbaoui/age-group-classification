# Classification d'images : enfant, adulte ou personne âgée

Projet de Machine Learning 2, Master 2 Data Science et Développement logiciel, ESEN.
Auteure : Ines Harbaoui. Encadrant : Dr Riadh Bouslimi. Décembre 2026.

## Objectif

À partir du recadrage d'une personne, prédire son groupe d'âge (enfant, adulte ou personne âgée)
avec trois modèles classiques (KNN, arbre de décision, Naive Bayes gaussien) et deux types de
caractéristiques (HOG et histogramme de couleurs HSV).

Rapport complet : [report/Rapport_Classification_Age_Ines_Harbaoui.pdf](report/Rapport_Classification_Age_Ines_Harbaoui.pdf)

## Démarche

Le projet a été réalisé en deux temps.

1. **Développement local.** Le pipeline a été écrit et exécuté étape par étape sous forme de
   scripts Python (dossier `src/`). Chaque étape enregistre ses sorties dans `results/`. Cette
   version a servi à mettre au point le recadrage des personnes, la séparation des données,
   l'extraction des caractéristiques et le réglage des modèles.
2. **Version finale sous Google Colab.** Le pipeline a ensuite été repris dans un notebook unique,
   exécuté sur Colab, auquel ont été ajoutées des analyses complémentaires : modèles de référence,
   intervalles de confiance par bootstrap, test de McNemar, validation croisée groupée, contrôle
   du raccourci par la taille, analyse des erreurs. Tous les chiffres et figures du rapport
   proviennent de ce notebook.

## Résultats sur le jeu de test

| Modèle | Rapport et notebook (Colab) | Scripts locaux (`src/`) |
|---|---|---|
| KNN (couleur) | exactitude 0,783 ; F1 macro 0,738 | exactitude 0,795 ; F1 macro 0,749 |
| Arbre de décision (couleur) | exactitude 0,679 ; F1 macro 0,622 | exactitude 0,722 ; F1 macro 0,658 |
| GaussianNB (HOG + couleur) | exactitude 0,709 ; F1 macro 0,654 | exactitude 0,702 ; F1 macro 0,667 |

Les deux versions suivent la même méthode : séparation 70/15/15 groupée par photo source,
graine 42, hyperparamètres choisis sur la validation, test utilisé une seule fois. La principale
différence est l'algorithme de séparation : `StratifiedGroupKFold` à 20 blocs en local, fonction
dédiée visant exactement 70/15/15 par classe dans le notebook. Les photos du test ne sont donc
pas les mêmes, ce qui explique les écarts de scores et de réglages. Les conclusions sont
identiques : le KNN avec la couleur est le meilleur modèle, le HOG n'améliore pas le KNN et la
classe « personne âgée » est la plus difficile. Le rapport et le notebook font référence.

## Structure du dépôt

    report/      Rapport final (PDF)
    notebooks/   Notebook Colab exécuté, avec ses sorties
    src/         Scripts du pipeline local, numérotés dans l'ordre d'exécution
    results/     Sorties des scripts : tableaux, métriques, figures
    requirements.txt

Scripts de `src/` :

| Script | Rôle |
|---|---|
| `01_inspect_raw.py` | Inspection du jeu brut (images, étiquettes, photos sources) |
| `02_crop_persons.py` | Découpe des personnes à partir des annotations (minimum 32 x 32 pixels) |
| `03_explore_crops.py` | Répartition des classes, exemples, tailles |
| `04_make_split.py` | Séparation 70/15/15, groupée par photo source et stratifiée |
| `05_extract_features.py` | Redimensionnement 128 x 128, filtre médian, HOG, histogramme HSV |
| `06_tune_models.py` | Réglage des hyperparamètres sur la validation |
| `07_evaluate_test.py` | Évaluation finale sur le test, matrices de confusion |

## Données

Jeu de données Child / Adult / Elderly, version 2 (Roboflow Universe, espace `kpz2`,
licence CC BY 4.0), export au format YOLOv8 :
https://universe.roboflow.com/kpz2/child-adult-elderly

Les données et les modèles entraînés ne sont pas versionnés (voir `.gitignore`).
Décompresser l'export dans `data/raw/` (dossiers `train`, `valid`, `test` et fichier `data.yaml`).

## Reproduction locale

Les scripts se lancent depuis la racine du dépôt.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

    python src\01_inspect_raw.py > results\raw_inspection.txt
    python src\02_crop_persons.py > results\crop_summary.txt
    python src\03_explore_crops.py
    python src\04_make_split.py > results\split_summary.txt
    python src\05_extract_features.py > results\features_summary.txt
    python src\06_tune_models.py > results\tuning_summary.txt
    python src\07_evaluate_test.py > results\test_summary.txt

Pour reproduire les résultats du rapport, ouvrir le notebook dans Google Colab et placer
l'export Roboflow dans `MyDrive/age-group-classification/`.