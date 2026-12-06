# Présentation générale

## Sujet et objectif

Ce projet pédagogique construit une forêt aléatoire de classification pour estimer si une patiente est diabétique (classe `1`) ou non (classe `0`). Il utilise la base Pima fournie dans `data/`, ainsi qu'un petit jeu catégoriel conçu pour démontrer les séparations sur catégories. Il s'agit d'un exercice logiciel et non d'un outil de diagnostic médical.

## Fonctionnalités effectivement présentes

- Lecture des fichiers CSV numériques et catégoriels, avec représentation des valeurs absentes.
- Construction d'arbres à partir du critère de Gini, avec séparations numériques, catégorielles binaires ou multiway.
- Entraînement d'une forêt par échantillonnage bootstrap et tirage aléatoire de variables à chaque nœud.
- Prédiction par vote majoritaire, chemin explicatif dans chaque arbre et résumé de métriques.
- Génération d'une page HTML/SVG autonome pour explorer visuellement les arbres.
- Comparaison facultative avec scikit-learn dans `evaluation.py` ; visualisation de frontière facultative avec matplotlib dans le module principal.

La page HTML inclut des boutons pour développer/réduire les arbres et afficher le chemin d'une prédiction. Les tests vérifient la génération du HTML, mais les clics des boutons n'ont pas été vérifiés dans un vrai navigateur pendant cet audit.

## Architecture

```text
CSV (data/) -> donnees.charger_csv -> evaluation.py ou foret_interactive.py
                                      -> RandomForest.fit/predict
                                      -> ArbreDecision / Gini / meilleur_split
                                      -> visualisation.generer_html -> page HTML/SVG/JavaScript
```

`evaluation.py` entraîne et mesure la performance sur un jeu séparé. `foret_interactive.py` demande des paramètres, entraîne, interroge l'utilisateur et produit une visualisation. `random_forest_treelib.py` contient l'algorithme. `structures_avancees/` est notre package de structures. `test_random_forest.py` et `test_structures_avancees.py` contiennent les tests `unittest`.

## Technologies et dépendances

- Python 3.14 a été utilisé pour les essais de cet audit.
- NumPy fournit le générateur aléatoire et les tirages bootstrap/variables.
- `structures_avancees` fournit nos classes `Noeud`, `ArbreBinaire`, `Pile` et `File`, sans dépendance externe d'arbre.
- Bibliothèques standard : `csv`, `math`, `pathlib`, `collections.Counter`, `itertools.combinations`, `argparse`, `time`, `html`, `json`, `webbrowser`, `unittest`.
- scikit-learn est une comparaison de référence facultative ; matplotlib n'est requis que par la fonction facultative `visualiser_foret`.
- La visualisation interactive est générée sans bibliothèque JavaScript ou web externe.

La seule dépendance obligatoire du cœur listée dans `requirements.txt` est NumPy. L'implémentation de l'arbre, de la pile et de la file appartient au projet.

## Données et limites

Le jeu numérique fourni contient 614 exemples d'entraînement et 154 de test. Le jeu catégoriel de démonstration en contient 18 et 6. Les valeurs nulles et les sentinelles documentées sont imputées par la médiane pour le numérique ou par une catégorie explicite pour le catégoriel. Les résultats dépendent de la graine, du nombre d'arbres et du découpage fourni. Le petit échantillon catégoriel ne permet pas de conclure à une qualité généralisable.
