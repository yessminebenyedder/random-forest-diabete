# Guide de présentation orale

## Introduction

« Notre projet est une implémentation pédagogique d'une forêt aléatoire en Python. Elle apprend à partir de mesures ou de catégories et prédit une classe : non diabétique ou diabétique. Nous avons écrit nous-mêmes le calcul des séparations et l'agrégation des arbres, ainsi que le package de structures utilisé pour stocker et parcourir les arbres. »

## Objectif et données

Présenter les deux jeux fournis : le jeu Pima numérique (614 entraînements, 154 tests) et le petit jeu catégoriel (18 et 6). Préciser que la prédiction est une démonstration informatique et n'est pas un diagnostic médical. Mentionner le traitement des zéros sentinelles médicaux et des cellules manquantes.

## Architecture et démonstration

1. Montrer `data/` et expliquer que `donnees.py` sépare les colonnes label, identifiant et variables.
2. Lancer `python evaluation.py --arbres 5 --seed 42` pour observer entraînement, matrice de confusion et métriques.
3. Montrer `structures_avancees/` : un `Noeud` conserve son parent, ses références gauche/droite et ses enfants nommés. Expliquer que le DFS utilise `Pile` et que le BFS utilise `File`.
4. Montrer `random_forest_treelib.py` : Gini, meilleur split, arbre récursif, bootstrap et vote. Les références gauche/droite gèrent les splits binaires ; `enfants` gère les branches catégorielles multiway.
5. Lancer `python foret_interactive.py`, choisir le jeu/stratégie, saisir le nombre d'arbres et une observation. Lire les votes et les chemins, puis ouvrir le HTML généré.
6. Dans l'HTML, essayer de développer/réduire un arbre et de montrer le chemin de prédiction. Ces clics sont la démonstration prévue par le code ; l'audit a généré le fichier mais n'a pas validé les clics dans un navigateur réel.

## Structures et algorithmes à expliquer

- **Tableau de données** : liste de listes, une sous-liste par patiente ; simple mais occupe O(np) mémoire.
- **Dictionnaires et Counter** : métadonnées d'un nœud, comptage des classes et votes ; accès moyen rapide.
- **Arbre** : chaque nœud pose une question ou donne une classe feuille. La récursion divise les exemples en sous-groupes.
- **Bibliothèque personnelle** : `Noeud`, `ArbreBinaire`, `Pile` et `File` sont des classes du projet, indépendantes de toute bibliothèque d'arbres externe. Le dictionnaire d'enfants nommés permet le multiway tout en gardant les liens gauche/droite binaires.
- **Parcours** : DFS visite en profondeur à l'aide de notre pile LIFO ; BFS visite par niveaux à l'aide de notre file FIFO.
- **Gini** : impurité `1 − Σ p²`. Un nœud pur a Gini 0. Le modèle choisit le split qui minimise le Gini moyen pondéré des enfants.
- **Forêt** : chaque arbre voit un bootstrap avec remise et un sous-ensemble aléatoire de variables à chaque nœud. Les arbres votent pour la prédiction finale.
- **Vote majoritaire** : la classe avec le plus de votes gagne ; avec un nombre pair d'arbres, une égalité est départagée par l'ordre du Counter.

## Choix techniques et résultats

Le code « from scratch » rend les étapes inspectables. NumPy sert aux tirages aléatoires ; la structure de nœuds, les parcours et l'affichage ASCII sont codés dans le package personnel. Les catégories peuvent être réparties en deux groupes ou en une branche par modalité. Avec cinq arbres et seed 42, l'exécution auditée donne 0,967 train mais 0,714 test : cela illustre le surapprentissage possible. Éviter de présenter le meilleur résultat catégoriel comme une preuve : le test n'a que six lignes.

## Conclusion

« Nous avons relié les structures de données à un algorithme complet : compter les classes, choisir une séparation, construire des arbres, puis agréger leurs décisions. Les tests confirment les principaux comportements codés. Les limites importantes sont le surapprentissage, les petits jeux de démonstration, le coût de recherche exhaustive de catégories et l'absence de test navigateur de bout en bout. »

## Questions de méthode à prévoir

Savoir montrer un exemple de Gini à la main, suivre une observation dans un arbre, distinguer bootstrap et tirage de variables, expliquer les résultats sur test et justifier pourquoi la précision clinique n'est pas revendiquée.
