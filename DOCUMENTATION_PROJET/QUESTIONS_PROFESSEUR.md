# Questions possibles du professeur

## Projet et architecture

1. **Quel est l'objectif ?** — Classer une observation dans une des deux classes fournies en entraînant plusieurs arbres de décision puis en combinant leurs votes. Il s'agit d'un projet pédagogique, pas d'un diagnostic.
2. **Quels sont les modules principaux ?** — `donnees.py` lit les CSV ; `random_forest_treelib.py` implémente les calculs et modèles ; `structures_avancees/` contient nos structures ; `evaluation.py` mesure ; `foret_interactive.py` orchestre la saisie ; `visualisation.py` produit la page HTML.
3. **Pourquoi séparer les modules ?** — Cela isole les responsabilités : accès aux données, algorithme, interface et visualisation peuvent être compris et testés séparément.
4. **Quelles dépendances sont nécessaires ?** — NumPy est requis par le cœur. scikit-learn et matplotlib sont facultatifs pour les comparaisons et le graphique d'exemple. Les arbres, piles et files sont implémentés localement.
5. **Quelle est la forme de X et y ?** — `X` est une liste de lignes, chaque ligne contenant les variables ; `y` est la liste alignée des classes.
6. **À quoi sert l'identifiant Patient ?** — À identifier la ligne dans le CSV ; `charger_csv` l'exclut des variables apprises.
7. **Comment lancer l'évaluation ?** — `python evaluation.py --arbres 25 --seed 42`; `--jeu-categoriel`, `--strategie`, `--profondeur` et `--comparer` modifient l'exécution.

## Structures de données

8. **Pourquoi utiliser une liste de listes pour X ?** — Elle est facile à lire, indexer et parcourir pour un projet d'apprentissage ; son coût mémoire est O(np).
9. **Où utilise-t-on un dictionnaire ?** — Dans les données des nœuds, conditions de coupure, médians, classes et modalités enfant.
10. **À quoi sert Counter ?** — À compter les classes d'un nœud ou les votes finaux en une passe, en temps moyen O(n).
11. **Pourquoi créer notre bibliothèque ?** — Le professeur exige que la représentation des arbres soit implémentée et comprise dans le projet ; les liens, parcours et tests sont donc explicites.
12. **Y a-t-il une pile ?** — Oui, `structures_avancees.Pile` sert au DFS ; la récursion de `_construire` utilise aussi la pile d'appels Python.
13. **Y a-t-il un graphe ?** — Un arbre est un graphe connexe sans cycle, mais il n'y a pas d'algorithme de graphe général comme BFS/DFS distinct.
14. **Pourquoi un set ?** — Pour éliminer les catégories répétées, représenter les variables autorisées et faire des tests d'appartenance moyens O(1).
15. **Pourquoi un générateur NumPy ?** — Il centralise les tirages pseudo-aléatoires ; la seed rend le résultat reproductible.

## Algorithmes et complexités

16. **Comment fonctionne Gini ?** — On calcule la proportion de chaque classe puis `1 − somme des carrés`. Une classe unique donne zéro.
17. **Exemple de Gini ?** — Pour 3 oui et 1 non, `1 − (3/4)² − (1/4)² = 0,375`.
18. **Comment le split est-il choisi ?** — Les candidats sont évalués par moyenne des impuretés enfants pondérée par leur effectif ; le score le plus petit est choisi.
19. **Pourquoi pondérer ?** — Un enfant de 2 exemples et un enfant de 100 ne doivent pas avoir le même poids dans la moyenne.
20. **Comment une coupure numérique fonctionne ?** — Elle compare une variable à un seuil ; `≤ seuil` va à gauche, `> seuil` à droite.
21. **Binary vs multiway ?** — Binary partage les modalités en deux groupes ; multiway crée un enfant par catégorie observée.
22. **Pourquoi limiter les partitions binaires à 12 catégories ?** — Le nombre de partitions non redondantes croît comme `2^(c−1)-1`; au-delà, le code essaie des partitions un-contre-toutes.
23. **Quelle complexité du Gini ?** — O(n) temps et O(c) espace pour n étiquettes et c classes.
24. **Complexité numérique de meilleur_split ?** — Jusqu'à O(n²) temps dans la version actuelle : elle rescane les exemples pour chaque seuil distinct ; le tri coûte O(n log n).
25. **Pire coût d'un arbre ?** — Avec splits numériques rescannés et arbre très déséquilibré, environ O(k n³) ; arbre équilibré environ O(k n²), hors catégories à recherche exponentielle.
26. **Complexité de la forêt ?** — B fois le coût d'un arbre, car les arbres sont entraînés séquentiellement.
27. **Complexité de prédiction ?** — O(B m h) pour m observations et B arbres de profondeur h, plus l'agrégation des votes.
28. **Quelle complexité spatiale ?** — Environ O(BN) pour les nœuds persistants ; prédiction stocke O(Bm) votes intermédiaires. Les groupes temporaires de split peuvent augmenter le pic mémoire.
29. **Pourquoi la graine ne suffit pas à garantir partout le même résultat ?** — Elle fixe les tirages dans le même environnement logique, mais versions de bibliothèques ou changements d'ordre peuvent modifier certains détails.

## Données, performances et cas limites

30. **Comment les valeurs manquantes sont-elles traitées ?** — Numérique : médiane calculée au fit ; catégoriel : modalité `"(manquant)"`. Des zéros dans certaines mesures Pima sont convertis en absents au chargement.
31. **Que se passe-t-il avec une catégorie inconnue ?** — Dans l'arbre multiway, le parcours choisit une branche de repli selon les classes majoritaires des enfants ; la règle est heuristique.
32. **Que se passe-t-il si les dimensions de X sont incorrectes ?** — Les validations ajoutées lèvent maintenant une `ValueError` pour données vides, lignes non rectangulaires ou largeur de prédiction incohérente.
33. **Comment éviter un arbre infini ?** — Chaque split utile produit des sous-groupes plus petits ; `max_depth`, `min_samples_split` et `min_samples_leaf` peuvent aussi arrêter la croissance.
34. **Pourquoi accuracy ne suffit-elle pas ?** — Elle cache l'équilibre entre faux négatifs et faux positifs ; le rapport affiche aussi sensibilité, spécificité, précision et F1.
35. **Que montrent les résultats médicaux audités ?** — Cinq arbres, seed 42 : 0,967 accuracy train, 0,714 test, sensibilité test 0,500. L'écart indique un surapprentissage potentiel.
36. **Peut-on conclure à une performance médicale fiable ?** — Non. Un seul split et une implémentation pédagogique ne suffisent pas ; il faudrait validation croisée, calibration et évaluation clinique externe.
37. **Pourquoi le résultat catégoriel parfait n'est-il pas probant ?** — Le test a seulement six observations ; une seule erreur changerait fortement le score.
38. **Quelles limites d'encodage ont été observées ?** — L'ancien affichage de l'arbre utilisait des traits Unicode qui échouaient en cp1252 ; l'affichage personnel est maintenant en ASCII et le cas cp1252 passe.

## Interface et tests

## Bibliothèque `structures_avancees` — questions spécifiques

46. **Pourquoi `Noeud` est-il une classe séparée ?** — Pour regrouper identifiant, données de décision, parent et liens d'enfants dans un objet réutilisable.
47. **Quelles informations stocke un `Noeud` ?** — Identifiant, valeur de feuille, condition, données du modèle, libellé, parent, liens gauche/droite et enfants nommés.
48. **Comment reconnaître une feuille ?** — `est_feuille` est vrai si le dictionnaire des enfants est vide ; sa classe prédite est dans `data["valeur"]`.
49. **Comment reconnaître une décision ?** — Après construction, un nœud ayant des enfants est une décision (`est_decision`) ; ses données identifient le split.
50. **Pourquoi gauche/droite et un dictionnaire ?** — Les splits numériques et binaires utilisent les deux références ; les splits multiway ont une branche par catégorie et en nécessitent davantage.
51. **`ArbreBinaire` peut-il avoir trois enfants ?** — Oui, `Noeud.enfants` permet les catégories multiway. Les liens gauche/droite restent réservés aux splits binaires.
52. **Comment l'arbre trouve-t-il un identifiant ?** — Un dictionnaire `_noeuds` associe identifiant et objet ; `rechercher` est O(1) en moyenne.
53. **Comment définit-on la racine ?** — Par `definir_racine` ou `ajouter_noeud` sans parent ; elle n'a pas de parent et son identifiant doit être unique.
54. **Comment ajouter un enfant ?** — `ajouter_noeud` vérifie parent, identifiant et étiquette, lie les références parent/enfant et peut renseigner le côté gauche ou droit.
55. **Pourquoi conserver une référence au parent ?** — Pour exprimer les liens dans les deux sens et faciliter inspection et extensions ; la prédiction descend depuis la racine.
56. **Quel DFS est implémenté ?** — DFS préordre itératif : visite du nœud, puis enfants ; une pile LIFO contient les visites à venir.
57. **Pourquoi empiler les enfants en ordre inverse ?** — La pile retire le dernier ajouté ; cela conserve l'ordre de parcours naturel des branches.
58. **Quel est le coût du DFS ?** — O(N) temps ; O(N) d'espace au pire pour la pile et le résultat.
59. **Quel BFS est implémenté ?** — Parcours en largeur par niveaux, avec la file FIFO du package.
60. **Pourquoi le BFS utilise-t-il une file ?** — Elle retire d'abord le nœud le plus ancien, ce qui visite les niveaux dans l'ordre.
61. **Quel est le coût du BFS ?** — O(N) temps, O(W) espace de file pour une largeur maximale W, O(N) au pire ; le résultat ajoute O(N).
62. **Comment fonctionne notre `Pile` ?** — Une liste Python : `append` empile et `pop` dépile en bout ; opérations usuelles O(1) amorti.
63. **Que se passe-t-il si on dépile une pile vide ?** — `depiler` et `sommet` lèvent `IndexError` avec un message explicite.
64. **Comment fonctionne notre `File` ?** — Une liste avec un indice de tête évite de décaler tous les éléments à chaque retrait ; les anciennes cases sont compactées périodiquement.
65. **Coût d'une opération de file ?** — Enfiler/défiler/premier O(1) amorti ; un compactage isolé peut coûter O(N).
66. **Que renvoie `hauteur()` ?** — 0 pour un arbre vide, 1 pour une racine seule ; le BFS calcule la hauteur en O(N) temps et O(W) espace.
67. **Comment compte-t-on les nœuds ?** — `compter_noeuds()` retourne la taille de l'index en O(1), index mis à jour aux insertions.
68. **Comment afficher un arbre multiway ?** — `afficher()` parcourt récursivement les enfants nommés et affiche les branches en ASCII.
69. **Comment les splits numériques utilisent-ils l'arbre ?** — La valeur ≤ seuil va vers `gauche`, sinon vers `droite` ; les tests confirment les prédictions.
70. **Comment les splits catégoriels binaires sont-ils stockés ?** — Les deux groupes de catégories sont associés aux liens `gauche` et `droite`.
71. **Comment le multiway choisit-il un enfant ?** — La catégorie devient la clé cherchée dans `Noeud.enfants` ; pour une modalité inconnue, le modèle conserve sa règle de repli majoritaire.
72. **Pourquoi ne pas utiliser une bibliothèque d'arbres ?** — Les liens, parcours, index et tests doivent être développés et défendus par les étudiants.
73. **Quelles incohérences l'insertion refuse-t-elle ?** — Identifiants ou étiquettes dupliqués, parent extérieur à l'arbre, racine déjà définie et côté binaire déjà occupé.
74. **Quelle différence avec treelib ?** — treelib fournit un composant générique préconstruit ; notre package implémente les seules opérations requises et rend les invariants visibles, mais leur fiabilité repose sur nos tests.
75. **Comment vérifier que la pile et la file sont vraiment utilisées ?** — DFS instancie `Pile`, tandis que BFS et `hauteur()` instancient `File`; les tests vérifient les ordres DFS/BFS attendus.

39. **Que produit l'interface ?** — Une explication textuelle des chemins et un fichier HTML autonome montrant les arbres, votes et actions de développement.
40. **Les boutons web ont-ils été testés ?** — Leur HTML/JavaScript est généré et sa présence est vérifiée, mais aucun clic réel en navigateur n'a été validé pendant cet audit.
41. **Quels tests automatisés existent ?** — Neuf `unittest` passent après ajout de validations de dimensions, jeu à une ligne et reproductibilité.
42. **Quelles fonctions sont facultatives ?** — Référence scikit-learn, visualisation de frontière matplotlib et page interactive ; le modèle d'évaluation peut s'exécuter sans les deux bibliothèques facultatives.
43. **Comment traiter une égalité des votes ?** — `Counter.most_common(1)` retourne le premier vote apparaissant parmi les ex æquo ; le code n'impose pas de règle métier distincte.
44. **Quel bug a été corrigé ?** — Des dimensions incohérentes pouvaient conduire à IndexError, et une forêt vide pouvait faire retourner une liste vide ; les validations rendent désormais ces erreurs explicites.
45. **Quel travail reste utile ?** — Tester les interactions du HTML en navigateur, valider les entrées CSV plus finement, stabiliser l'encodage console et évaluer la généralisation avec une méthode statistique plus robuste.
