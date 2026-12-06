import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from donnees import FICHIER_CATEGORIEL_TRAIN, charger_csv
from random_forest_treelib import ArbreDecision, RandomForest, meilleur_split
from visualisation import generer_html


class TestArbreDecision(unittest.TestCase):
    def test_validation_dimensions_arbre_et_foret(self):
        with self.assertRaises(ValueError):
            ArbreDecision().fit([], [])
        with self.assertRaises(ValueError):
            ArbreDecision().fit([[1], [1, 2]], [0, 1])
        with self.assertRaises(ValueError):
            ArbreDecision().fit([[1], [2]], [0, 1]).predict([[1, 2]])
        with self.assertRaises(ValueError):
            RandomForest().fit([], [])
        with self.assertRaises(ValueError):
            RandomForest(n_arbres=0).fit([[1]], [0])
        with self.assertRaises(ValueError):
            RandomForest().predict([[1]])

    def test_arbre_une_ligne_et_foret_reproductible(self):
        model = ArbreDecision().fit([[4]], ["unique"])
        self.assertEqual(model.predict([[4]]), ["unique"])
        a = RandomForest(n_arbres=3, seed=17).fit([[0], [1], [8], [9]], [0, 0, 1, 1])
        b = RandomForest(n_arbres=3, seed=17).fit([[0], [1], [8], [9]], [0, 0, 1, 1])
        self.assertEqual(a.predict([[0], [9]]), b.predict([[0], [9]]))

    def test_split_numerique(self):
        model = ArbreDecision(noms_features=["age"], max_depth=2).fit([[18], [20], [50], [60]], [0, 0, 1, 1])
        self.assertEqual(model.predict([[19], [55]]), [0, 1])
        root = model.arbre.racine
        self.assertEqual(root.data["type_split"], "numeric")
        self.assertIs(root.gauche.parent, root)
        self.assertIs(root.droite.parent, root)

    def test_categorique_binary_et_modalite_inconnue(self):
        X = [["bas"], ["bas"], ["haut"], ["haut"]]
        model = ArbreDecision(noms_features=["niveau"], strategie="binary").fit(X, [0, 0, 1, 1])
        self.assertEqual(model.predict([["bas"], ["haut"]]), [0, 1])
        self.assertIn(model.predict([["nouveau"]])[0], (0, 1))
        root = model.arbre.racine
        self.assertEqual(root.data["type_split"], "categorical_binary")
        self.assertIsNotNone(root.gauche)
        self.assertIsNotNone(root.droite)

    def test_categorique_multiway_et_valeur_manquante(self):
        X = [["a"], ["a"], ["b"], ["b"], [None], [None]]
        y = [0, 0, 1, 1, 1, 1]
        model = ArbreDecision(noms_features=["groupe"], strategie="multiway").fit(X, y)
        self.assertEqual(model.predict([["a"], ["b"], [None]]), [0, 1, 1])
        root = model.arbre.racine
        self.assertEqual(root.data["type_split"], "categorical_multiway")
        self.assertEqual(set(root.enfants), {"a", "b", "(manquant)"})

    def test_gini_and_feature_selection(self):
        model = ArbreDecision(noms_features=["ignore", "utile"], features=["utile"]).fit(
            [[100, "x"], [200, "x"], [300, "y"], [400, "y"]], [0, 0, 1, 1])
        root = model.arbre.racine.data
        self.assertEqual(model.noms_features[root["feature"]], "utile")
        self.assertGreater(root["gain"], 0)

    def test_foret_reste_compatible(self):
        forest = RandomForest(n_arbres=3, seed=2).fit([[0], [1], [8], [9]], [0, 0, 1, 1], ["x"])
        self.assertEqual(len(forest.predict([[0], [9]])), 2)

    def test_visualisation_html_interactive(self):
        forest = RandomForest(n_arbres=1, strategie="multiway")
        forest.arbres = [ArbreDecision(noms_features=["groupe"], strategie="multiway").fit(
            [["a"], ["a"], ["b"], ["b"], ["c"], ["c"]], [0, 0, 1, 1, 1, 1])]
        with TemporaryDirectory() as tmp:
            path = generer_html(forest, ["groupe"], fichier=Path(tmp) / "arbre.html", ouvrir=False)
            page = path.read_text(encoding="utf-8")
            self.assertIn("Tout d&eacute;velopper", page)
            self.assertIn("Multiway Split", page)
            self.assertIn("Gini = ", page)

    def test_visualisation_split_binaire_avec_prediction(self):
        forest = RandomForest(n_arbres=3, seed=4).fit([[10], [20], [50], [60]], [0, 0, 1, 1], ["age"])
        observation = [15]
        votes = [arbre.predict([observation])[0] for arbre in forest.arbres]
        prediction = {"x": observation, "votes": votes, "final": forest.predict([observation])[0]}
        with TemporaryDirectory() as tmp:
            path = generer_html(forest, ["age"], prediction, fichier=Path(tmp) / "binaire.html", ouvrir=False)
            page = path.read_text(encoding="utf-8")
            self.assertIn("age <=", page)
            self.assertIn("Chemin pr&eacute;dit", page)

    def test_csv_categoriel_pour_multiway(self):
        X, y, _, noms = charger_csv(FICHIER_CATEGORIEL_TRAIN)
        self.assertIsInstance(X[0][noms.index("NiveauGlucose")], str)
        tree = ArbreDecision(noms_features=noms, strategie="multiway").fit(X, y)
        root = tree.arbre.racine
        self.assertEqual(root.data["type_split"], "categorical_multiway")
        self.assertGreaterEqual(len(root.enfants), 3)


if __name__ == "__main__":
    unittest.main()
