import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from donnees import FICHIER_CATEGORIEL_TRAIN, charger_csv
from random_forest_treelib import ArbreDecision, RandomForest, meilleur_split
from visualisation import generer_html


class TestArbreDecision(unittest.TestCase):
    def test_split_numerique(self):
        model = ArbreDecision(noms_features=["age"], max_depth=2).fit([[18], [20], [50], [60]], [0, 0, 1, 1])
        self.assertEqual(model.predict([[19], [55]]), [0, 1])
        self.assertEqual(model.arbre.get_node(model.arbre.root).data["type_split"], "numeric")

    def test_categorique_binary_et_modalite_inconnue(self):
        X = [["bas"], ["bas"], ["haut"], ["haut"]]
        model = ArbreDecision(noms_features=["niveau"], strategie="binary").fit(X, [0, 0, 1, 1])
        self.assertEqual(model.predict([["bas"], ["haut"]]), [0, 1])
        self.assertIn(model.predict([["nouveau"]])[0], (0, 1))
        self.assertEqual(model.arbre.get_node(model.arbre.root).data["type_split"], "categorical_binary")

    def test_categorique_multiway_et_valeur_manquante(self):
        X = [["a"], ["a"], ["b"], ["b"], [None], [None]]
        y = [0, 0, 1, 1, 1, 1]
        model = ArbreDecision(noms_features=["groupe"], strategie="multiway").fit(X, y)
        self.assertEqual(model.predict([["a"], ["b"], [None]]), [0, 1, 1])
        self.assertEqual(model.arbre.get_node(model.arbre.root).data["type_split"], "categorical_multiway")

    def test_gini_and_feature_selection(self):
        model = ArbreDecision(noms_features=["ignore", "utile"], features=["utile"]).fit(
            [[100, "x"], [200, "x"], [300, "y"], [400, "y"]], [0, 0, 1, 1])
        root = model.arbre.get_node(model.arbre.root).data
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

    def test_csv_categoriel_pour_multiway(self):
        X, y, _, noms = charger_csv(FICHIER_CATEGORIEL_TRAIN)
        self.assertIsInstance(X[0][noms.index("NiveauGlucose")], str)
        tree = ArbreDecision(noms_features=noms, strategie="multiway").fit(X, y)
        root = tree.arbre.get_node(tree.arbre.root).data
        self.assertEqual(root["type_split"], "categorical_multiway")
        self.assertGreaterEqual(len(root["enfants"]), 3)


if __name__ == "__main__":
    unittest.main()
