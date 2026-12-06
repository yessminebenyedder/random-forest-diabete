import unittest

from structures_avancees import ArbreBinaire, File, Noeud, Pile


class TestPile(unittest.TestCase):
    def test_lifo_et_vide(self):
        pile = Pile()
        self.assertTrue(pile.est_vide())
        self.assertEqual(pile.taille(), 0)
        with self.assertRaises(IndexError):
            pile.depiler()
        with self.assertRaises(IndexError):
            pile.sommet()
        pile.empiler("a")
        pile.empiler("b")
        self.assertEqual(pile.sommet(), "b")
        self.assertEqual(pile.depiler(), "b")
        self.assertEqual(pile.depiler(), "a")
        self.assertTrue(pile.est_vide())


class TestFile(unittest.TestCase):
    def test_fifo_et_vide(self):
        file = File()
        self.assertTrue(file.est_vide())
        self.assertEqual(file.taille(), 0)
        with self.assertRaises(IndexError):
            file.defiler()
        with self.assertRaises(IndexError):
            file.premier()
        for valeur in range(100):
            file.enfiler(valeur)
        self.assertEqual(file.premier(), 0)
        self.assertEqual([file.defiler() for _ in range(100)], list(range(100)))
        self.assertTrue(file.est_vide())


class TestArbreBinaire(unittest.TestCase):
    def construire(self):
        arbre = ArbreBinaire()
        racine = arbre.ajouter_noeud(Noeud(1, tag="racine"))
        arbre.ajouter_noeud(Noeud(2, tag="gauche"), racine, "oui", "gauche")
        arbre.ajouter_noeud(Noeud(3, tag="droite"), racine, "non", "droite")
        arbre.ajouter_noeud(Noeud(4, tag="petit-enfant"), racine.gauche, "x")
        return arbre

    def test_liaisons_recherche_et_mesures(self):
        arbre = self.construire()
        self.assertIs(arbre.racine.gauche.parent, arbre.racine)
        self.assertIs(arbre.enfant_droit(1), arbre.rechercher(3))
        self.assertEqual(arbre.hauteur(), 3)
        self.assertEqual(arbre.compter_noeuds(), 4)
        self.assertIsNone(arbre.rechercher(99))

    def test_parcours_dfs_bfs(self):
        arbre = self.construire()
        self.assertEqual([n.identifiant for n in arbre.parcours_profondeur()], [1, 2, 4, 3])
        self.assertEqual([n.identifiant for n in arbre.parcours_largeur()], [1, 2, 3, 4])

    def test_arbre_vide_feuille_et_multiway(self):
        arbre = ArbreBinaire()
        self.assertEqual(arbre.parcours_profondeur(), [])
        self.assertEqual(arbre.parcours_largeur(), [])
        self.assertEqual(arbre.hauteur(), 0)
        self.assertEqual(arbre.compter_noeuds(), 0)
        feuille = Noeud("seule", valeur=1)
        arbre.definir_racine(feuille)
        self.assertTrue(feuille.est_feuille)
        self.assertFalse(feuille.est_decision)
        self.assertEqual(arbre.hauteur(), 1)
        decision = Noeud("decision", condition={"seuil": 3})
        self.assertFalse(decision.est_feuille)
        self.assertTrue(decision.est_decision)


if __name__ == "__main__":
    unittest.main()
