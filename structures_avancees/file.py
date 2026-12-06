"""File FIFO avec indice de tête pour des retraits amortis en O(1)."""


class File:
    def __init__(self):
        self._elements = []
        self._tete = 0

    def enfiler(self, element):
        self._elements.append(element)

    def defiler(self):
        if self.est_vide():
            raise IndexError("Impossible de défiler une file vide.")
        element = self._elements[self._tete]
        self._tete += 1
        if self._tete == len(self._elements):
            self._elements = []
            self._tete = 0
        elif self._tete >= 64 and self._tete * 2 >= len(self._elements):
            self._elements = self._elements[self._tete:]
            self._tete = 0
        return element

    def premier(self):
        if self.est_vide():
            raise IndexError("Une file vide n'a pas de premier élément.")
        return self._elements[self._tete]

    def est_vide(self):
        return self._tete >= len(self._elements)

    def taille(self):
        return len(self._elements) - self._tete
