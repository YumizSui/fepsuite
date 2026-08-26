import unittest

from feprest import add_underline


class FakeAtom:
    def __init__(self, residue):
        self.residue = residue


class FakeTopology:
    def __init__(self):
        self.atoms = [FakeAtom("A"), FakeAtom("B"), FakeAtom("water")]
        self.received_selection = None

    def atom(self, index):
        return self.atoms[index]

    def select(self, selection):
        self.received_selection = selection
        return [1, 2]


class ExtraSelectionTests(unittest.TestCase):
    def test_selection_is_restricted_to_target_atoms(self):
        topology = FakeTopology()
        residues = add_underline.select_extra_residues(
            topology,
            "resid 1 or resid 2",
            target_atoms=[0, 1],
        )
        self.assertEqual(residues, {"B"})
        self.assertEqual(topology.received_selection, "resid 1 or resid 2")

    def test_empty_selection_does_not_call_topology(self):
        topology = FakeTopology()
        self.assertEqual(
            add_underline.select_extra_residues(topology, "", target_atoms=[0]),
            set(),
        )
        self.assertIsNone(topology.received_selection)


if __name__ == "__main__":
    unittest.main()
