"""Tests for link_prediction.py. Run:  python test_link_prediction.py"""

import os
import tempfile
import unittest

import link_prediction as lp


def make_graph(lines):
    """Write edge lines to a temp file and load them."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    try:
        return lp.load_graph(f.name)
    finally:
        os.remove(f.name)


# Path graph 1-2-3-4 plus a pendant 5 attached to 2, and isolated-looking node 6
# (6 appears only via a self-loop, so it has no neighbours).
LINES = ["1 2 1", "2 3 1", "3 4 1", "2 5 7", "2 1 1", "3 2 1", "6 6 1"]


class TestGraph(unittest.TestCase):
    def test_adjacency_lists(self):
        adj = make_graph(LINES)
        self.assertEqual(adj[1], [2])
        self.assertEqual(adj[2], [1, 3, 5])
        self.assertEqual(adj[3], [2, 4])
        self.assertEqual(adj[6], [])            # self-loop ignored
        self.assertEqual(lp.num_edges(adj), 4)  # duplicates removed

    def test_weight_ignored_and_symmetric(self):
        adj = make_graph(LINES)
        for u, nb in adj.items():
            for v in nb:
                self.assertIn(u, adj[v])

    def test_non_edges(self):
        adj = make_graph(LINES)
        ne = set(lp.non_edges(adj))
        n = len(adj)
        self.assertEqual(len(ne), n * (n - 1) // 2 - 4)
        self.assertNotIn((1, 2), ne)
        self.assertIn((1, 3), ne)


class TestJaccard(unittest.TestCase):
    def setUp(self):
        self.adj = make_graph(LINES)
        self.jc = lp.jaccard_scores(self.adj)

    def test_values(self):
        # N(1)={2}, N(3)={2,4} -> inter 1, union 2
        self.assertAlmostEqual(self.jc[(1, 3)], 0.5)
        # N(1)={2}, N(5)={2} -> 1/1
        self.assertAlmostEqual(self.jc[(1, 5)], 1.0)
        # N(1)={2}, N(4)={3} -> 0/2
        self.assertAlmostEqual(self.jc[(1, 4)], 0.0)

    def test_empty_union(self):
        adj = make_graph(["1 2 1", "3 3 1", "4 4 1"])   # 3 and 4 isolated
        self.assertEqual(lp.jaccard_scores(adj)[(3, 4)], 0.0)

    def test_only_non_edges(self):
        self.assertNotIn((1, 2), self.jc)


class TestKatz(unittest.TestCase):
    def test_path_graph_by_hand(self):
        # Path 1-2-3-4: walks from 1 to 4 of length 3 = 1, length 5 = 2
        # (1-2-1-2-3-4, 1-2-3-2-3-4); lengths 2,4,6 impossible (parity).
        adj = make_graph(["1 2 1", "2 3 1", "3 4 1"])
        ks = lp.katz_scores(adj)
        # length 7 not counted. length 5 walks 1->4: 1-2-1-2-3-4, 1-2-3-2-3-4
        # and 1-2-3-4-3-4 -> 3 walks.
        expected = 0.1 ** 3 * 1 + 0.1 ** 5 * 3
        self.assertAlmostEqual(ks[(1, 4)], expected)
        # 1 -> 3: length 2: 1; length 4: 1-2-1-2-3, 1-2-3-2-3, 1-2-3-4-3 = 3;
        # length 6: 1-2-..: counts from A^6 -> computed below by matrix power
        self.assertAlmostEqual(ks[(1, 3)], self._matrix_katz(adj)[(1, 3)])

    @staticmethod
    def _matrix_katz(adj, beta=0.1):
        """Independent check: sum beta^l * A^l for l = 2..6 (dense matrices)."""
        nodes = sorted(adj)
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        A = [[0] * n for _ in range(n)]
        for u in nodes:
            for v in adj[u]:
                A[idx[u]][idx[v]] = 1
        P = A
        total = {}
        for l in range(2, 7):
            P = [[sum(P[i][k] * A[k][j] for k in range(n)) for j in range(n)]
                 for i in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    key = (nodes[i], nodes[j])
                    total[key] = total.get(key, 0.0) + beta ** l * P[i][j]
        return total

    def test_matches_matrix_powers_random_graph(self):
        import random
        random.seed(1)
        lines = [f"{random.randint(1, 12)} {random.randint(1, 12)} 1"
                 for _ in range(25)]
        adj = make_graph(lines)
        ks = lp.katz_scores(adj)
        ref = self._matrix_katz(adj)
        for pair, sc in ks.items():
            self.assertAlmostEqual(sc, ref[pair])
        # exactly the non-edges are scored
        self.assertEqual(set(ks), set(lp.non_edges(adj)))

    def test_disconnected_is_zero(self):
        adj = make_graph(["1 2 1", "3 4 1"])
        self.assertEqual(lp.katz_scores(adj)[(1, 3)], 0.0)


class TestRankingAndOutput(unittest.TestCase):
    def test_ranking_order_and_ties(self):
        ranked = lp.top_k({(1, 3): 0.5, (1, 2): 0.5, (2, 3): 0.9, (4, 5): 0.1}, 3)
        self.assertEqual([p for p, _ in ranked], [(2, 3), (1, 2), (1, 3)])

    def test_k_larger_than_available(self):
        self.assertEqual(len(lp.top_k({(1, 2): 1.0}, 10)), 1)

    def test_output_files(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "g.txt")
            with open(data, "w") as f:
                f.write("\n".join(LINES) + "\n")
            lp.run(data, 3, d)
            for name in ("Jaccard.txt", "Katz.txt"):
                with open(os.path.join(d, name)) as f:
                    rows = [l.split() for l in f if not l.startswith("#")]
                self.assertEqual(len(rows), 3)
                scores = [float(r[2]) for r in rows]
                self.assertEqual(scores, sorted(scores, reverse=True))
                adj = lp.load_graph(data)
                for r in rows:                   # none may be an existing edge
                    self.assertNotIn(int(r[1]), adj[int(r[0])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
