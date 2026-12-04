"""
Link Prediction (Lab Exam 3) - Jaccard's coefficient and Katz's score.

Only the Python standard library is used (no graph libraries).

Usage:
    python link_prediction.py            -> asks for K
    python link_prediction.py graph.txt 50 -> file and K
    python link_prediction.py 50         -> K = 50 (default data file)

Outputs (written next to this script unless --outdir is given):
    Jaccard.txt   top-K non-existent edges ranked by Jaccard's coefficient
    Katz.txt      top-K non-existent edges ranked by Katz score (beta = 0.1)
"""

import argparse
import os
import sys

DEFAULT_DATA = "contact-high-school-proj-graph.txt"
BETA = 0.1          # Katz damping factor
MAX_LEN = 6         # Katz uses path lengths 2..6


# ---------------------------------------------------------------------------
# 1. Graph (adjacency lists)
# ---------------------------------------------------------------------------
def load_graph(path):
    """Read 'i j w' lines and return adjacency lists: {node: sorted list}.

    - The weight w is ignored (every edge counts as 1).
    - Self-loops (i == j) are skipped.
    - Duplicate edges, including (j, i) after (i, j), are stored once,
      because the graph is undirected and has no multi-edges.
    """
    neighbours = {}                      # node -> set (used only to dedupe)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:           # blank / malformed line
                continue
            i, j = int(parts[0]), int(parts[1])
            neighbours.setdefault(i, set())
            neighbours.setdefault(j, set())
            if i == j:                   # no self edges
                continue
            neighbours[i].add(j)
            neighbours[j].add(i)
    # Final structure: adjacency LISTS
    return {v: sorted(nb) for v, nb in neighbours.items()}


def num_edges(adj):
    """|E| = sum of degrees / 2."""
    return sum(len(nb) for nb in adj.values()) // 2


def non_edges(adj):
    """Yield every pair (u, v), u < v, that is NOT an edge (the set U - E)."""
    nodes = sorted(adj)
    nbr_sets = {v: set(adj[v]) for v in nodes}
    for a in range(len(nodes)):
        u = nodes[a]
        for b in range(a + 1, len(nodes)):
            v = nodes[b]
            if v not in nbr_sets[u]:
                yield (u, v)


# ---------------------------------------------------------------------------
# 2. Jaccard's coefficient
# ---------------------------------------------------------------------------
def jaccard_scores(adj):
    """Return {(u, v): JC} for every non-edge. JC = |N(u)&N(v)| / |N(u)|N(v)|.
    If the union is empty (both isolated) the score is defined as 0."""
    nbr_sets = {v: set(nb) for v, nb in adj.items()}
    scores = {}
    for u, v in non_edges(adj):
        union = len(nbr_sets[u] | nbr_sets[v])
        inter = len(nbr_sets[u] & nbr_sets[v])
        scores[(u, v)] = inter / union if union else 0.0
    return scores


# ---------------------------------------------------------------------------
# 3. Katz's score
# ---------------------------------------------------------------------------
def katz_scores(adj, beta=BETA, max_len=MAX_LEN):
    """Return {(u, v): KS} for every non-edge, KS = sum_{l=2..6} beta^l * paths_l.

    paths_l(s, v) is counted level by level (BFS-style): walks[l][x] is the
    number of length-l paths from the source s that end at x. Level l+1 is
    obtained by pushing each count along every adjacency list:
        walks[l+1][w] += walks[l][x]   for each neighbour w of x.
    This is done once per source node s, so all targets are handled together.

    NOTE: "paths" are counted as walks (vertices may repeat), the standard
    definition of Katz (it equals the entries of A^l). See DESIGN.md.
    """
    nbr_sets = {v: set(nb) for v, nb in adj.items()}
    scores = {}
    for s in sorted(adj):
        level = {s: 1}                           # length-0: only s itself
        counts = {}                              # target -> {l: count}
        for l in range(1, max_len + 1):
            nxt = {}
            for x, c in level.items():
                for w in adj[x]:
                    nxt[w] = nxt.get(w, 0) + c
            level = nxt
            if l >= 2:                           # lengths 2..6 only
                for v, c in level.items():
                    counts.setdefault(v, {})[l] = c
        # keep each unordered pair once (v > s), and only non-edges
        for v, per_len in counts.items():
            if v > s and v not in nbr_sets[s]:
                scores[(s, v)] = sum(beta ** l * c for l, c in per_len.items())
        # non-edges with no path of length 2..6 get score 0
        for v in adj:
            if v > s and v not in nbr_sets[s] and (s, v) not in scores:
                scores[(s, v)] = 0.0
    return scores


# ---------------------------------------------------------------------------
# 4. Ranking and output
# ---------------------------------------------------------------------------
def top_k(scores, k):
    """Sort by score descending; ties broken by (u, v) ascending so the
    output is deterministic. Return the first k entries."""
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:k]


def write_output(path, ranked, title):
    """Write 'u v score' lines (one non-edge per line) with a header."""
    with open(path, "w") as f:
        f.write(f"# {title}\n# node1 node2 score\n")
        for (u, v), sc in ranked:
            f.write(f"{u} {v} {sc:.10f}\n")


def run(data_path, k, outdir):
    adj = load_graph(data_path)
    n, m = len(adj), num_edges(adj)
    possible = n * (n - 1) // 2
    print(f"Vertices: {n}")
    print(f"Undirected edges: {m}")
    print(f"Possible undirected edges: {possible}")
    print(f"Nonexistent edges: {possible - m}")
    print()
    jc = top_k(jaccard_scores(adj), k)
    ks = top_k(katz_scores(adj), k)
    write_output(os.path.join(outdir, "Jaccard.txt"), jc,
                 f"Top {k} non-existent edges by Jaccard's coefficient")
    write_output(os.path.join(outdir, "Katz.txt"), ks,
                 f"Top {k} non-existent edges by Katz score (beta={BETA})")
    print(f"Top {k} Jaccard predictions saved to Jaccard.txt")
    print(f"Top {k} Katz predictions saved to Katz.txt")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Link prediction")
    p.add_argument("args", nargs="*",
                   help="<graph_file> <K>  (either order; both optional)")
    p.add_argument("--data", default=None)
    p.add_argument("--outdir", default=here)
    a = p.parse_args()
    k, data = None, a.data
    for x in a.args:                     # an integer is K, anything else is the file
        if x.lstrip("-").isdigit():
            k = int(x)
        else:
            data = x
    if data is None:
        data = os.path.join(here, DEFAULT_DATA)
    if k is None:
        k = int(input("Enter K (number of top edges to output): "))
    if k < 0:
        sys.exit("K must be non-negative")
    run(data, k, a.outdir)


if __name__ == "__main__":
    main()
