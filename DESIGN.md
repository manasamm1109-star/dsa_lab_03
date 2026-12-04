# Link Prediction – Design Explanation

## Goal
Given an undirected social network G(V, E) (327 students, 5,818 edges), rank the
non-existent edges (U − E) by two scores and output the top K for each.

## Files
| File | Purpose |
|---|---|
| `link_prediction.py` | The whole implementation (standard library only) |
| `test_link_prediction.py` | Unit tests (`python test_link_prediction.py`) |
| `Jaccard.txt`, `Katz.txt` | Output, written by the program |

Run: `python link_prediction.py 50` (or without a number to be asked for K).
Place `contact-high-school-proj-graph.txt` in the same folder (or use `--data`).

## 1. Graph representation
The graph is stored as **adjacency lists**: a dictionary `node -> sorted list of neighbours`.
While reading, a temporary set per node removes duplicate edges and `(j, i)` repeats;
self-loops are skipped; the weight `w` is ignored (every edge = 1). Because the graph is
undirected, each edge appears in both endpoints' lists. |E| = (sum of degrees) / 2.

## 2. Non-existent edges (U − E)
All pairs `(u, v)` with `u < v` (each unordered pair once) that are **not** in `u`'s
adjacency list. For 327 nodes: 53,301 pairs − 5,818 edges = 47,483 candidates.

## 3. Jaccard's coefficient
`JC(u,v) = |N(u) ∩ N(v)| / |N(u) ∪ N(v)|`, computed with Python sets built from the
adjacency lists. If the union is empty (both nodes isolated) the score is defined as 0.

## 4. Katz's score
`KS(u,v) = Σ_{l=2..6} 0.1^l · paths_l(u,v)`.

Counting is level by level (BFS-style), once per source node `s`:
- `level[x]` = number of length-`l` paths from `s` ending at `x`; start with `level = {s: 1}`.
- To go from length `l` to `l+1`, push every count along each adjacency list:
  `next[w] += level[x]` for each neighbour `w` of `x`.
- After lengths 2, 3, 4, 5, 6 the counts are multiplied by `0.1^l` and added up.

One pass per source gives the scores to **all** targets at once, so the full run takes
about a second. Only non-edges with `v > s` are stored.

**Assumption to state in the exam:** "paths" are counted as walks (vertices may repeat),
which is the standard Katz definition and equals the entries of the adjacency matrix power A^l.
Counting only simple paths (no repeated vertex) would be much slower and is not what
level-by-level counting computes. The tests check the result against explicit matrix powers.

## 5. Ranking and output
Edges are sorted by score descending; ties are broken by `(u, v)` ascending so output is
deterministic. The first K are written as `node1 node2 score` lines (10 decimals) to
`Jaccard.txt` and `Katz.txt`. If K exceeds the number of non-edges, all are written.

## 6. Tests
Adjacency lists (duplicates, self-loops, weights, symmetry), non-edge set, Jaccard values
by hand and the empty-union case, Katz by hand and against matrix powers on a random graph,
disconnected pairs (score 0), ranking order and ties, and the contents of both output files.

## Complexity
Jaccard: O(|U − E| · d). Katz: O(|V| · 5 · |E|) – fast enough for this dataset.
