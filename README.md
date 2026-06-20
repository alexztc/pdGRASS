# pdGrass — Parallel Density-Aware Algorithm for Graph Spectral Sparsification

pdGrass produces a sparse subgraph of a weighted undirected graph that
preserves the graph's spectral properties. The sparsified graph is
well-suited as a **Laplacian preconditioner**: when used inside a
Preconditioned Conjugate Gradient (PCG) solver, it can dramatically reduce
the number of iterations needed to solve `L·x = b`.

---

## Algorithm

Given a weighted undirected graph G = (V, E, w):

1. **Effective weight** — For each edge (u, v) with weight w, compute

   ```
   w_eff(u,v) = w · log(max(deg[u], deg[v])) / (d_root[u] + d_root[v])
   ```

   where `d_root[·]` is the unweighted BFS distance from the
   highest-volume vertex (sum of incident edge weights).

2. **Maximum Effective Weight Spanning Tree** — Run Kruskal's algorithm
   on edges sorted by `w_eff` (descending). This yields the spanning tree
   T and the set of off-tree edges F = E \ T.

   > **Note — spanning tree is not unique.**
   > The algorithm only requires *some* spanning tree as the backbone; the
   > choice of tree affects which edges become off-tree candidates but does
   > not change the correctness of the sparsification.  This implementation
   > always constructs a spanning tree internally via the classic Kruskal
   > algorithm for self-containedness.  An alternative usage pattern is to
   > supply a pre-computed spanning tree alongside the original graph (e.g.
   > one produced by an external tool or a domain-specific heuristic), which
   > is straightforward to support by bypassing the Kruskal phase.

3. **Recovery weight** — For each off-tree edge e = (u, v), compute

   ```
   w_re(e) = dist_T(u, v) · w(e)
   ```

   where `dist_T(u, v)` is the sum of resistance distances (1/w) along
   the unique tree path from u to v. The LCA is found in O(log N) using
   a binary-lifting table.

4. **Similarity detection (strict condition)** — Sort off-tree edges by
   `w_re` (descending). For each edge e = (u, v) in order:
   - Perform β-BFS on T from u (flag = 2) and from v (flag = 4), where
     β = min(depth[u], depth[v]) − depth[lca(u, v)].
   - An edge e′ = (u′, v′) in the same LCA group is *similar* to e if
     both u′ and v′ are reached (one from the u-BFS, one from the v-BFS).
   - Similar edges are discarded; the current edge e is kept.

5. **Output** — T ∪ {kept off-tree edges}.

### Parallelization

Edges are grouped by their LCA. Each group is an independent subproblem.

| Subproblem size | Strategy |
|---|---|
| ≥ `--inner-threshold` (default 100 000) | **Inner parallel**: multiple OpenMP threads cooperate inside one subproblem. |
| 2 – inner_threshold−1 | **Outer parallel**: one thread per subproblem (`schedule(dynamic)`). |
| 1 | Trivially kept; no BFS needed. |

---

## Building

### Prerequisites

| Dependency | Notes |
|---|---|
| C++17 compiler | GCC ≥ 9 or Clang ≥ 10 |
| CMake ≥ 3.14 | |
| OpenMP | Usually bundled with the compiler |
| Eigen 3.3+ | Header-only; can be installed from a package manager |

**Install Eigen (Linux / macOS)**

```bash
# Debian/Ubuntu
sudo apt install libeigen3-dev

# macOS (Homebrew)
brew install eigen
```

Or use the bundled copy included in this repository (one level up at `../Eigen`).

### Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

If Eigen is not installed system-wide, point CMake to it:

```bash
cmake .. -DEIGEN_DIR=/path/to/eigen
```

This produces two executables:

| Binary | Purpose |
|---|---|
| `pdgrass` | Sparsify a graph |
| `pcg_solver` | Validate quality via PCG |

---

## Input Format

**Matrix-Market adjacency list** (`.mtx`):

```
% optional comment lines starting with %
N  M  L
u1 v1 w1
u2 v2 w2
...
```

| Field | Meaning |
|---|---|
| `N` | Number of vertices (used for array sizing) |
| `M` | Maximum vertex ID (≥ N; can equal N for compact graphs) |
| `L` | Number of edges listed |
| `u`, `v` | 1-indexed vertex IDs; `u ≠ v` (self-loops are ignored) |
| `w` | Edge weight (positive real) |

**No duplicate edges** — the input is the lower triangle of a symmetric adjacency
matrix, which corresponds to an undirected graph (A = Aᵀ).  Each undirected
edge must appear **exactly once** (with u > v by convention).  The algorithm
internally adds the reverse direction to build its bidirectional adjacency list.
Listing both `(u, v)` and `(v, u)` would double-count the edge, corrupting
edge weights, vertex degrees, and the spanning-tree construction.

---

## Usage

### Graph sparsification

```
./pdgrass <input.mtx> [output.mtx] [--threads N] [--inner-threshold K]
```

| Argument | Default | Description |
|---|---|---|
| `input.mtx` | — | Input graph (required) |
| `output.mtx` | `sparseG.mtx` | Output sparsified graph |
| `--threads N` | 0 (auto) | Number of OpenMP threads. `0` lets OpenMP decide (usually = number of physical cores). |
| `--inner-threshold K` | `100000` | Subproblems with ≥ K off-tree edges use the inner-parallel strategy. Decrease for finer-grained graphs; increase for very skewed LCA distributions. |

**Example**

```bash
./pdgrass data/graph.mtx result/sparse.mtx --threads 8 --inner-threshold 50000
```

### PCG quality validation

```
./pcg_solver <original.mtx> <sparsified.mtx> [tol] [max_iter]
```

| Argument | Default | Description |
|---|---|---|
| `original.mtx` | — | Original graph (required) |
| `sparsified.mtx` | — | Sparsifier output (required) |
| `tol` | `1e-3` | Absolute residual tolerance `‖r‖₂ < tol` |
| `max_iter` | `1000` | Maximum PCG iterations before failure |

The solver constructs both Laplacians, factorises the sparsifier via
SimplicialLDLT (Cholesky), then runs PCG on the original system.
Fewer iterations indicate a higher-quality sparsifier.

**Example**

```bash
./pcg_solver data/graph.mtx result/sparse.mtx 1e-6 2000
```

---

## Using as a Library

```cpp
#include "pdgrass.hpp"

int main() {
    // Sparsify with 8 threads; inner-parallel for subtasks ≥ 50 000 edges
    pdgrass::SparsifyResult r = pdgrass::sparsify("graph.mtx", 8, 50000);

    // r.edges         — kept edges (WeightedEdge: u, v, w)
    // r.ms_total      — total wall time (ms)
    // r.n_input_edges — original edge count

    pdgrass::write_mtx(r, "sparse.mtx");
}
```

Link with `-fopenmp` and include the `include/` directory.

---

## Output Format

```
<n_vertices> <n_kept_edges>
u1 v1 w1
u2 v2 w2
...
```

Vertex IDs are 1-indexed. Each edge appears once.

---

## Test Data

Graph benchmarks used for evaluation are sourced from the
**SuiteSparse Matrix Collection** (formerly the University of Florida Sparse Matrix Collection):

> Timothy A. Davis and Yifan Hu, "The University of Florida Sparse Matrix Collection",
> *ACM Transactions on Mathematical Software*, 38(1), 2011.
> https://sparse.tamu.edu/

The collection provides thousands of real-world sparse matrices in Matrix-Market (`.mtx`)
format, covering application domains such as scientific simulation, social networks,
circuit design, and more.  When downloading a matrix:

1. Choose a **symmetric, real-valued** matrix (the adjacency/graph category works well).
2. Download the **Matrix Market** format (`.mtx`).
3. The file may include the full symmetric matrix (both triangles) or only the lower
   triangle — check the header comment.  If both `(u, v)` and `(v, u)` are listed,
   pre-process the file to keep only the lower-triangular entries before running pdGRASS.

## Performance Notes

- Time complexity: O(E log E) for sorting + O(E · N) worst-case for BFS
  (in practice much less due to β-truncation and LCA grouping).
- Memory: O(N log N) for the binary-lifting table; O(T · N) for per-thread
  BFS visited arrays.
- The algorithm is most effective on large sparse graphs (tens of thousands
  to millions of edges) where inner/outer parallelism can saturate all cores.

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Citation

If you use pdGrass in research, please cite the paper:

```bibtex
@article{zhao2025pdgrass,
  title   = {pdGRASS: A Fast Parallel Density-Aware Algorithm for Graph Spectral Sparsification},
  author  = {Zhao, Tiancheng and Yin, Zekun and An, Huihai and Yang, Xiaoyu
             and Jin, Zhou and Shen, Jiasi and Xu, Helen},
  journal = {arXiv preprint arXiv:2508.20403},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.20403}
}
```
