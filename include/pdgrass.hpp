/**
 * pdGRASS: Parallel Distributed Graph Spectral Sparsification
 *
 * Reference:
 *   Tiancheng Zhao et al., "pdGRASS: A Fast Parallel Density-Aware Algorithm
 *   for Graph Spectral Sparsification", arXiv:2508.20403, 2025.
 *   https://arxiv.org/abs/2508.20403
 *
 * Reduces a weighted undirected graph to a sparse subgraph that preserves
 * spectral properties (suitable as a Laplacian preconditioner).
 *
 * Algorithm overview:
 *   1. Compute effective edge weights combining original weight, node degree,
 *      and BFS distance from the highest-volume root.
 *   2. Build a Maximum Effective Weight Spanning Tree (MEWST) via Kruskal.
 *   3. For each off-tree edge, compute a "recovery distance" on the tree.
 *   4. Group off-tree edges by their LCA; within each group, use β-BFS to
 *      detect "similar" (redundant) edges and discard them.
 *   5. Output: spanning tree  ∪  selected off-tree edges.
 *
 * Parallelization:
 *   - Large subtasks (≥ INNER_PARALLEL_THRESHOLD edges): inner-parallel —
 *     multiple threads work on one subtask simultaneously.
 *   - Medium subtasks: outer-parallel — each thread takes one subtask
 *     (OpenMP dynamic scheduling).
 *   - Single-edge subtasks: trivially kept without any BFS.
 */

#pragma once

#include <vector>
#include <string>

namespace pdgrass {

// ── Tuneable parameters ──────────────────────────────────────────────────────

/**
 * Number of OpenMP threads to use.
 * Set to 0 to let OpenMP choose (usually = hardware concurrency).
 */
constexpr int DEFAULT_NUM_THREADS = 0;

/**
 * Subtasks with ≥ this many off-tree edges are handled by "inner parallel":
 * multiple threads collaborate inside a single subtask.
 * Smaller subtasks are dispatched via "outer parallel" (one thread per task).
 */
constexpr int INNER_PARALLEL_THRESHOLD = 100'000;

/**
 * w_eff formula:  w_eff(u,v) = w * log(max(deg[u], deg[v])) / (d[u] + d[v])
 * where d[·] is the unweighted BFS distance from the chosen root.
 * The log base is e (natural log via std::log).
 */

// ── Public types ─────────────────────────────────────────────────────────────

struct WeightedEdge {
    int   u, v;    ///< 1-indexed endpoint IDs
    double w;      ///< edge weight  (> 0)
};

struct SparsifyResult {
    std::vector<WeightedEdge> edges;   ///< edges kept in the sparsifier
    int  n_vertices;                   ///< |V| reported by the input file
    int  n_input_edges;                ///< |E| in original graph (self-loops excluded)
    // timing (milliseconds)
    double ms_effective_weight;
    double ms_mst;
    double ms_lca_recovery;
    double ms_similarity_inner;
    double ms_similarity_outer;
    double ms_total;
};

// ── Main entry point ─────────────────────────────────────────────────────────

/**
 * sparsify() — read a graph from an MTX file and return the sparsified graph.
 *
 * @param mtx_file   Path to a Matrix-Market (.mtx) file.
 *                   Expected format (header lines starting with '%' are skipped):
 *                       N  M  L
 *                       u1 v1 w1
 *                       ...
 *                   where N = number of vertices, M = max vertex ID,
 *                   L = number of listed edges (lower-triangular entries).
 *                   Vertices are 1-indexed; self-loops are ignored.
 *
 *                   *** Input convention — no duplicate edges ***
 *                   The input represents an undirected graph, whose adjacency
 *                   matrix A is symmetric (A[i][j] = A[j][i]).  Each undirected
 *                   edge must appear EXACTLY ONCE in the file — i.e. only the
 *                   lower-triangular entry (u > v) is listed.  The algorithm
 *                   internally adds the symmetric counterpart to build the
 *                   bidirectional adjacency list.  Listing both (u,v) and (v,u)
 *                   would double-count the edge and corrupt weights, degrees,
 *                   and the spanning-tree construction.
 *
 * @param num_threads  Number of OpenMP threads.  0 → use OMP_NUM_THREADS / hw default.
 *
 * @param inner_threshold
 *                   Subtasks with ≥ this many edges use inner-parallel BFS.
 *                   Tune based on your graph's structure and CPU count.
 *                   Default: INNER_PARALLEL_THRESHOLD (100 000).
 *
 * @return SparsifyResult containing the kept edges and timing breakdowns.
 */
SparsifyResult sparsify(const std::string& mtx_file,
                        int  num_threads       = DEFAULT_NUM_THREADS,
                        int  inner_threshold   = INNER_PARALLEL_THRESHOLD);

/**
 * write_mtx() — write a SparsifyResult to an MTX-like text file.
 *
 * Output format:
 *     <n_vertices> <n_edges>
 *     <u> <v> <w>
 *     ...
 */
void write_mtx(const SparsifyResult& result, const std::string& out_file);

} // namespace pdgrass
