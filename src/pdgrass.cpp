/**
 * pdGrass — Parallel Distributed Graph Sparsification
 * Implementation file
 */

#include "pdgrass.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <vector>

#include <omp.h>
#include <sys/time.h>

namespace pdgrass {

// ── Internal types ────────────────────────────────────────────────────────────

struct Edge {
    int    u, v, lca;
    bool   in_tree;       ///< true if selected into the spanning tree
    double w;             ///< original weight
    double w_eff;         ///< effective weight (used for MST selection)
    double w_re;          ///< recovery weight  (used for off-tree ordering)
};

struct Subtask {
    int lca;    ///< LCA that all edges in this group share
    int e_num;  ///< number of off-tree edges in this group
    int st_id;  ///< starting index in lca_next linked list
};

// ── Helpers ───────────────────────────────────────────────────────────────────

static double wall_ms() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

/** Path-compressed union-find. */
static int find_set(int x, int* fa) {
    if (fa[x] != x) fa[x] = find_set(fa[x], fa);
    return fa[x];
}

/**
 * LCA query using binary-lifting table.
 *
 * @param u, v        1-indexed vertices
 * @param depth       BFS depth on MST  (root = 0)
 * @param fa          flattened 2-D table fa[node * (log+1) + level]
 * @param max_log     highest level in the table  (floor(log2(max_depth))+1)
 * @return depth of lca(u,v)
 */
static int lca_depth(int u, int v,
                     const int* depth, const int* fa, int max_log)
{
    int a = u, b = v;
    if (depth[b] > depth[a]) std::swap(a, b);

    // lift 'a' to the same depth as 'b'
    for (int d = max_log; d >= 0; --d)
        if (depth[fa[a * (max_log + 1) + d]] >= depth[b])
            a = fa[a * (max_log + 1) + d];

    if (a == b) return depth[a];

    for (int d = max_log; d >= 0; --d)
        if (fa[a * (max_log + 1) + d] != fa[b * (max_log + 1) + d]) {
            a = fa[a * (max_log + 1) + d];
            b = fa[b * (max_log + 1) + d];
        }

    return depth[fa[a * (max_log + 1) + 0]];
}

/**
 * β-BFS on the spanning tree.
 *
 * Marks all nodes reachable within β hops from 'start' in vis[·] using
 * the given flag value (2 for the u-side, 4 for the v-side).
 * The sentinel 0 separates BFS layers.
 */
static void beta_bfs(int start, int beta, unsigned char flag,
                     unsigned char* vis,
                     const int* mst_head, const int* mst_next, const int* mst_v)
{
    std::queue<int> q;
    q.push(start);
    q.push(0);           // sentinel: end of layer 0
    vis[start] = flag;

    int layer = 0;
    while (layer < beta) {
        int u = q.front(); q.pop();
        if (u == 0) {
            ++layer;
            if (layer < beta) q.push(0);
        } else {
            for (int id = mst_head[u]; id; id = mst_next[id]) {
                int w = mst_v[id];
                if (!vis[w]) {
                    vis[w] = flag;
                    q.push(w);
                }
            }
        }
    }
}

// ── Main algorithm ────────────────────────────────────────────────────────────

SparsifyResult sparsify(const std::string& mtx_file,
                        int  num_threads,
                        int  inner_threshold)
{
    // ── 0. Thread count ────────────────────────────────────────────────────

    if (num_threads > 0) omp_set_num_threads(num_threads);
    int T = 1;
    #pragma omp parallel
    {
        #pragma omp single
        T = omp_get_num_threads();
    }

    // ── 1. Read graph ──────────────────────────────────────────────────────

    std::ifstream fin(mtx_file);
    if (!fin) throw std::runtime_error("Cannot open: " + mtx_file);

    // skip comment/header lines starting with '%'
    while (fin.peek() == '%') fin.ignore(4096, '\n');

    int N, M, L;
    fin >> N >> M >> L;
    // N  = declared vertex count
    // M  = max vertex ID (may equal N, or be larger in some formats)
    // L  = number of edges listed in the file

    // Adjacency linked-list (1-indexed, both directions stored)
    std::vector<int> head(N + 1, 0);
    std::vector<int> ep(2 * L + 2, 0);   // previous pointer in list
    std::vector<int> ev(2 * L + 2, 0);   // neighbour vertex
    int nnz = 0;

    std::vector<Edge> edges;
    edges.reserve(L);

    std::vector<double> volume(N + 1, 0.0);
    std::vector<int>    degree(N + 1, 0);

    for (int i = 0; i < L; ++i) {
        int x, y; double w;
        fin >> x >> y >> w;
        if (x == y) continue;          // ignore self-loops
        if (x < y) std::swap(x, y);   // store lower-triangle

        // build undirected adjacency list
        ep[++nnz] = head[x]; ev[nnz] = y; head[x] = nnz;
        ep[++nnz] = head[y]; ev[nnz] = x; head[y] = nnz;

        edges.push_back({x, y, -1, false, w, 0.0, 0.0});
        volume[x] += w;  volume[y] += w;
        degree[x]++;     degree[y]++;
    }
    fin.close();

    int E = (int)edges.size();   // actual edge count (self-loops removed)

    // ── 2. Connected-component analysis (BFS) ─────────────────────────────

    std::vector<int> comp(N + 1, 0);
    int n_comp = 0;
    int empty_verts = 0;    // vertices with no edges
    std::vector<int> comp_sizes;

    {
        std::queue<int> q;
        for (int i = 1; i <= N; ++i) {
            if (!head[i]) { ++empty_verts; continue; }
            if (comp[i]) continue;
            comp[i] = ++n_comp;
            q.push(i);
            int sz = 1;
            while (!q.empty()) {
                int u = q.front(); q.pop();
                for (int j = head[u]; j; j = ep[j]) {
                    int v = ev[j];
                    if (!comp[v]) { comp[v] = n_comp; q.push(v); ++sz; }
                }
            }
            comp_sizes.push_back(sz);
        }
        std::sort(comp_sizes.begin(), comp_sizes.end(), std::greater<int>());
    }

    int n_active = N - empty_verts;   // vertices that belong to some edge

    // ── 3. Choose root: highest-volume vertex ─────────────────────────────

    int root = 1;
    double max_vol = 0.0;
    for (int i = 1; i <= N; ++i)
        if (volume[i] > max_vol) { max_vol = volume[i]; root = i; }

    // ── 4. BFS distance from root (unweighted) ────────────────────────────

    std::vector<int> dist(M + 1, -1);
    {
        std::queue<int> q;
        q.push(root); dist[root] = 0;
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int j = head[u]; j; j = ep[j]) {
                int v = ev[j];
                if (dist[v] == -1) { dist[v] = dist[u] + 1; q.push(v); }
            }
        }
    }

    // ── 5. Effective weight ────────────────────────────────────────────────

    double t0 = wall_ms();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < E; ++i) {
        int u = edges[i].u, v = edges[i].v;
        double w = edges[i].w;
        int du = dist[u], dv = dist[v];
        // Guard against unreachable vertices (disconnected component from root)
        if (du < 0 || dv < 0 || du + dv == 0) {
            edges[i].w_eff = w;
        } else {
            edges[i].w_eff = w * std::log(1.0 * std::max(degree[u], degree[v]))
                             / (du + dv);
        }
    }

    double t_weff = wall_ms() - t0;

    // ── 6. Kruskal: Maximum Effective Weight Spanning Tree ─────────────────

    t0 = wall_ms();

    // sort descending by w_eff
    std::sort(edges.begin(), edges.end(),
              [](const Edge& a, const Edge& b){ return a.w_eff > b.w_eff; });

    std::vector<int> uf(N + 1);
    for (int i = 1; i <= N; ++i) uf[i] = i;

    std::vector<Edge> tree_edges, off_edges;
    tree_edges.reserve(n_active);
    off_edges.reserve(E);

    int tree_target = n_active - 1;   // a spanning forest needs n_active-1 edges
    int stop_at = -1;

    for (int i = 0; i < E; ++i) {
        int fu = find_set(edges[i].u, uf.data());
        int fv = find_set(edges[i].v, uf.data());
        if (fu != fv) {
            edges[i].in_tree = true;
            tree_edges.push_back(edges[i]);
            if (fu < fv) uf[fu] = fv; else uf[fv] = fu;
            if ((int)tree_edges.size() == tree_target) { stop_at = i + 1; break; }
        } else {
            off_edges.push_back(edges[i]);
        }
    }
    for (int i = (stop_at < 0 ? E : stop_at); i < E; ++i)
        off_edges.push_back(edges[i]);

    int sp = (int)tree_edges.size();
    int off = (int)off_edges.size();

    double t_mst = wall_ms() - t0;

    // ── 7. Build spanning tree adjacency list ──────────────────────────────

    // mst_head / mst_next / mst_v: linked list for tree neighbours
    // mst_w: edge weight stored as 1/w (resistance distance contribution)
    std::vector<int>    mst_head(N + 1, 0);
    std::vector<int>    mst_next(2 * sp + 2, 0);
    std::vector<int>    mst_v   (2 * sp + 2, 0);
    std::vector<double> mst_w   (2 * sp + 2, 0.0);
    int mst_nnz = 0;

    auto mst_add_edge = [&](int u, int v, double w) {
        mst_next[++mst_nnz] = mst_head[u];
        mst_v[mst_nnz] = v;
        mst_w[mst_nnz] = 1.0 / w;   // resistance = 1/weight
        mst_head[u] = mst_nnz;
    };

    for (auto& e : tree_edges) {
        mst_add_edge(e.u, e.v, e.w);
        mst_add_edge(e.v, e.u, e.w);
    }

    // ── 8. BFS on MST: depth + weighted distance + parent ─────────────────

    std::vector<int>    mst_depth(N + 1, -1);
    std::vector<int>    mst_fa0  (N + 1, 0);
    std::vector<double> mst_dist (N + 1, 0.0);

    {
        std::queue<int> q;
        mst_depth[root] = 0; mst_dist[root] = 0.0;
        q.push(root);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int j = mst_head[u]; j; j = mst_next[j]) {
                int v = mst_v[j];
                if (mst_depth[v] == -1) {
                    mst_depth[v] = mst_depth[u] + 1;
                    mst_dist[v]  = mst_dist[u]  + mst_w[j];
                    mst_fa0[v]   = u;
                    q.push(v);
                }
            }
        }
    }

    // ── 9. Build binary-lifting table for O(log N) LCA ────────────────────

    int max_depth = *std::max_element(mst_depth.begin() + 1, mst_depth.end());
    int max_log   = (max_depth > 0) ? (int)std::log2(max_depth) + 1 : 1;

    // fa[node * (max_log+1) + level] = 2^level-th ancestor of node
    int fa_size = (N + 1) * (max_log + 1);
    std::vector<int> fa(fa_size, 0);

    for (int i = 1; i <= N; ++i) fa[i * (max_log + 1)] = mst_fa0[i];
    for (int d = 1; d <= max_log; ++d)
        for (int i = 1; i <= N; ++i) {
            int p = fa[i * (max_log + 1) + (d - 1)];
            fa[i * (max_log + 1) + d] = fa[p * (max_log + 1) + (d - 1)];
        }

    // ── 10. Compute LCA + recovery weight for each off-tree edge ──────────

    t0 = wall_ms();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < off; ++i) {
        int u = off_edges[i].u, v = off_edges[i].v;
        int a = u, b = v;

        // standard binary-lifting LCA
        if (mst_depth[b] > mst_depth[a]) std::swap(a, b);
        for (int d = max_log; d >= 0; --d)
            if (mst_depth[fa[a*(max_log+1)+d]] >= mst_depth[b])
                a = fa[a*(max_log+1)+d];
        int lca_node;
        if (a == b) {
            lca_node = a;
        } else {
            for (int d = max_log; d >= 0; --d)
                if (fa[a*(max_log+1)+d] != fa[b*(max_log+1)+d]) {
                    a = fa[a*(max_log+1)+d];
                    b = fa[b*(max_log+1)+d];
                }
            lca_node = fa[a*(max_log+1)+0];
        }

        off_edges[i].lca = lca_node;

        // recovery distance on tree (sum of resistance distances along path)
        double re_dist = mst_dist[u] + mst_dist[v] - 2.0 * mst_dist[lca_node];
        off_edges[i].w_re = re_dist * off_edges[i].w;
    }

    // sort off-tree edges by recovery weight descending (most important first)
    std::stable_sort(off_edges.begin(), off_edges.end(),
                     [](const Edge& a, const Edge& b){ return a.w_re > b.w_re; });

    double t_lca = wall_ms() - t0;

    // ── 11. Group off-tree edges by LCA ───────────────────────────────────

    std::vector<int> lca_head(N + 1, -1);
    std::vector<int> lca_next(off, -1);
    std::vector<int> lca_num (N + 1, 0);

    // traverse in reverse so the linked list preserves original order
    for (int i = off - 1; i >= 0; --i) {
        int lc = off_edges[i].lca;
        lca_next[i] = lca_head[lc];
        lca_head[lc] = i;
        ++lca_num[lc];
    }

    // collect non-empty groups
    std::vector<Subtask> subtasks;
    subtasks.reserve(1024);
    for (int i = 1; i <= M; ++i) {
        if (lca_head[i] >= 0)
            subtasks.push_back({i, lca_num[i], lca_head[i]});
    }

    // sort subtasks descending by size (largest first, for scheduling)
    std::sort(subtasks.begin(), subtasks.end(),
              [](const Subtask& a, const Subtask& b){ return a.e_num > b.e_num; });

    // find break point: first subtask with < inner_threshold edges
    int n_tasks = (int)subtasks.size();
    int break_pt = n_tasks;   // by default all go to outer-parallel
    for (int i = 0; i < n_tasks; ++i) {
        if (subtasks[i].e_num < inner_threshold) { break_pt = i; break; }
    }
    // special case: if only the very largest task exceeds threshold but is
    // more than 2x the second-largest, process just that one as inner-parallel
    if (break_pt == 0 && n_tasks > 1 &&
        subtasks[0].e_num > 2 * subtasks[1].e_num)
        break_pt = 1;

    // skip single-edge subtasks in outer-parallel (no check needed)
    int active_tasks = n_tasks;
    for (int i = n_tasks - 1; i >= 0; --i) {
        if (subtasks[i].e_num > 1) { active_tasks = i + 1; break; }
    }

    int max_subtask_sz = subtasks.empty() ? 1 : subtasks[0].e_num;

    // ── 12. Allocate per-thread working memory ─────────────────────────────

    // vis[·] uses unsigned char flags:
    //   0 = not visited
    //   2 = reachable from u only
    //   4 = reachable from v only
    //   6 = reachable from both  → similar!
    //   3 = special: LCA when depth[u]==depth[v] (counts as both sides)
    int Blk = T;    // one vis array per thread
    std::vector<unsigned char*> vis_pool(Blk);
    for (int i = 0; i < Blk; ++i)
        vis_pool[i] = new unsigned char[M + 1]();

    std::vector<std::vector<int>> sim_ids(Blk);  // candidate similar edge ids

    std::vector<int> set_id1(max_subtask_sz);          // inner-parallel: shared set
    std::vector<int> par_id (Blk);                     // inner-parallel: which edges to check this round
    std::vector<int> set_ids(max_subtask_sz * T);      // outer-parallel: per-thread set

    std::vector<bool> similar(off, false);

    // ── 13. Inner-parallel stage (large subtasks) ──────────────────────────

    double t_inner0 = wall_ms();

    for (int st = 0; st < break_pt; ++st) {
        // collect edge indices for this subtask
        int sz = 0;
        for (int i = subtasks[st].st_id; i >= 0; i = lca_next[i])
            set_id1[sz++] = i;

        for (int i = 0; i < sz; ) {
            // find up to Blk non-similar edges starting at position i
            int pk = 0;
            for (int j = i; j < sz && pk < Blk; ++j) {
                if (!similar[set_id1[j]]) par_id[pk++] = j;
            }
            if (pk == 0) break;

            // parallel BFS for each selected edge
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < pk; ++j) {
                int eid = set_id1[par_id[j]];
                int u   = off_edges[eid].u;
                int v   = off_edges[eid].v;
                int lc  = off_edges[eid].lca;
                int beta = std::min(mst_depth[u], mst_depth[v]) - mst_depth[lc];
                int pid  = j;   // thread-local slot

                unsigned char* vis = vis_pool[pid];
                memset(vis, 0, (M + 1) * sizeof(unsigned char));

                beta_bfs(u, beta, 2, vis, mst_head.data(), mst_next.data(), mst_v.data());
                beta_bfs(v, beta, 4, vis, mst_head.data(), mst_next.data(), mst_v.data());

                // special case: when depth[u]==depth[v], the LCA is reachable
                // from both sides simultaneously
                if (mst_depth[u] == mst_depth[v]) vis[lc] = 3;

                // scan remaining edges in the group for similarity
                sim_ids[pid].clear();
                for (int z = par_id[j] + 1; z < sz; ++z) {
                    int zid = set_id1[z];
                    unsigned char f = vis[off_edges[zid].u] + vis[off_edges[zid].v];
                    // f in (4,8) means one side hit 2 and the other hit 4 → similar
                    if (f > 4 && f < 8) sim_ids[pid].push_back(zid);
                }
            }

            // serial merge of similarity marks (avoid data race)
            for (int j = 0; j < pk; ++j) {
                int eid = set_id1[par_id[j]];
                if (similar[eid]) continue;   // already marked by a prior pass
                for (int z : sim_ids[j]) similar[z] = true;
            }

            i = par_id[pk - 1] + 1;   // advance past the last checked position
        }
    }

    double t_inner = wall_ms() - t_inner0;

    // ── 14. Outer-parallel stage (medium subtasks) ─────────────────────────

    double t_outer0 = wall_ms();

    #pragma omp parallel for schedule(dynamic)
    for (int st = break_pt; st < active_tasks; ++st) {
        int pid = omp_get_thread_num();
        int* set_id = set_ids.data() + pid * max_subtask_sz;
        unsigned char* vis = vis_pool[pid];

        int sz = 0;
        for (int i = subtasks[st].st_id; i >= 0; i = lca_next[i])
            set_id[sz++] = i;

        for (int i = 0; i < sz; ++i) {
            int eid = set_id[i];
            if (similar[eid]) continue;

            int u   = off_edges[eid].u;
            int v   = off_edges[eid].v;
            int lc  = off_edges[eid].lca;
            int beta = std::min(mst_depth[u], mst_depth[v]) - mst_depth[lc];

            memset(vis, 0, (M + 1) * sizeof(unsigned char));
            beta_bfs(u, beta, 2, vis, mst_head.data(), mst_next.data(), mst_v.data());
            beta_bfs(v, beta, 4, vis, mst_head.data(), mst_next.data(), mst_v.data());
            if (mst_depth[u] == mst_depth[v]) vis[lc] = 3;

            for (int j = i + 1; j < sz; ++j) {
                int jid = set_id[j];
                unsigned char f = vis[off_edges[jid].u] + vis[off_edges[jid].v];
                if (f > 4 && f < 8) similar[jid] = true;
            }
        }
    }

    double t_outer = wall_ms() - t_outer0;

    // ── 15. Collect result ─────────────────────────────────────────────────

    SparsifyResult result;
    result.n_vertices   = M;
    result.n_input_edges = E;

    for (auto& e : tree_edges)
        result.edges.push_back({e.u, e.v, e.w});

    int kept_off = 0;
    for (int i = 0; i < off; ++i) {
        if (!similar[i]) {
            result.edges.push_back({off_edges[i].u, off_edges[i].v, off_edges[i].w});
            ++kept_off;
        }
    }

    result.ms_effective_weight  = t_weff;
    result.ms_mst               = t_mst;
    result.ms_lca_recovery      = t_lca;
    result.ms_similarity_inner  = t_inner;
    result.ms_similarity_outer  = t_outer;
    result.ms_total             = t_weff + t_mst + t_lca + t_inner + t_outer;

    // print summary
    std::cout << "---- pdGrass Result ----\n"
              << "Input edges     : " << E       << "\n"
              << "Tree edges      : " << sp      << "\n"
              << "Off-tree kept   : " << kept_off << "\n"
              << "Output edges    : " << result.edges.size() << "  ("
              << 100.0 * result.edges.size() / E << "%)\n"
              << "Threads used    : " << T       << "\n"
              << "-- Timing (ms) --\n"
              << "  w_eff         : " << t_weff  << "\n"
              << "  MST           : " << t_mst   << "\n"
              << "  LCA+recovery  : " << t_lca   << "\n"
              << "  similarity(in): " << t_inner << "\n"
              << "  similarity(out): "<< t_outer << "\n"
              << "  total         : " << result.ms_total << "\n";

    // cleanup
    for (int i = 0; i < Blk; ++i) delete[] vis_pool[i];

    return result;
}

// ── I/O helper ────────────────────────────────────────────────────────────────

void write_mtx(const SparsifyResult& result, const std::string& out_file) {
    FILE* f = fopen(out_file.c_str(), "w");
    if (!f) throw std::runtime_error("Cannot write: " + out_file);
    fprintf(f, "%d %d\n", result.n_vertices, (int)result.edges.size());
    for (auto& e : result.edges)
        fprintf(f, "%d %d %.17g\n", e.u, e.v, e.w);
    fclose(f);
}

} // namespace pdgrass
