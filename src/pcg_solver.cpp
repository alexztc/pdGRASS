/**
 * pcg_solver — Preconditioned Conjugate Gradient for Laplacian systems
 *
 * Usage:
 *   ./pcg_solver <original_graph.mtx> <sparsified_graph.mtx> [tol] [max_iter]
 *
 * Solves  L_G · x = b  using L_P as a preconditioner (LDLT factorisation),
 * where L_G is the Laplacian of the original graph G and L_P is the Laplacian
 * of the sparsified preconditioner graph P.
 *
 * Input format (same as pdgrass):
 *   N M nnz
 *   u1 v1 w1
 *   ...
 * Lines beginning with '%' or '#' are treated as comments and skipped.
 * Vertices are 1-indexed; the matrix is stored as the lower triangle
 * (symmetric counterpart is added automatically).
 *
 * Parameters:
 *   tol       Absolute residual tolerance  ||r||₂ < tol   (default 1e-3)
 *   max_iter  Maximum PCG iterations                       (default 1000)
 *
 * Output:
 *   - Number of PCG iterations to convergence
 *   - Timing for: file I/O, Laplacian construction, Cholesky decomposition,
 *     and PCG iterations.
 */

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <sys/time.h>

#include "Eigen/Sparse"
#include "Eigen/Cholesky"

using namespace Eigen;
using SpMat = SparseMatrix<double>;

// ── Helpers ───────────────────────────────────────────────────────────────────

static double wall_ms() {
    struct timeval tv; gettimeofday(&tv, nullptr);
    return tv.tv_sec * 1e3 + tv.tv_usec * 1e-3;
}

/**
 * Load a sparse symmetric matrix from a COO-format text file.
 *
 * File format:
 *   <rows> <cols> <nnz>
 *   <row> <col> <value>     ← 1-indexed; only lower or upper triangle needed
 *   ...
 * Both the given entry and its symmetric counterpart are added unless row==col.
 *
 * @param filename  Path to the MTX file.
 * @return Eigen sparse matrix (n × n, where n = rows from the header).
 */
static SpMat load_coo(const std::string& filename) {
    std::ifstream f(filename);
    if (!f) throw std::runtime_error("Cannot open: " + filename);

    // skip comments
    while (f.peek() == '%' || f.peek() == '#') f.ignore(4096, '\n');

    int n, m, nnz;
    f >> n >> m >> nnz;

    std::vector<Triplet<double>> trips;
    trips.reserve(nnz * 2);

    for (int i = 0; i < nnz; ++i) {
        int r, c; double v;
        f >> r >> c >> v;
        --r; --c;   // convert to 0-indexed
        if (r < 0 || r >= n || c < 0 || c >= n)
            throw std::runtime_error("Index out of bounds in " + filename);
        trips.emplace_back(r, c, v);
        if (r != c) trips.emplace_back(c, r, v);
    }

    SpMat mat(n, n);
    mat.setFromTriplets(trips.begin(), trips.end());
    return mat;
}

/**
 * Convert an adjacency matrix A to its graph Laplacian  L = D − A,
 * where D is the diagonal degree matrix:  D[i] = sum_j A[i][j].
 *
 * @param adj  Symmetric sparse adjacency matrix.
 * @return Sparse Laplacian matrix (same dimensions as adj).
 */
static SpMat adjacency_to_laplacian(const SpMat& adj) {
    int n = adj.rows();
    SpMat L(n, n);

    VectorXd deg = adj * VectorXd::Ones(n);   // row sums = degrees

    std::vector<Triplet<double>> trips;
    trips.reserve(adj.nonZeros() + n);

    for (int k = 0; k < adj.outerSize(); ++k) {
        trips.emplace_back(k, k, deg[k]);     // diagonal: degree
        for (SpMat::InnerIterator it(adj, k); it; ++it) {
            if (it.row() != it.col())
                trips.emplace_back(it.row(), it.col(), -it.value());
        }
    }

    L.setFromTriplets(trips.begin(), trips.end());
    return L;
}

// ── PCG solver ────────────────────────────────────────────────────────────────

/**
 * Solve  A·x = b  using Preconditioned Conjugate Gradient.
 *
 * Uses SimplicialLDLT decomposition of M as the preconditioner.
 * Convergence criterion:  ||r||₂ < tol.
 *
 * @param A        System matrix (symmetric positive semi-definite Laplacian)
 * @param b        Right-hand side vector
 * @param M_prec   Preconditioner matrix (sparsified Laplacian)
 * @param tol      Absolute residual tolerance
 * @param max_iter Maximum number of iterations
 * @return {solution x, number of iterations performed}
 * @throws std::runtime_error if Cholesky decomposition or convergence fails
 */
static std::pair<VectorXd, int>
pcg(const SpMat& A, const VectorXd& b,
    const SpMat& M_prec, double tol, int max_iter)
{
    int n = A.rows();
    VectorXd x = VectorXd::Zero(n);
    VectorXd r = b - A * x;

    std::cout << "Cholesky decomposition ... ";
    double t0 = wall_ms();
    SimplicialLDLT<SpMat> chol(M_prec);
    if (chol.info() != Success)
        throw std::runtime_error("Cholesky decomposition failed. "
            "Preconditioner may not be positive definite.");
    std::cout << wall_ms() - t0 << " ms\n";

    VectorXd z = chol.solve(r);
    VectorXd p = z;
    double rz  = r.dot(z);
    int iter   = 0;

    while (iter < max_iter) {
        ++iter;
        VectorXd Ap    = A * p;
        double alpha   = rz / p.dot(Ap);
        x             += alpha * p;
        r             -= alpha * Ap;

        if (r.norm() < tol) return {x, iter};

        z              = chol.solve(r);
        double rz_new  = r.dot(z);
        p              = z + (rz_new / rz) * p;
        rz             = rz_new;

        if (iter % 50 == 0)
            std::cout << "  iter " << iter << "  ||r|| = " << r.norm() << "\n";
    }

    throw std::runtime_error("PCG did not converge in " +
                             std::to_string(max_iter) + " iterations.");
}

// ── main ─────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <original.mtx> <preconditioner.mtx> [tol] [max_iter]\n"
                  << "\n"
                  << "  original.mtx        Adjacency matrix of the full graph G\n"
                  << "  preconditioner.mtx  Adjacency matrix of the sparsifier P\n"
                  << "  tol                 Residual tolerance (default 1e-3)\n"
                  << "  max_iter            Max PCG iterations (default 1000)\n";
        return EXIT_FAILURE;
    }

    std::string file_A = argv[1];
    std::string file_M = argv[2];
    double tol      = (argc >= 4) ? std::atof(argv[3]) : 1e-3;
    int    max_iter = (argc >= 5) ? std::atoi(argv[4]) : 1000;

    try {
        double t0, t1;

        std::cout << "== Loading graphs ==\n";
        t0 = wall_ms();
        SpMat adj_A = load_coo(file_A);
        SpMat adj_M = load_coo(file_M);
        t1 = wall_ms();
        std::cout << "Read time: " << t1 - t0 << " ms\n";
        std::cout << "  G size : " << adj_A.rows() << " x " << adj_A.cols()
                  << "  nnz = " << adj_A.nonZeros() << "\n";
        std::cout << "  P size : " << adj_M.rows() << " x " << adj_M.cols()
                  << "  nnz = " << adj_M.nonZeros() << "\n";

        std::cout << "\n== Building Laplacians ==\n";
        t0 = wall_ms();
        SpMat L_A = adjacency_to_laplacian(adj_A);
        SpMat L_M = adjacency_to_laplacian(adj_M);
        t1 = wall_ms();
        std::cout << "Transform time: " << t1 - t0 << " ms\n";

        // Right-hand side: all-ones vector (orthogonal projection handled by
        // the Laplacian's null space; PCG converges to a particular solution)
        VectorXd b = VectorXd::Ones(L_A.rows());

        std::cout << "\n== Running PCG ==\n";
        std::cout << "  tolerance = " << tol
                  << "  max_iter = " << max_iter << "\n";
        t0 = wall_ms();
        auto [x, n_iter] = pcg(L_A, b, L_M, tol, max_iter);
        t1 = wall_ms();

        std::cout << "\n== Result ==\n"
                  << "Converged in  : " << n_iter << " iterations\n"
                  << "PCG wall time : " << t1 - t0 << " ms\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
