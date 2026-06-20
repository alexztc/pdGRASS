/**
 * pdGrass command-line driver
 *
 * Usage:
 *   ./pdgrass <input.mtx> [output.mtx] [--threads N] [--inner-threshold K]
 *
 * Positional arguments:
 *   input.mtx            Input graph in Matrix-Market format (required).
 *   output.mtx           Output sparsified graph  (default: sparseG.mtx).
 *
 * Optional flags:
 *   --threads N          Number of OpenMP threads to use.
 *                        Default: 0 (let OpenMP choose based on OMP_NUM_THREADS
 *                        or hardware concurrency).
 *
 *   --inner-threshold K  Subtasks with ≥ K off-tree edges are processed with
 *                        the inner-parallel strategy (multiple threads cooperate
 *                        inside one subtask). Subtasks smaller than K use the
 *                        outer-parallel strategy (one thread per subtask).
 *                        Default: 100000.
 *                        Tune this value if your graph has highly skewed LCA
 *                        groups (e.g. power-law graphs may have one giant group).
 *
 * Input format (Matrix Market, lower triangle):
 *   Lines starting with '%' are comments and are ignored.
 *   First data line:  N  M  L
 *     N  – number of vertices
 *     M  – maximum vertex ID (for 1-indexed vertex IDs; often M == N)
 *     L  – number of edges listed
 *   Each subsequent line:  u  v  w
 *     u, v  – 1-indexed vertex IDs   (u ≠ v; self-loops are silently ignored)
 *     w     – edge weight (positive real)
 *   Each undirected edge appears once (lower-triangular convention).
 *
 * Output format:
 *   First line:  <n_vertices>  <n_kept_edges>
 *   Each subsequent line:  u  v  w
 */

#include "pdgrass.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog
        << " <input.mtx> [output.mtx] [--threads N] [--inner-threshold K]\n"
        << "\n"
        << "  input.mtx             Input graph (Matrix-Market format)\n"
        << "  output.mtx            Output sparsified graph (default: sparseG.mtx)\n"
        << "  --threads N           OpenMP thread count (0 = auto)\n"
        << "  --inner-threshold K   Inner-parallel subtask size threshold\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) { print_usage(argv[0]); return EXIT_FAILURE; }

    std::string input_file;
    std::string output_file = "sparseG.mtx";
    int  threads         = pdgrass::DEFAULT_NUM_THREADS;
    int  inner_threshold = pdgrass::INNER_PARALLEL_THRESHOLD;

    // parse arguments
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--inner-threshold") == 0 && i + 1 < argc) {
            inner_threshold = std::atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            if (input_file.empty())       input_file  = argv[i];
            else if (output_file == "sparseG.mtx") output_file = argv[i];
        } else {
            std::cerr << "Unknown option: " << argv[i] << "\n";
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (input_file.empty()) { print_usage(argv[0]); return EXIT_FAILURE; }

    std::cout << "pdGrass — Parallel Distributed Graph Sparsification\n"
              << "Input           : " << input_file       << "\n"
              << "Output          : " << output_file      << "\n"
              << "Threads         : " << (threads ? threads : -1)  << (threads ? "" : " (auto)") << "\n"
              << "Inner threshold : " << inner_threshold  << "\n\n";

    try {
        auto result = pdgrass::sparsify(input_file, threads, inner_threshold);
        pdgrass::write_mtx(result, output_file);
        std::cout << "\nOutput written to: " << output_file << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
