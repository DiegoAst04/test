#include <usearch/index_dense.hpp>
#include "vamana.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct fvecs_t {
    std::size_t count = 0;
    std::size_t dimensions = 0;
    std::vector<float> values;
};

static bool read_fvecs(char const* path, std::size_t limit, fvecs_t& result) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return false;
    while (result.count < limit) {
        std::int32_t dimensions = 0;
        input.read(reinterpret_cast<char*>(&dimensions), sizeof(dimensions));
        if (!input.eof() && !input)
            return false;
        if (input.eof())
            break;
        if (dimensions <= 0 || (result.dimensions && result.dimensions != static_cast<std::size_t>(dimensions)))
            return false;
        if (!result.dimensions)
            result.dimensions = static_cast<std::size_t>(dimensions);
        std::size_t offset = result.values.size();
        result.values.resize(offset + result.dimensions);
        input.read(reinterpret_cast<char*>(result.values.data() + offset),
                   static_cast<std::streamsize>(result.dimensions * sizeof(float)));
        if (!input)
            return false;
        ++result.count;
    }
    return result.count != 0;
}

static bool read_ivecs(char const* path, std::size_t limit,
                       std::vector<std::vector<std::size_t>>& result) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return false;
    std::size_t expected_dimensions = 0;
    while (result.size() < limit) {
        std::int32_t dimensions = 0;
        input.read(reinterpret_cast<char*>(&dimensions), sizeof(dimensions));
        if (input.eof())
            break;
        if (!input || dimensions <= 0 ||
            (expected_dimensions && static_cast<std::size_t>(dimensions) != expected_dimensions))
            return false;
        expected_dimensions = static_cast<std::size_t>(dimensions);
        std::vector<std::int32_t> row(expected_dimensions);
        input.read(reinterpret_cast<char*>(row.data()),
                   static_cast<std::streamsize>(row.size() * sizeof(std::int32_t)));
        if (!input)
            return false;
        std::vector<std::size_t> converted;
        converted.reserve(row.size());
        for (std::int32_t key : row) {
            if (key < 0)
                return false;
            converted.push_back(static_cast<std::size_t>(key));
        }
        result.push_back(converted);
    }
    return result.size() == limit;
}
static double l2_squared(float const* a, float const* b, std::size_t dimensions) {
    double distance = 0;
    for (std::size_t i = 0; i != dimensions; ++i) {
        double delta = static_cast<double>(a[i]) - b[i];
        distance += delta * delta;
    }
    return distance;
}

struct stats_t {
    double build_ms = 0;
    double search_us = 0;
    double recall = 0;
};

static void show_vamana_progress(std::size_t pass, std::size_t completed, std::size_t total, void*) {
    std::size_t step = (total + 9) / 10;
    if (completed == total || completed % step == 0)
        std::cout << "Vamana pass " << pass << ": " << (100 * completed / total) << "%\r" << std::flush;
}

static stats_t run_vamana(fvecs_t const& base, fvecs_t const& queries, std::size_t k,
                          std::vector<std::vector<std::size_t>> const& ground_truth) {
    unum::usearch::vamana_config_t config;
    config.max_degree = 32;
    config.expansion_build = 64;
    config.expansion_search = 64;
    config.theta_degrees = 60.0;
    config.progress = show_vamana_progress;
    unum::usearch::vamana_index_t index;

    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    if (!index.build(base.values.data(), base.count, base.dimensions, config))
        throw std::runtime_error("Vamana build failed");
    std::cout << "Vamana build complete.       \n";
    std::chrono::steady_clock::time_point built = std::chrono::steady_clock::now();

    std::size_t hits = 0;
    for (std::size_t q = 0; q != queries.count; ++q) {
        std::vector<unum::usearch::vamana_match_t> found =
            index.search(queries.values.data() + q * queries.dimensions, k);
        for (std::size_t i = 0; i != found.size(); ++i)
            if (std::find(ground_truth[q].begin(), ground_truth[q].end(), found[i].key) != ground_truth[q].end())
                ++hits;
    }
    std::chrono::steady_clock::time_point searched = std::chrono::steady_clock::now();
    stats_t result;
    result.build_ms = std::chrono::duration<double, std::milli>(built - start).count();
    result.search_us = std::chrono::duration<double, std::micro>(searched - built).count() / queries.count;
    result.recall = static_cast<double>(hits) / (queries.count * k);
    return result;
}

static stats_t run_hnsw(fvecs_t const& base, fvecs_t const& queries, std::size_t k,
                        std::vector<std::vector<std::size_t>> const& ground_truth) {
    using namespace unum::usearch;
    metric_punned_t metric(base.dimensions, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_config_t config(32, 64, 64);
    config.connectivity_base = 64;
    index_dense_t::state_result_t state = index_dense_t::make(
        metric, config, default_free_value<std::int64_t>(), index_limits_t{base.count, 1});
    if (!state)
        throw std::runtime_error("HNSW initialization failed: " + std::string(state.error.what()));
    index_dense_t& index = state.index;

    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i != base.count; ++i) {
        index_dense_t::add_result_t added = index.add(
            static_cast<std::int64_t>(i), base.values.data() + i * base.dimensions);
        if (!added)
            throw std::runtime_error("HNSW add failed");
    }
    std::chrono::steady_clock::time_point built = std::chrono::steady_clock::now();

    std::size_t hits = 0;
    for (std::size_t q = 0; q != queries.count; ++q) {
        index_dense_t::search_result_t found = index.search(
            queries.values.data() + q * queries.dimensions, k);
        for (std::size_t i = 0; i != found.size(); ++i) {
            std::size_t key = static_cast<std::size_t>(found[i].member.key);
            if (std::find(ground_truth[q].begin(), ground_truth[q].end(), key) != ground_truth[q].end())
                ++hits;
        }
    }
    std::chrono::steady_clock::time_point searched = std::chrono::steady_clock::now();
    stats_t result;
    result.build_ms = std::chrono::duration<double, std::milli>(built - start).count();
    result.search_us = std::chrono::duration<double, std::micro>(searched - built).count() / queries.count;
    result.recall = static_cast<double>(hits) / (queries.count * k);
    return result;
}

int main(int argc, char** argv) {
    std::size_t points_limit = argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10)) : 1500;
    std::size_t queries_limit = argc > 2 ? static_cast<std::size_t>(std::strtoull(argv[2], nullptr, 10)) : 100;
    std::size_t k = argc > 3 ? static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10)) : 10;
    std::string engine = argc > 4 ? argv[4] : "both";
    std::string base_path = argc > 5 ? argv[5] : "siftsmall/siftsmall_base.fvecs";
    std::string query_path = argc > 6 ? argv[6] : "siftsmall/siftsmall_query.fvecs";
    std::string groundtruth_path = argc > 7 ? argv[7] : "";
    if (!points_limit || !queries_limit || !k ||
        (engine != "both" && engine != "hnsw" && engine != "vamana")) {
        std::cerr << "Usage: vamana_bench [points=1500] [queries=100] [k=10] [both|hnsw|vamana] "
                     "[base.fvecs] [query.fvecs] [groundtruth.ivecs]\n";
        return 2;
    }

    fvecs_t base, queries;
    if (!read_fvecs(base_path.c_str(), points_limit, base) ||
        !read_fvecs(query_path.c_str(), queries_limit, queries) ||
        base.dimensions != queries.dimensions || base.count < k) {
        std::cerr << "Could not read compatible SIFT fvecs data. Check the file paths and limits.\n";
        return 1;
    }
    k = (std::min)(k, base.count);

    std::vector<std::vector<std::size_t>> ground_truth;
    if (!groundtruth_path.empty()) {
        if (!read_ivecs(groundtruth_path.c_str(), queries.count, ground_truth)) {
            std::cerr << "Could not read enough rows from the groundtruth ivecs file.\n";
            return 1;
        }
        for (std::size_t q = 0; q != ground_truth.size(); ++q) {
            if (ground_truth[q].size() < k) {
                std::cerr << "Groundtruth has fewer than k neighbors.\n";
                return 1;
            }
            for (std::size_t i = 0; i != k; ++i) {
                if (ground_truth[q][i] >= base.count) {
                    std::cerr << "Groundtruth contains IDs outside the loaded base; use the full 1M base.\n";
                    return 1;
                }
            }
            ground_truth[q].resize(k);
        }
    }
    else {
        // Compute exact neighbors within the loaded subset when no official GT is given.
        ground_truth.resize(queries.count);
        for (std::size_t q = 0; q != queries.count; ++q) {
            std::vector<std::pair<double, std::size_t>> ranked;
            ranked.reserve(base.count);
            float const* query = queries.values.data() + q * queries.dimensions;
            for (std::size_t i = 0; i != base.count; ++i)
                ranked.push_back(std::make_pair(l2_squared(query, base.values.data() + i * base.dimensions,
                                                           base.dimensions), i));
            std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end());
            for (std::size_t i = 0; i != k; ++i)
                ground_truth[q].push_back(ranked[i].second);
        }
    }

    try {
        std::cout << std::fixed << std::setprecision(3)
                  << "SIFT: " << base.count << " points, " << queries.count << " queries, k=" << k
                  << (groundtruth_path.empty() ? " (exact subset ground truth)\n" : " (official ground truth)\n")
                  << "engine,build_ms,search_us_per_query,recall@" << k << '\n';
        if (engine == "both" || engine == "hnsw") {
            stats_t result = run_hnsw(base, queries, k, ground_truth);
            std::cout << "HNSW," << result.build_ms << ',' << result.search_us << ',' << result.recall << '\n';
        }
        if (engine == "both" || engine == "vamana") {
            stats_t result = run_vamana(base, queries, k, ground_truth);
            std::cout << "Vamana," << result.build_ms << ',' << result.search_us << ',' << result.recall << '\n';
        }
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
