#ifndef UNUM_USEARCH_VAMANA_HPP
#define UNUM_USEARCH_VAMANA_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace unum {
namespace usearch {

struct vamana_config_t {
    std::size_t max_degree = 32;       // R in the paper
    std::size_t expansion_build = 64;  // L in the paper
    std::size_t expansion_search = 64;
    double alpha = 1.2;
    std::uint32_t random_seed = 42;
};

struct vamana_match_t {
    std::size_t key;
    double distance; // Squared Euclidean distance
};

/**
 * A batch-built, in-memory Vamana index using squared Euclidean distance.
 * Input vectors are copied into the index, so the source buffer may be freed
 * after build() returns.
 */
class vamana_index_t {
  public:
    bool build(float const* vectors, std::size_t count, std::size_t dimensions,
               vamana_config_t config = vamana_config_t()) {
        if (!vectors || !count || !dimensions || config.max_degree < 1 ||
            !config.expansion_build || !config.expansion_search || config.alpha < 1.0)
            return false;

        std::vector<float> data(vectors, vectors + count * dimensions);
        std::vector<std::vector<std::size_t>> graph(count);
        std::size_t degree = (std::min)(config.max_degree, count - 1);

        std::mt19937 random(config.random_seed);
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});

        // Vamana starts from a random directed graph.
        for (std::size_t i = 0; i != count; ++i) {
            std::unordered_set<std::size_t> chosen;
            chosen.reserve(degree * 2 + 1);
            while (graph[i].size() < degree) {
                std::size_t neighbor = static_cast<std::size_t>(random()) % count;
                if (neighbor != i && chosen.insert(neighbor).second)
                    graph[i].push_back(neighbor);
            }
        }

        // The dataset medoid is the point nearest to the coordinate-wise mean.
        std::vector<double> centroid(dimensions, 0.0);
        for (std::size_t i = 0; i != count; ++i)
            for (std::size_t d = 0; d != dimensions; ++d)
                centroid[d] += data[i * dimensions + d];
        for (std::size_t d = 0; d != dimensions; ++d)
            centroid[d] /= static_cast<double>(count);
        std::size_t medoid = 0;
        double medoid_distance = (std::numeric_limits<double>::max)();
        for (std::size_t i = 0; i != count; ++i) {
            double distance = 0;
            for (std::size_t d = 0; d != dimensions; ++d) {
                double delta = data[i * dimensions + d] - centroid[d];
                distance += delta * delta;
            }
            if (distance < medoid_distance) {
                medoid = i;
                medoid_distance = distance;
            }
        }

        // Algorithm 3: first pass alpha=1, then a pass with configured alpha.
        for (int pass = 0; pass != 2; ++pass) {
            double alpha = pass == 0 ? 1.0 : config.alpha;
            std::shuffle(order.begin(), order.end(), random);
            for (std::size_t point : order) {
                std::vector<std::size_t> visited =
                    greedy_search_(data, graph, count, dimensions, medoid,
                                   data.data() + point * dimensions, 1, config.expansion_build).visited;
                robust_prune_(data, dimensions, point, visited, alpha, degree, graph);

                // Add reverse edges, pruning a destination when its degree exceeds R.
                std::vector<std::size_t> outgoing = graph[point];
                for (std::size_t neighbor : outgoing) {
                    std::vector<std::size_t>& reverse = graph[neighbor];
                    if (std::find(reverse.begin(), reverse.end(), point) != reverse.end())
                        continue;
                    if (reverse.size() < degree)
                        reverse.push_back(point);
                    else {
                        reverse.push_back(point);
                        robust_prune_(data, dimensions, neighbor, reverse, alpha, degree, graph);
                    }
                }
            }
        }

        data_.swap(data);
        graph_.swap(graph);
        count_ = count;
        dimensions_ = dimensions;
        medoid_ = medoid;
        config_ = config;
        return true;
    }

    std::vector<vamana_match_t> search(float const* query, std::size_t wanted,
                                       std::size_t expansion = 0) const {
        if (!query || !count_ || !wanted)
            return std::vector<vamana_match_t>();
        if (!expansion)
            expansion = config_.expansion_search;
        expansion = (std::max)(expansion, wanted);
        std::vector<std::size_t> candidates =
            greedy_search_(data_, graph_, count_, dimensions_, medoid_, query, wanted, expansion).candidates;
        std::vector<vamana_match_t> results;
        results.reserve((std::min)(wanted, candidates.size()));
        for (std::size_t id : candidates)
            results.push_back(vamana_match_t{id, distance_(query, data_.data() + id * dimensions_, dimensions_)});
        std::sort(results.begin(), results.end(), [](vamana_match_t const& a, vamana_match_t const& b) {
            return a.distance < b.distance || (a.distance == b.distance && a.key < b.key);
        });
        if (results.size() > wanted)
            results.resize(wanted);
        return results;
    }

    std::size_t size() const { return count_; }
    std::size_t dimensions() const { return dimensions_; }
    std::size_t medoid() const { return medoid_; }
    std::vector<std::size_t> const& neighbors(std::size_t id) const { return graph_.at(id); }

  private:
    struct traversal_t {
        std::vector<std::size_t> candidates;
        std::vector<std::size_t> visited;
    };

    static double distance_(float const* a, float const* b, std::size_t dimensions) {
        double result = 0;
        for (std::size_t d = 0; d != dimensions; ++d) {
            double delta = static_cast<double>(a[d]) - b[d];
            result += delta * delta;
        }
        return result;
    }

    static traversal_t greedy_search_(std::vector<float> const& data,
                                      std::vector<std::vector<std::size_t>> const& graph,
                                      std::size_t count, std::size_t dimensions,
                                      std::size_t start, float const* query,
                                      std::size_t wanted, std::size_t expansion) {
        traversal_t result;
        if (!count)
            return result;
        expansion = (std::max)(std::size_t{1}, (std::min)(expansion, count));
        std::vector<double> distances(count, (std::numeric_limits<double>::max)());
        std::vector<unsigned char> visited(count, 0);
        result.candidates.push_back(start);
        distances[start] = distance_(query, data.data() + start * dimensions, dimensions);

        while (true) {
            std::size_t next = count;
            double best = (std::numeric_limits<double>::max)();
            for (std::size_t id : result.candidates)
                if (!visited[id] && distances[id] < best) {
                    next = id;
                    best = distances[id];
                }
            if (next == count)
                break;
            visited[next] = 1;
            result.visited.push_back(next);
            for (std::size_t neighbor : graph[next]) {
                if (distances[neighbor] == (std::numeric_limits<double>::max)()) {
                    distances[neighbor] = distance_(query, data.data() + neighbor * dimensions, dimensions);
                    result.candidates.push_back(neighbor);
                }
            }
            std::sort(result.candidates.begin(), result.candidates.end(), [&](std::size_t a, std::size_t b) {
                return distances[a] < distances[b] || (distances[a] == distances[b] && a < b);
            });
            if (result.candidates.size() > expansion)
                result.candidates.resize(expansion);
        }
        if (result.candidates.size() > wanted)
            result.candidates.resize(wanted);
        return result;
    }

    static void robust_prune_(std::vector<float> const& data, std::size_t dimensions,
                              std::size_t point, std::vector<std::size_t> candidates,
                              double alpha, std::size_t degree,
                              std::vector<std::vector<std::size_t>>& graph) {
        std::vector<std::size_t>& old = graph[point];
        candidates.insert(candidates.end(), old.begin(), old.end());
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        candidates.erase(std::remove(candidates.begin(), candidates.end(), point), candidates.end());

        float const* origin = data.data() + point * dimensions;
        std::sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
            double da = distance_(origin, data.data() + a * dimensions, dimensions);
            double db = distance_(origin, data.data() + b * dimensions, dimensions);
            return da < db || (da == db && a < b);
        });

        old.clear();
        while (!candidates.empty() && old.size() < degree) {
            std::size_t selected = candidates.front();
            old.push_back(selected);
            candidates.erase(candidates.begin());
            float const* selected_vector = data.data() + selected * dimensions;
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](std::size_t candidate) {
                double selected_to_candidate =
                    distance_(selected_vector, data.data() + candidate * dimensions, dimensions);
                double point_to_candidate = distance_(origin, data.data() + candidate * dimensions, dimensions);
                return alpha * alpha * selected_to_candidate <= point_to_candidate;
            }), candidates.end());
        }
    }

    std::vector<float> data_;
    std::vector<std::vector<std::size_t>> graph_;
    std::size_t count_ = 0;
    std::size_t dimensions_ = 0;
    std::size_t medoid_ = 0;
    vamana_config_t config_;
};

} // namespace usearch
} // namespace unum

#endif // UNUM_USEARCH_VAMANA_HPP
