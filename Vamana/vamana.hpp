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
#include <utility>
#include <vector>

namespace unum {
namespace usearch {

struct vamana_config_t {
    std::size_t max_degree = 32;       // R in the paper
    std::size_t expansion_build = 64;  // L in the paper
    std::size_t expansion_search = 64;
    double theta_degrees = 60.0;
    std::uint32_t random_seed = 42;
    void (*progress)(std::size_t pass, std::size_t completed, std::size_t total, void* context) = nullptr;
    void* progress_context = nullptr;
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
            !config.expansion_build || !config.expansion_search ||
            !(config.theta_degrees > 0.0 && config.theta_degrees <= 180.0))
            return false;
        if (count > (std::numeric_limits<std::size_t>::max)() / dimensions)
            return false;

        std::vector<float> data(vectors, vectors + count * dimensions);
        std::vector<std::vector<std::size_t>> graph(count);
        std::size_t degree = (std::min)(config.max_degree, count - 1);
        for (std::size_t i = 0; i != count; ++i)
            graph[i].reserve(degree + 1);

        std::mt19937 random(config.random_seed);
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::unordered_set<std::size_t> chosen;
        chosen.reserve(degree * 2 + 1);

        // Vamana starts from a random directed graph.
        for (std::size_t i = 0; i != count; ++i) {
            chosen.clear();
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

        // Keep Vamana's two construction passes; both use directional cone pruning.
        double theta_radians = config.theta_degrees * 3.14159265358979323846 / 180.0;
        double cosine_threshold = std::cos(theta_radians);
        search_workspace_t workspace(count);
        workspace.prune_candidates.reserve(config.expansion_build + degree + 1);
        workspace.ranked_candidates.reserve(config.expansion_build + degree + 1);
        workspace.outgoing.reserve(degree);
        for (int pass = 0; pass != 2; ++pass) {
            std::shuffle(order.begin(), order.end(), random);
            std::size_t completed = 0;
            for (std::size_t point : order) {
                greedy_search_(data, graph, dimensions, medoid,
                               data.data() + point * dimensions, config.expansion_build, workspace);
                robust_prune_(data, dimensions, point, workspace.visited, cosine_threshold, degree, graph, workspace);

                // Add reverse edges, pruning a destination when its degree exceeds R.
                workspace.outgoing.assign(graph[point].begin(), graph[point].end());
                for (std::size_t neighbor : workspace.outgoing) {
                    std::vector<std::size_t>& reverse = graph[neighbor];
                    if (std::find(reverse.begin(), reverse.end(), point) != reverse.end())
                        continue;
                    if (reverse.size() < degree)
                        reverse.push_back(point);
                    else {
                        reverse.push_back(point);
                        robust_prune_(data, dimensions, neighbor, reverse, cosine_threshold, degree, graph, workspace);
                    }
                }
                ++completed;
                if (config.progress && (completed == count || completed % ((std::max)(std::size_t{1}, count / 100)) == 0))
                    config.progress(static_cast<std::size_t>(pass + 1), completed, count, config.progress_context);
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
        search_workspace_t workspace(count_);
        greedy_search_(data_, graph_, dimensions_, medoid_, query, expansion, workspace);
        std::vector<std::size_t> candidates = workspace.candidates;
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
    struct search_workspace_t {
        std::vector<float> distances;
        std::vector<std::uint32_t> distance_epochs;
        std::vector<std::uint32_t> visited_epochs;
        std::vector<std::size_t> candidates;
        std::vector<std::size_t> visited;
        std::vector<std::size_t> prune_candidates;
        std::vector<std::pair<float, std::size_t>> ranked_candidates;
        std::vector<std::size_t> outgoing;

        std::uint32_t epoch = 0;

        explicit search_workspace_t(std::size_t count)
            : distances(count), distance_epochs(count, 0), visited_epochs(count, 0) {}

        void start() {
            if (++epoch == 0) {
                std::fill(distance_epochs.begin(), distance_epochs.end(), 0);
                std::fill(visited_epochs.begin(), visited_epochs.end(), 0);
                epoch = 1;
            }
            candidates.clear();
            visited.clear();
        }

        bool has_distance(std::size_t id) const { return distance_epochs[id] == epoch; }
        bool was_visited(std::size_t id) const { return visited_epochs[id] == epoch; }
    };

    static float distance_(float const* a, float const* b, std::size_t dimensions) {
        float result = 0;
        for (std::size_t d = 0; d != dimensions; ++d) {
            float delta = a[d] - b[d];
            result += delta * delta;
        }
        return result;
    }

    static void greedy_search_(std::vector<float> const& data,
                               std::vector<std::vector<std::size_t>> const& graph,
                               std::size_t dimensions, std::size_t start, float const* query,
                               std::size_t expansion, search_workspace_t& workspace) {
        workspace.start();
        std::size_t count = graph.size();
        if (!count)
            return;
        expansion = (std::max)(std::size_t{1}, (std::min)(expansion, count));
        workspace.candidates.push_back(start);
        workspace.distances[start] = distance_(query, data.data() + start * dimensions, dimensions);
        workspace.distance_epochs[start] = workspace.epoch;

        while (true) {
            std::size_t next = count;
            double best = (std::numeric_limits<double>::max)();
            for (std::size_t id : workspace.candidates)
                if (!workspace.was_visited(id) && workspace.distances[id] < best) {
                    next = id;
                    best = workspace.distances[id];
                }
            if (next == count)
                break;
            workspace.visited_epochs[next] = workspace.epoch;
            workspace.visited.push_back(next);
            for (std::size_t neighbor : graph[next]) {
                if (!workspace.has_distance(neighbor)) {
                    workspace.distances[neighbor] = distance_(query, data.data() + neighbor * dimensions, dimensions);
                    workspace.distance_epochs[neighbor] = workspace.epoch;
                    workspace.candidates.push_back(neighbor);
                }
            }
            std::sort(workspace.candidates.begin(), workspace.candidates.end(), [&](std::size_t a, std::size_t b) {
                return workspace.distances[a] < workspace.distances[b] ||
                       (workspace.distances[a] == workspace.distances[b] && a < b);
            });
            if (workspace.candidates.size() > expansion)
                workspace.candidates.resize(expansion);
        }
    }

    static void robust_prune_(std::vector<float> const& data, std::size_t dimensions,
                              std::size_t point, std::vector<std::size_t> const& proposed,
                              double cosine_threshold, std::size_t degree,
                              std::vector<std::vector<std::size_t>>& graph,
                              search_workspace_t& workspace) {
        std::vector<std::size_t>& old = graph[point];
        std::vector<std::size_t>& candidates = workspace.prune_candidates;
        candidates.clear();
        candidates.insert(candidates.end(), proposed.begin(), proposed.end());
        if (&proposed != &old)
            candidates.insert(candidates.end(), old.begin(), old.end());
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        candidates.erase(std::remove(candidates.begin(), candidates.end(), point), candidates.end());

        float const* origin = data.data() + point * dimensions;
        std::vector<std::pair<float, std::size_t>>& ranked = workspace.ranked_candidates;
        ranked.clear();
        ranked.reserve(candidates.size());
        for (std::size_t candidate : candidates)
            ranked.push_back(std::make_pair(
                distance_(origin, data.data() + candidate * dimensions, dimensions), candidate));
        std::sort(ranked.begin(), ranked.end(), [](std::pair<float, std::size_t> const& a,
                                                   std::pair<float, std::size_t> const& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });

        old.clear();
        std::size_t current = 0;
        while (current < ranked.size() && old.size() < degree) {
            std::size_t selected = ranked[current++].second;
            old.push_back(selected);
            float const* selected_vector = data.data() + selected * dimensions;
            double selected_radius_squared = ranked[current - 1].first;
            double selected_radius = std::sqrt((std::max)(0.0, selected_radius_squared));
            std::size_t retained = current;
            for (std::size_t i = current; i != ranked.size(); ++i) {
                std::pair<float, std::size_t> const& candidate = ranked[i];
                double candidate_radius_squared = candidate.first;
                double candidate_radius = std::sqrt((std::max)(0.0, candidate_radius_squared));

                // The cone angle is undefined if either ray has zero length.
                // Keep that candidate rather than dividing by zero or pruning it accidentally.
                bool prune = false;
                if (selected_radius > 0.0 && candidate_radius > 0.0) {
                    double between_squared = distance_(selected_vector,
                                                       data.data() + candidate.second * dimensions, dimensions);
                    double cosine = (selected_radius_squared + candidate_radius_squared - between_squared) /
                                    (2.0 * selected_radius * candidate_radius);
                    cosine = (std::max)(-1.0, (std::min)(1.0, cosine));
                    prune = cosine > cosine_threshold;
                }
                if (!prune)
                    ranked[retained++] = candidate;
            }
            ranked.resize(retained);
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
