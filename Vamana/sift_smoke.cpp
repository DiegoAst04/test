#define main original_main
#include "main.cpp"
#undef main

#include <fstream>
#include <cstdint>
#include <algorithm>

static vector<Point> readFvecs(const string& path, int limit) {
  ifstream in(path, ios::binary);
  vector<Point> points;
  while (in && static_cast<int>(points.size()) < limit) {
    int32_t dim = 0;
    in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!in || dim <= 0) break;
    Point point;
    point.coords.resize(dim);
    in.read(reinterpret_cast<char*>(point.coords.data()), dim * sizeof(float));
    if (!in) break;
    points.push_back(point);
  }
  return points;
}

int main() {
  vector<Point> points = readFvecs("sift/sift_learn.fvecs", 1500);
  vector<Point> queries = readFvecs("sift/sift_query.fvecs", 100);
  if (points.size() < 100 || queries.empty()) {
    cerr << "Could not read the SIFT fvecs files\n";
    return 1;
  }

  const int k = 10, L = 64, R = 32;
  vector<vector<int>> graph(points.size());
  for (int p = 0; p < static_cast<int>(points.size()); ++p) {
    vector<pair<double, int>> nearest;
    nearest.reserve(points.size() - 1);
    for (int q = 0; q < static_cast<int>(points.size()); ++q) {
      if (p != q) nearest.push_back({euclideanDistance(points[p], points[q]), q});
    }
    sort(nearest.begin(), nearest.end());
    vector<int> candidates;
    for (int j = 0; j < 64; ++j) candidates.push_back(nearest[j].second);
    robustPrune(p, candidates, 1.2, R, points, graph);
    if (static_cast<int>(graph[p].size()) > R) {
      cerr << "robustPrune exceeded R\n";
      return 2;
    }
  }

  long long hits = 0;
  long long total = 0;
  long long visits = 0;
  for (Point& query : queries) {
    vector<pair<double, int>> exact;
    for (int p = 0; p < static_cast<int>(points.size()); ++p)
      exact.push_back({euclideanDistance(points[p], query), p});
    sort(exact.begin(), exact.end());
    auto result = greedySearch(0, query, k, L, points, graph);
    visits += result.second.size();
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        if (result.first[i] == exact[j].second) { ++hits; break; }
    total += k;
  }
  cout << "points=" << points.size() << " queries=" << queries.size()
       << " recall@" << k << "=" << (100.0 * hits / total) << "%"
       << " avg_visited=" << (1.0 * visits / queries.size()) << '\n';
}