#include <iostream>
#include <vector>
#include <math.h>
#include <utility>
#include <bits/stdc++.h>
using namespace std;

struct Point {
  vector<float> coords;
};

double euclideanDistance(Point& x, Point& y) {
  float sum = 0;
  for (int i = 0; i < x.coords.size(); i++)
    sum += (x.coords[i] - y.coords[i])*(x.coords[i] - y.coords[i]);
  return sqrt(sum);
}

pair<vector<int>, vector<int>> greedySearch(
    int s, Point& xq, int k, int L,
    vector<Point>& points, vector<vector<int>>& graph) {
  // L is the search-list capacity; visited contains every node expanded.
  vector<int> candidates{s};
  vector<int> visited;

  while (true) {
    int next = -1;
    double bestDistance = INFINITY;
    for (int node : candidates) {
      bool wasVisited = false;
      for (int seen : visited) {
        if (seen == node) {
          wasVisited = true;
          break;
        }
      }
      if (!wasVisited) {
        double distance = euclideanDistance(points[node], xq);
        if (distance < bestDistance) {
          bestDistance = distance;
          next = node;
        }
      }
    }
    if (next == -1) break;

    for (int neighbor : graph[next]) {
      bool present = false;
      for (int candidate : candidates) {
        if (candidate == neighbor) {
          present = true;
          break;
        }
      }
      if (!present) candidates.push_back(neighbor);
    }
    visited.push_back(next);

    if (static_cast<int>(candidates.size()) > L) {
      // Keep the L candidates closest to the query.
      for (int i = 0; i < L; ++i) {
        for (int j = i + 1; j < static_cast<int>(candidates.size()); ++j) {
          if (euclideanDistance(points[candidates[j]], xq) <
              euclideanDistance(points[candidates[i]], xq)) {
            int temp = candidates[i];
            candidates[i] = candidates[j];
            candidates[j] = temp;
          }
        }
      }
      candidates.resize(L);
    }
  }

  // Order the retained candidates by distance and return the closest k,
  // together with the complete set of nodes visited during the search.
  for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
    for (int j = i + 1; j < static_cast<int>(candidates.size()); ++j) {
      if (euclideanDistance(points[candidates[j]], xq) <
          euclideanDistance(points[candidates[i]], xq)) {
        int temp = candidates[i];
        candidates[i] = candidates[j];
        candidates[j] = temp;
      }
    }
  }
  if (k < static_cast<int>(candidates.size())) candidates.resize(k);
  return {candidates, visited};
}

void robustPrune(int p, vector<int> V, double a, int R,
                 vector<Point>& points, vector<vector<int>>& graph) {
  // Form V union N_out(p), excluding p, without duplicate candidates.
  for (int neighbor : graph[p]) {
    if (neighbor == p) continue;
    bool present = false;
    for (int candidate : V) {
      if (candidate == neighbor) {
        present = true;
        break;
      }
    }
    if (!present) V.push_back(neighbor);
  }
  for (int i = 0; i < static_cast<int>(V.size());) {
    if (V[i] == p) V.erase(V.begin() + i);
    else ++i;
  }
  graph[p].clear();

  while (!V.empty() && static_cast<int>(graph[p].size()) < R) {
    int closest = 0;
    for (int i = 1; i < static_cast<int>(V.size()); ++i) {
      if (euclideanDistance(points[p], points[V[i]]) <
          euclideanDistance(points[p], points[V[closest]])) {
        closest = i;
      }
    }
    int selected = V[closest];
    graph[p].push_back(selected);
    V.erase(V.begin() + closest);

    for (int i = 0; i < static_cast<int>(V.size());) {
      if (a * euclideanDistance(points[selected], points[V[i]]) <=
          euclideanDistance(points[p], points[V[i]])) {
        V.erase(V.begin() + i);
      } else {
        ++i;
      }
    }
  }
}


int main() {
  
}
