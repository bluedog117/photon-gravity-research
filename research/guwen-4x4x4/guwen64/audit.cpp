// An independent route to N, A and B_in. Read raw two-step rows and the
// symmetry-reduced extension, bypassing the full-action orbit lists.
#include "common.hpp"

struct Element {
  int row, col, c;
};

void check(const Path& root, const Path& stage, int channel, const std::string& name) {
  const auto& tag = tags[channel];
  auto old = readbin<int>(root / "s4" / (tag + ".labels"));
  auto shell = readbin<int>(stage / (tag + ".counts"));
  auto diag = readbin<int>(stage / (tag + ".diag"));
  auto w = readbin<I>(stage / (name + ".iw"));
  int core = *std::max_element(old.begin(), old.end()) + 1;
  require(old.size() == raw2 && w.size() == core + shell.size(), "basis size");
  std::vector<int> mult(core);
  for (int i : old) mult[i]++;
  mult.insert(mult.end(), shell.begin(), shell.end());
  std::vector<Wide> sum(w.size());
  auto initial = readbin<std::array<int,3>>(root / "s4/diag.bin");
  for (int i = 0; i < raw2; i++)
    sum[old[i]] += Wide(initial[i][channel]) * w[old[i]];
  for (auto e : readbin<Element>(root / "s4/T.bin"))
    sum[old[e.row]] += Wide(e.c) * w[old[e.col]];

  auto entries = readbin<Element>(stage / (tag + ".coo"));
  std::vector<int> first(shell.size() + 1);
  for (auto e : entries) first.at(e.row+1)++;
  std::partial_sum(first.begin(), first.end(), first.begin());
  for (int r = 0; r < int(shell.size()); r++) {
    int i = r + core;
    sum[i] += Wide(mult[i]) * diag[r] * w[i];
    for (int t = first[r]; t < first[r+1]; t++) {
      auto e = entries[t];
      require(e.row == r, "row ordering");
      int j = e.col;
      sum[i] += Wide(mult[i]) * e.c * w[j];
      if (j < core) {
        sum[j] += Wide(mult[i]) * e.c * w[i];
        continue;
      }
      // Parallel edges may carry different signs. Test the full weighted
      // coefficient per pair instead of assuming that each row is unique.
      int forward = 0, reverse = 0;
      for (int p = first[r]; p < first[r+1]; p++)
        if (entries[p].col == j) forward += entries[p].c;
      for (int p = first[j-core]; p < first[j-core+1]; p++)
        if (entries[p].col == i) reverse += entries[p].c;
      require(mult[i] * forward == mult[j] * reverse, "weighted Hermiticity");
    }
  }
  Wide norm = 0, energy = 0, second = 0;
  for (size_t i = 0; i < w.size(); i++) {
    require(mult[i] > 0 && sum[i] % mult[i] == 0, "orbit average");
    norm += Wide(mult[i]) * w[i] * w[i];
    energy += sum[i] * w[i];
    second += (sum[i] / mult[i]) * sum[i];
  }
  std::ifstream file(stage / (name + ".moments"));
  std::string n, a, b;
  file >> n >> a >> b;
  require(decimal(norm) == n && decimal(energy) == a && decimal(second) == b,
          "integer moments from raw action and quotient disagree");
  std::cout << name << " " << w.size() << " " << entries.size() << " matched\n";
}

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  Path root = argv[1], stage = argv[2];
  for (int k = 0; k < 3; k++) check(root, stage, k, tags[k]);
  if (fs::exists(stage / "cross_damped.moments")) check(root, stage, 2, "cross_damped");
}
