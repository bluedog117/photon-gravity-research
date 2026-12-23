#include "lattice.hpp"
using namespace lattice;
struct DSU {
  std::vector<int> p;
  explicit DSU(int n) : p(n, -1) {}
  int find(int i) {
    int j = i;
    while (p[j] >= 0)
      j = p[j];
    while (i != j) {
      int n = p[i];
      p[i] = j;
      i = n;
    }
    return j;
  }
  void join(int i, int j) {
    i = find(i);
    j = find(j);
    if (i == j)
      return;
    if (p[i] > p[j])
      std::swap(i, j);
    p[i] += p[j];
    p[j] = i;
  }
};
int main(int argc, char **argv) {
  try {
    if (argc != 4)
      throw std::runtime_error("model.dat shells_dir perms_dir");
    Lattice l(argv[1]);
    std::filesystem::path d = argv[2], perms = argv[3];
    auto raw = readbin<State>(d / "raw.bin");
    auto orb = readbin<int32_t>(d / "orbit.bin");
    std::unordered_map<State, int, Hash> ix;
    ix.reserve(raw.size());
    for (int j = 0; j < int(raw.size()); j++)
      ix.emplace(raw[j], j);
    for (std::string tag : {"ground", "plus", "cross"}) {
      DSU u(raw.size());
      if (tag == "ground") {
        std::vector<int> prev(raw.size(), -1);
        for (int i = 0; i < int(raw.size()); i++) {
          int &j = prev[orb[i]];
          if (j >= 0)
            u.join(i, j);
          else
            j = i;
        }
      }
      std::ifstream src(perms / (tag + ".perms"));
      int n;
      src >> n;
      for (int a = 0; a < n; a++) {
        int sign;
        src >> sign;
        int to[6];
        U lut[6][8][256]{};
        for (int c = 0; c < 6; c++)
          for (int i = 0; i < l.V; i++) {
            int dest;
            src >> dest;
            if (i && to[c] != dest / l.V)
              throw std::runtime_error("component permutation");
            to[c] = dest / l.V;
            for (int b = 0; b < 256; b++)
              if ((b >> (i % 8)) & 1)
                lut[c][i / 8][b] |= U(1) << (dest % l.V);
          }
        for (int j = 0; j < int(raw.size()); j++) {
          State v;
          for (int c = 0; c < 6; c++)
            for (int s = 0; s < 2; s++) {
              U w = raw[j].v[2 * c + s], z = 0;
              for (int b = 0; w; b++, w >>= 8)
                z |= lut[c][b][w & 255];
              v.v[2 * to[c] + (sign == 1 ? s : 1 - s)] = z;
            }
          auto p = ix.find(v);
          if (p == ix.end())
            throw std::runtime_error("point closure");
          u.join(j, p->second);
        }
      }
      if (!src)
        throw std::runtime_error("reading generators");
      std::unordered_map<int, int> labels;
      std::ofstream out(d / (tag + ".labels"), std::ios::binary);
      for (int j = 0; j < int(raw.size()); j++) {
        auto it = labels.emplace(u.find(j), labels.size()).first;
        put(out, int32_t(it->second));
      }
      out.close();
      if (!out)
        throw std::runtime_error("labels output");
      std::cerr << tag << " point basis " << labels.size() << "\n";
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
