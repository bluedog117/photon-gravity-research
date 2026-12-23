// Verify separation or enumerate the short differences between translated probe
// centers.
#include "lattice.hpp"
using namespace lattice;
struct Decoder {
  const Lattice &l;
  std::unordered_set<State, Hash> two, one;
  std::vector<std::vector<int>> by_bit;
  std::vector<std::array<U, 6>> sharing;
  const ThreeStepFilter *filter = nullptr;
  Decoder(const Lattice &lat) : l(lat), by_bit(6 * l.V), sharing(6 * l.V) {
    two.reserve(l.h.size() * l.h.size() / 2 + 1);
    one.insert(State{});
    two.insert(State{});
    for (int i = 0; i < int(l.h.size()); i++) {
      auto &x = l.h[i].s;
      one.insert(x);
      two.insert(x);
      for (int c = 0; c < 6; c++) {
        U nz = x.v[2 * c] | x.v[2 * c + 1];
        while (nz) {
          int j = __builtin_ctzll(nz);
          by_bit[c * l.V + j].push_back(i);
          nz &= nz - 1;
        }
      }
      for (int j = 0; j < i; j++)
        two.insert(add(x, l.h[j].s));
    }
    for (size_t bit = 0; bit < sharing.size(); bit++)
      for (int i : by_bit[bit])
        for (int c = 0; c < 6; c++)
          sharing[bit][c] |= l.h[i].s.v[2 * c] | l.h[i].s.v[2 * c + 1];
  }
  void shortest_words(const State &target, int depth, std::vector<int> &word,
                      std::set<std::vector<int>> &solutions) const {
    if (depth == 0) {
      if (target == State{}) {
        auto sorted = word;
        std::sort(sorted.begin(), sorted.end());
        solutions.insert(sorted);
      }
      return;
    }
    int pivot = -1;
    for (int c = 0; c < 6 && pivot < 0; c++) {
      U nz = target.v[2 * c] | target.v[2 * c + 1];
      if (nz)
        pivot = c * l.V + __builtin_ctzll(nz);
    }
    if (pivot < 0)
      return;
    for (int i : by_bit[pivot]) {
      State left = add(target, neg(l.h[i].s));
      if (!reaches(left, depth - 1))
        continue;
      word.push_back(i);
      shortest_words(left, depth - 1, word, solutions);
      word.pop_back();
    }
  }
  bool reaches(const State &target, int depth) const {
    if (depth == 0)
      return target == State{};
    if (depth == 1)
      return one.count(target);
    if (depth == 2)
      return two.count(target);
    if (depth == 3 && filter && !filter->possible(l, target))
      return false;
    int pivot = -1;
    size_t best = l.h.size() + 1;
    for (int c = 0; c < 6; c++) {
      U nz = target.v[2 * c] | target.v[2 * c + 1];
      if (!nz)
        continue;
      int j = c * l.V + __builtin_ctzll(nz);
      if (by_bit[j].size() < best) {
        best = by_bit[j].size();
        pivot = j;
      }
    }
    if (pivot < 0)
      return true;
    // Each pair of digits retained by this greedy packing requires distinct
    // hops.
    std::array<U, 6> needed{};
    for (int c = 0; c < 6; c++)
      needed[c] = target.v[2 * c] | target.v[2 * c + 1];
    int required = 0;
    for (int c = 0; c < 6; c++)
      while (needed[c]) {
        const auto &influenced = sharing[c * l.V + __builtin_ctzll(needed[c])];
        if (++required > depth)
          return false;
        for (int j = c; j < 6; j++)
          needed[j] &= ~influenced[j];
      }
    for (int h : by_bit[pivot])
      if (reaches(add(target, l.h[h].s), depth - 1))
        return true;
    return false;
  }
};
int main(int argc, char **argv) {
  try {
    if (argc != 5 && argc != 6)
      throw std::runtime_error(
          "model.dat max_distance out cubic.perms [a3filter.bin]");
    Lattice l(argv[1]);
    Decoder d(l);
    ThreeStepFilter filter;
    if (argc == 6) {
      filter.flags = readbin<U>(argv[5]);
      if (filter.flags.size() != filter.words)
        throw std::runtime_error("filter size");
      d.filter = &filter;
    }
    int cap = std::stoi(argv[2]);
    std::ofstream f(argv[3]);
    std::ifstream pf(argv[4]);
    int ng;
    pf >> ng;
    std::vector<std::vector<int>> perms(ng, std::vector<int>(6 * l.V));
    for (auto &p : perms)
      for (auto &a : p)
        pf >> a;
    if (!pf || ng != 48)
      throw std::runtime_error("cubic group");
    auto permute = [&](const State &s, const std::vector<int> &p) {
      State out{};
      for (int c = 0; c < 6; c++)
        for (int k = 0; k < 2; k++) {
          for (U w = s.v[2 * c + k]; w; w &= w - 1) {
            int j = p[c * l.V + __builtin_ctzll(w)];
            out.v[2 * (j / l.V) + k] |= U(1) << (j % l.V);
          }
        }
      return out;
    };
    std::map<State, int> cache;
    std::array<int, 3> comp = {0, 1, 3};
    for (int a : comp)
      for (int b : comp) {
        if ((a == 3) != (b == 3))
          continue;
        for (int sign : {1, -1})
          for (int t = 0; t < l.V; t++) {
            State y = l.translate(l.curves[b], t);
            if (sign == 1)
              y = neg(y);
            State delta = add(l.curves[a], y), key = delta;
            for (auto &perm : perms) {
              State y2 = permute(delta, perm);
              for (int i = 0; i < l.V; i++) {
                auto v = l.translate(y2, i);
                key = std::min(key, std::min(v, neg(v)));
              }
            }
            auto p = cache.find(key);
            int n = 0;
            if (p == cache.end()) {
              while (n <= cap && !d.reaches(key, n))
                n++;
              cache[key] = n;
            } else
              n = p->second;
            f << a << " " << b << " " << sign << " " << t << " " << n << "\n";
            if (n <= cap && n)
              std::cerr << "near " << a << " " << b << " " << sign << " " << t
                        << " " << n << "\n";
          }
      }
    if (l.L == 4 && cap >= 6) {
      std::set<std::vector<int>> words;
      std::vector<int> prefix;
      if (d.reaches(l.curves[3], 5) || !d.reaches(l.curves[3], 6))
        throw std::runtime_error("cross seed distance");
      d.shortest_words(l.curves[3], 6, prefix, words);
      std::ofstream wf(std::string(argv[3]) + ".words");
      for (auto &w : words) {
        if (w.size() != 6)
          throw std::runtime_error("word length");
        State v{};
        for (int i : w) {
          v = add(v, l.h[i].s);
          wf << i << " ";
        }
        if (!(v == l.curves[3]))
          throw std::runtime_error("wrong word");
        wf << "\n";
      }
      wf.close();
      if (!wf)
        throw std::runtime_error("word output");
      std::cerr << "six-hop words " << words.size() << "\n";
      if (cap >= 7) {
        std::ofstream sf(std::string(argv[3]) + ".seeds");
        for (int a : comp) {
          int depth = a == 3 ? 6 : 7;
          std::set<std::vector<int>> found;
          d.shortest_words(l.curves[a], depth, prefix, found);
          if (found.empty())
            throw std::runtime_error("seed word missing");
          for (const auto &w : found) {
            State sum{};
            sf << a;
            for (int i : w) {
              sum = add(sum, l.h[i].s);
              sf << " " << i;
            }
            if (!(sum == l.curves[a]))
              throw std::runtime_error("wrong seed word");
            sf << "\n";
          }
        }
        sf.close();
        if (!sf)
          throw std::runtime_error("seed word output");
      }
    }
    std::cerr << "A2 " << d.two.size() << " distance targets " << cache.size()
              << "\n";
    f.close();
    if (!f)
      throw std::runtime_error("output");
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
