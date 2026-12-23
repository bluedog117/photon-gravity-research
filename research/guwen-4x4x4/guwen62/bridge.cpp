// Compress 16H and (16H)^2 on a frozen polarized trial and added translation
// orbits. Squaring *after* projection would miss the exterior residual.
#include "lattice.hpp"
using namespace lattice;
using Wide = __int128_t;
struct Pair {
  Wide a = 0, b = 0;
  Pair &operator+=(const Pair &rhs) {
    a += rhs.a;
    b += rhs.b;
    return *this;
  }
};
struct Harmonic {
  Pair real, imag;
  void accumulate(Pair x, int phase, int sign) {
    if (phase & 2)
      sign = -sign;
    (phase & 1 ? imag : real) += Pair{x.a * sign, x.b * sign};
  }
};
struct Kernel {
  const Lattice &l;
  const ThreeStepFilter &filter;
  std::unordered_map<State, int, Hash> ix;
  std::vector<int> t, t2;
  std::vector<std::vector<int>> incident;
  Kernel(const Lattice &lat, const ThreeStepFilter &sieve,
         const std::filesystem::path &dir)
      : l(lat), filter(sieve), incident(l.V * 6) {
    auto raw = readbin<State>(dir / "raw.bin");
    ix.reserve(raw.size());
    for (int i = 0; i < int(raw.size()); i++)
      ix.emplace(raw[i], i);
    t.resize(raw.size());
    t2.resize(raw.size());
    for (int i = 0; i < int(l.h.size()); i++) {
      auto &h = l.h[i];
      t[ix.at(h.s)] = h.c;
      for (auto &j : l.h)
        t2[ix.at(add(h.s, j.s))] += h.c * j.c;
      for (int c = 0; c < 6; c++)
        for (U m = h.s.v[2 * c] | h.s.v[2 * c + 1]; m; m &= m - 1)
          incident[c * l.V + __builtin_ctzll(m)].push_back(i);
    }
  }
  // A nonzero digit of z must be supplied by some hop in any realizing word.
  bool near(const State &z, int depth) const {
    if (depth == 2)
      return ix.count(z);
    if (depth == 3 && !filter.possible(l, z))
      return false;
    for (int c = 0; c < 6; c++) {
      U m = z.v[2 * c] | z.v[2 * c + 1];
      if (!m)
        continue;
      for (int i : incident[c * l.V + __builtin_ctzll(m)])
        if (near(add(z, l.h[i].s), depth - 1))
          return true;
      return false;
    }
    return true;
  }
  // x is the physical configuration in the local frame of the signed center.
  Pair action(const State &x, const State &center,
              const std::vector<int64_t> &w) const {
    State z = add(x, neg(center));
    if (ix.count(z))
      throw std::runtime_error("added orbit overlaps a two-step center");
    if (!near(z, 4))
      return {};
    Pair out;
    for (auto &h : l.h) {
      State y = add(z, h.s);
      if (!filter.possible(l, y))
        continue;
      auto it = ix.find(y);
      if (it != ix.end()) {
        Wide v = Wide(w[it->second]) * h.c;
        out.a += v;
        out.b += v * l.diag16(add(x, h.s));
      }
      for (auto &j : l.h) {
        auto q = ix.find(add(y, j.s));
        if (q != ix.end())
          out.b += Wide(h.c) * j.c * w[q->second];
      }
    }
    out.b += out.a * l.diag16(x);
    return out;
  }
  Pair matrix(const State &x, const State &y, int dx, int dy) const {
    auto p = ix.find(add(x, neg(y)));
    if (p == ix.end())
      return {};
    int j = p->second;
    bool same = x == y;
    return {t[j] + (same ? dx : 0),
            t2[j] + (dx + dy) * t[j] + (same ? Wide(dx) * dx : 0)};
  }
};
State swap_xy(const Lattice &l, const State &x) {
  const int comp[] = {1, 0, 2, 3, 5, 4};
  State y{};
  for (int c = 0; c < 6; c++)
    for (int b = 0; b < 2; b++)
      for (U m = x.v[2 * c + b]; m; m &= m - 1) {
        auto t = l.xyz(__builtin_ctzll(m));
        y.v[2 * comp[c] + b] |= U(1) << l.site(t[1], t[0], t[2]);
      }
  return y;
}
int64_t narrow(Wide x) {
  if (x > std::numeric_limits<int64_t>::max() ||
      x < std::numeric_limits<int64_t>::min())
    throw std::runtime_error("matrix output overflow");
  return int64_t(x);
}
int main(int argc, char **argv) {
  try {
    if (argc != 4)
      throw std::runtime_error("model.dat s4_dir filter.bin");
    Lattice l(argv[1]);
    std::filesystem::path dir(argv[2]);
    ThreeStepFilter filter;
    filter.flags = readbin<U>(argv[3]);
    if (filter.flags.size() != filter.words || l.L != 4)
      throw std::runtime_error("bridge layout");
    Kernel kernel(l, filter, dir);
    if (!(swap_xy(l, l.curves[0]) == l.curves[1]))
      throw std::runtime_error("plus rotation");
    for (std::string tag : {"plus", "cross"}) {
      auto basis = readbin<State>(dir / (tag + ".bridge"));
      auto w = readbin<int64_t>(dir / (tag + "2.selected.iw"));
      if (w.size() != kernel.ix.size())
        throw std::runtime_error("trial length");
      auto &center = l.curves[tag == "plus" ? 0 : 3];
      auto n = basis.size();
      std::vector<int> dg;
      for (auto &x : basis)
        dg.push_back(l.diag16(x));
      std::ofstream f(dir / (tag + ".entries"));
      for (size_t i = 0; i < n; i++) {
        std::vector<std::array<Harmonic, 2>> row(n + 1);
        for (int t = 0; t < l.V; t++) {
          auto r = l.xyz(t);
          auto push = [&](int j, Pair v, int sign) {
            for (int k = 0; k < 2; k++) {
              int phase =
                  (4 - ((2 * r[0] + 2 * r[1] + (2 - k) * r[2]) & 3)) & 3;
              row[j][k].accumulate(v, phase, sign);
            }
          };
          State translated = l.translate(basis[i], l.minus_t[t]);
          for (int sign : {1, -1}) {
            auto x = sign == 1 ? translated : neg(translated);
            push(0, kernel.action(x, center, w), sign);
            if (tag == "plus")
              push(0, kernel.action(swap_xy(l, x), center, w), -sign);
          }
          for (size_t j = 0; j < n; j++)
            push(j + 1, kernel.matrix(translated, basis[j], dg[i], dg[j]), 1);
        }
        for (size_t j = 0; j <= n; j++)
          for (int k = 0; k < 2; k++) {
            auto s = row[j][k];
            if (s.real.a || s.imag.a || s.real.b || s.imag.b)
              f << k << " " << i + 1 << " " << j << " " << narrow(s.real.a)
                << " " << narrow(s.imag.a) << " " << narrow(s.real.b) << " "
                << narrow(s.imag.b) << "\n";
          }
      }
      f.close();
      if (!f)
        throw std::runtime_error("bridge output");
      std::cerr << tag << " added orbits " << n << "\n";
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
