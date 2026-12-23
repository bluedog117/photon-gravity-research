#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lattice {
using U = uint64_t;
using Z = std::complex<double>;
struct State {
  std::array<U, 12> v{};
  bool operator==(const State &b) const { return v == b.v; }
  bool operator<(const State &b) const { return v < b.v; }
};
struct Hash {
  size_t operator()(const State &s) const noexcept {
    U h = 0x4b33a62ed7d580b5ULL;
    for (U w : s.v) {
      h = (h ^ w) * 0x9E3779B185EBCA87ULL;
      h ^= h >> 31;
    }
    return h;
  }
};
inline State add(const State &a, const State &b) {
  State s;
  for (int i = 0; i < 12; i += 2) {
    U x = a.v[i], y = a.v[i + 1], u = b.v[i], v = b.v[i + 1], p = ~(x | y),
      q = ~(u | v);
    s.v[i] = (p & u) | (q & x) | (y & v);
    s.v[i + 1] = (p & v) | (q & y) | (x & u);
  }
  return s;
}
inline State neg(State a) {
  for (int i = 0; i < 12; i += 2)
    std::swap(a.v[i], a.v[i + 1]);
  return a;
}
inline int pc(U x) { return __builtin_popcountll(x); }
struct Hop {
  State s;
  int c;
};
template <class T> void put(std::ostream &f, const T &v) {
  f.write(reinterpret_cast<const char *>(&v), sizeof(T));
}
template <class T> std::vector<T> readbin(const std::filesystem::path &f) {
  const auto bytes = std::filesystem::file_size(f);
  if (bytes % sizeof(T))
    throw std::runtime_error("binary layout");
  std::vector<T> v(bytes / sizeof(T));
  std::ifstream in(f, std::ios::binary);
  in.read(reinterpret_cast<char *>(v.data()), bytes);
  if (!in)
    throw std::runtime_error("file read");
  return v;
}
struct Lattice {
  int L, V, constant;
  U masks[3][4]{};
  std::vector<Hop> h;
  std::vector<State> q, curves;
  int sum_t[64][64]{}, minus_t[64]{};
  struct Move {
    U mask;
    int lo, hi;
  };
  Move moves[64][3]{};
  explicit Lattice(const std::string &filename) {
    std::ifstream f(filename);
    int nt, nq;
    f >> L >> nt >> nq >> constant;
    if ((L != 2 && L != 4) || nt != 20 * L * L * L || nq != 3 * L * L * L)
      throw std::runtime_error("model header");
    V = L * L * L;
    auto read = [&]() {
      State v;
      for (auto &x : v.v)
        f >> x;
      return v;
    };
    for (int i = 0; i < nt; i++) {
      int c;
      f >> c;
      h.push_back({read(), c});
    }
    for (int i = 0; i < nq; i++)
      q.push_back(read());
    for (int i = 0; i < 6; i++)
      curves.push_back(read());
    if (!f)
      throw std::runtime_error("model body");
    for (int i = 0; i < V; i++)
      for (int j = 0; j < V; j++) {
        auto a = xyz(i), b = xyz(j);
        sum_t[i][j] = site(a[0] + b[0], a[1] + b[1], a[2] + b[2]);
        if (!sum_t[i][j])
          minus_t[i] = j;
      }
    for (int i = 0; i < V; i++) {
      auto a = xyz(i);
      for (int k = 0; k < 3; k++)
        for (int d = 1; d < L; d++)
          if (a[k] < L - d)
            masks[k][d] |= U(1) << i;
    }
    for (int t = 0; t < V; t++) {
      auto a = xyz(t);
      int stride = 1;
      for (int k = 0; k < 3; k++, stride *= L) {
        int d = a[k];
        moves[t][k] = {d ? masks[k][d] : ~U(0), d * stride,
                       d ? (L - d) * stride : 0};
      }
    }
  }
  std::array<int, 3> xyz(int i) const {
    return {i % L, (i / L) % L, i / (L * L)};
  }
  int site(int x, int y, int z) const {
    return (x & (L - 1)) + L * ((y & (L - 1)) + L * (z & (L - 1)));
  }
  U translate_plane(U x, int t) const {
    for (auto m : moves[t])
      x = ((x & m.mask) << m.lo) | ((x & ~m.mask) >> m.hi);
    return x;
  }
  State translate(State s, int t) const {
    for (auto &w : s.v)
      w = translate_plane(w, t);
    return s;
  }
  int charge(const State &s, const State &f) const {
    int n = 0;
    for (int j = 0; j < 12; j += 2) {
      n += pc((s.v[j] & f.v[j]) | (s.v[j + 1] & f.v[j + 1]));
      n -= pc((s.v[j] & f.v[j + 1]) | (s.v[j + 1] & f.v[j]));
    }
    return (n % 3 + 3) % 3;
  }
  int diag16(const State &s) const {
    int a = 0, b = 0, qq = 0;
    for (auto &f : q)
      qq += (charge(s, f) != 0);
    for (int j = 0; j < 6; j++) {
      int n = pc(s.v[2 * j] | s.v[2 * j + 1]);
      if (j < 3)
        a += n;
      else
        b += n;
    }
    U tr = 0;
    for (int i = 0; i < V; i++) {
      int v = 0;
      for (int j = 0; j < 6; j++)
        v += (1 + (j % 2)) * ((s.v[j] >> i) & 1);
      if (v % 3)
        tr |= U(1) << i;
    }
    return constant + 72 * (qq + a) + 144 * b - 36 * pc(tr);
  }
};
// A negative lookup excludes an entire three-step translation orbit.  All
// occurrences of the least-populated nonempty digit plane are anchored at the
// origin when inserting. Looking up just one is therefore sufficient. A hash
// collision can only cause an extra exact search in distance.cpp.
struct ThreeStepFilter {
  static constexpr size_t words = size_t(1) << 21;
  std::vector<U> flags;
  ThreeStepFilter() : flags(words, 0) {}
  U anchors(const State &s) const {
    int best = 65;
    U mask = 0;
    for (auto w : s.v) {
      int count = pc(w);
      if (count && count < best) {
        mask = w;
        best = count;
        if (best == 1)
          break;
      }
    }
    return mask ? mask : 1;
  }
  static size_t first(U h) { return h & (words * 64 - 1); }
  static size_t second(U h) { return (h >> 32) & (words * 64 - 1); }
  void insert(const Lattice &l, const State &s) {
    for (U m = anchors(s); m; m &= m - 1) {
      U h = Hash{}(l.translate(s, l.minus_t[__builtin_ctzll(m)]));
      for (size_t a : {first(h), second(h)})
        flags[a / 64] |= U(1) << (a % 64);
    }
  }
  bool possible(const Lattice &l, const State &s) const {
    U h = Hash{}(l.translate(s, l.minus_t[__builtin_ctzll(anchors(s))]));
    for (size_t a : {first(h), second(h)})
      if (!(flags[a / 64] & (U(1) << (a % 64))))
        return false;
    return true;
  }
};
} // namespace lattice
