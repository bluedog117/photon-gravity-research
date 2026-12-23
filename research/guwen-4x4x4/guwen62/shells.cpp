// Build all relative two-hop configurations, and all rows of their untruncated
// one-hop H action. Each row type is stored once up to translation.
#include "lattice.hpp"
using namespace lattice;
using Mask = U;
struct Minimum {
  State key;
  Mask to_rep;
};
struct Symmetry {
  const Lattice &l;
  Mask full;
  std::unordered_map<U, Mask> best_plane;
  std::unordered_map<Mask, Mask> choices;
  explicit Symmetry(const Lattice &lat)
      : l(lat), full(lat.V == 64 ? ~U(0) : (U(1) << lat.V) - 1) {
    best_plane.reserve(200000);
  }
  Mask minima(U v, Mask subset) {
    if (!v)
      return subset;
    if (subset == full) {
      auto a = best_plane.find(v);
      if (a != best_plane.end())
        return a->second;
    }
    U best = ~U(0), tied = 0;
    for (U a = subset; a; a &= a - 1) {
      int t = __builtin_ctzll(a);
      U w = l.translate_plane(v, t);
      if (w < best) {
        best = w;
        tied = 0;
      }
      if (w == best)
        tied |= U(1) << t;
    }
    if (subset == full && best_plane.size() < 1500000)
      best_plane.emplace(v, tied);
    return tied;
  }
  Minimum canonical(const State &s) {
    Mask a = full;
    for (U w : s.v) {
      if ((a & (a - 1)) == 0)
        break;
      a = minima(w, a);
    }
    return {l.translate(s, __builtin_ctzll(a)), a};
  }
  Mask orbit_shifts(Mask stabilizer) {
    auto it = choices.find(stabilizer);
    if (it != choices.end())
      return it->second;
    Mask todo = full, keep = 0;
    while (todo) {
      int t = __builtin_ctzll(todo);
      keep |= U(1) << t;
      for (U b = stabilizer; b; b &= b - 1)
        todo &= ~(U(1) << l.sum_t[t][__builtin_ctzll(b)]);
    }
    return choices[stabilizer] = keep;
  }
  Mask shifts_from_minima(Mask to_rep) {
    int t = __builtin_ctzll(to_rep);
    Mask stab = 0;
    for (U a = to_rep; a; a &= a - 1)
      stab |= U(1) << l.sum_t[l.minus_t[t]][__builtin_ctzll(a)];
    return orbit_shifts(stab);
  }
};
struct Parent {
  int32_t pad, c;
};
struct Contribution {
  int32_t target;
  Parent parent;
};
void make(const Lattice &l, const std::filesystem::path &out) {
  Symmetry sym(l);
  std::map<State, int> levels;
  levels[State{}] = 0;
  for (auto &h : l.h) {
    auto m = sym.canonical(h.s);
    levels.emplace(m.key, 1);
  }
  std::vector<State> first;
  for (auto &p : levels)
    first.push_back(p.first);
  for (const State &s : first)
    for (auto &h : l.h)
      levels.emplace(sym.canonical(add(s, h.s)).key, 2);
  std::vector<State> basis;
  int first_raw = 0;
  std::vector<int32_t> sites;
  for (int level = 0; level <= 2; level++)
    for (auto &p : levels)
      if (p.second == level)
        basis.push_back(p.first);
  std::unordered_map<State, int, Hash> targets;
  targets.reserve(l.L == 4 ? 5600000 : 100000);
  std::vector<Mask> reps;
  std::vector<State> raw;
  std::vector<int32_t> images;
  images.reserve(basis.size() * l.V);
  std::vector<std::array<int32_t, 3>> diagonal;
  diagonal.reserve(basis.size() * l.V);
  for (size_t j = 0; j < basis.size(); j++) {
    const auto &x = basis[j];
    targets.emplace(x, j);
    Mask choose = sym.shifts_from_minima(sym.canonical(x).to_rep);
    reps.push_back(choose);
    std::map<State, int> seen;
    int q0 = 0;
    for (auto &q : l.q)
      q0 += l.charge(x, q) != 0;
    for (int t = 0; t < l.V; t++) {
      State u = l.translate(x, t);
      auto p = seen.emplace(u, int(raw.size()));
      if (p.second) {
        if (!(choose & (U(1) << t)))
          throw std::runtime_error("orbit ordering");
        raw.push_back(u);
        sites.push_back(j);
        std::array<int32_t, 3> d{};
        for (int k = 0; k < 3; k++) {
          State y = k ? add(u, l.curves[k == 1 ? 0 : 3]) : u;
          int a = 0, b = 0;
          for (int c = 0; c < 6; c++) {
            int n = pc(y.v[2 * c] | y.v[2 * c + 1]);
            if (c < 3)
              a += n;
            else
              b += n;
          }
          State yy{}, zz{};
          yy.v[0] = y.v[2];
          yy.v[1] = y.v[3];
          zz.v[0] = y.v[4];
          zz.v[1] = y.v[5];
          auto tr = add(add(y, yy), zz);
          d[k] =
              l.constant + 72 * (a + q0) + 144 * b - 36 * pc(tr.v[0] | tr.v[1]);
          if ((raw.size() % 65537 == 1 || raw.size() < 5) &&
              d[k] != l.diag16(y))
            throw std::runtime_error("diagonal mismatch");
        }
        diagonal.push_back(d);
      }
      images.push_back(p.first->second);
    }
    if (j < first.size())
      first_raw = raw.size();
  }
  std::cerr << "A1 raw " << first_raw << " A2 raw " << raw.size() << " orbits "
            << basis.size() << std::endl;
  std::vector<Contribution> edges;
  edges.reserve(basis.size() * l.h.size());
  for (size_t o = 0; o < basis.size(); o++) {
    for (auto &h : l.h) {
      Minimum m = sym.canonical(add(basis[o], h.s));
      auto p = targets.emplace(m.key, int(targets.size()));
      if (p.second)
        reps.push_back(sym.shifts_from_minima(m.to_rep));
      for (U a = m.to_rep & reps[o]; a; a &= a - 1) {
        int t = __builtin_ctzll(a);
        edges.push_back({p.first->second, {int32_t(o * l.V + t), h.c}});
      }
    }
  }
  // Bucket by output representative. Every incoming raw hop is then explicit.
  std::vector<int32_t> ptr(targets.size() + 1);
  for (auto e : edges)
    ptr[e.target + 1]++;
  for (size_t i = 1; i < ptr.size(); i++)
    ptr[i] += ptr[i - 1];
  std::vector<int32_t> next = ptr;
  std::vector<Parent> rows(edges.size());
  for (auto e : edges)
    rows[next[e.target]++] = e.parent;
  std::ofstream sample(out / "samples.bin", std::ios::binary);
  for (auto const &kv : targets)
    if (kv.second % 7919 == 0 || kv.second < 4 ||
        kv.second == int(basis.size())) {
      put(sample, int32_t(kv.second));
      put(sample, kv.first);
    }
  sample.close();
  if (!sample)
    throw std::runtime_error("samples");
  size_t count = targets.size();
  if (l.L == 4) {
    ThreeStepFilter filter;
    for (const auto &item : targets)
      filter.insert(l, item.first);
    std::ofstream file(out / "a3filter.bin", std::ios::binary);
    file.write(reinterpret_cast<const char *>(filter.flags.data()),
               filter.flags.size() * sizeof(U));
    file.close();
    if (!file)
      throw std::runtime_error("three-step filter");
  }
  targets.clear();
  edges.clear();
  auto write = [&](const char *name, const auto &v) {
    std::ofstream f(out / name, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), sizeof(v[0]) * v.size());
    f.close();
    if (!f)
      throw std::runtime_error(name);
  };
  write("raw.bin", raw);
  write("images.bin", images);
  write("orbit.bin", sites);
  write("diag.bin", diagonal);
  write("shifts.bin", reps);
  write("ptr.bin", ptr);
  write("parents.bin", rows);
  // Expand only inner edges for the eigensolver. No exterior matrix is
  // materialized.
  std::ofstream tab(out / "T.bin", std::ios::binary);
  size_t nnz = 0;
  for (size_t i = 0; i < basis.size(); i++)
    for (U a = reps[i]; a; a &= a - 1) {
      int g = __builtin_ctzll(a);
      int row = images[i * l.V + g];
      for (int j = ptr[i]; j < ptr[i + 1]; j++) {
        auto e = rows[j];
        int src = images[(e.pad / l.V) * l.V + l.sum_t[g][e.pad % l.V]];
        put(tab, int32_t(row));
        put(tab, int32_t(src));
        put(tab, e.c);
        nnz++;
      }
    }
  tab.close();
  if (!tab)
    throw std::runtime_error("sparse matrix");
  uint64_t exterior = 0;
  for (auto r : reps)
    exterior += pc(r);
  std::ofstream rec(out / "shells.json");
  rec << "{\"L\":" << l.L << ",\"A1\":" << first_raw
      << ",\"A1_orbits\":" << first.size() << ",\"A2\":" << raw.size()
      << ",\"A2_orbits\":" << basis.size() << ",\"A3\":" << exterior
      << ",\"A3_orbits\":" << count
      << ",\"full_action_orbit_edges\":" << rows.size()
      << ",\"raw_inner_hops\":" << nnz << "}\n";
  std::cerr << "A3 raw " << exterior << " A3 orbits " << count << " edges "
            << rows.size() << " A2 raw links " << nnz << std::endl;
}
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::runtime_error("model.dat work");
    std::filesystem::create_directories(argv[2]);
    Lattice l(argv[1]);
    make(l, argv[2]);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
