// Full residual of a real anchored state. For the antisymmetric cross probe,
// also subtract exactly the norm cross term between the + and - centers.
#include "lattice.hpp"
using namespace lattice;
using Wide = __int128_t;
std::string decimal(Wide x) {
  if (x < 0)
    return "-" + decimal(-x);
  std::string s;
  do {
    s.push_back(char('0' + int(x % 10)));
    x /= 10;
  } while (x);
  std::reverse(s.begin(), s.end());
  return s;
}
struct Parent {
  int32_t pad, c;
};
struct Sum {
  long double v = 0, correction = 0;
  void add(long double x) {
    auto y = x - correction, z = v + y;
    correction = (z - v) - y;
    v = z;
  }
};
struct Action {
  const Lattice &l;
  std::filesystem::path path;
  std::vector<State> raw;
  std::vector<int32_t> image, ptr;
  std::vector<U> shifts;
  std::vector<Parent> edges;
  std::vector<std::array<int32_t, 3>> diag;
  std::unordered_map<State, int, Hash> ix;
  Action(const Lattice &lattice, std::filesystem::path d)
      : l(lattice), path(d), raw(readbin<State>(d / "raw.bin")),
        image(readbin<int32_t>(d / "images.bin")),
        ptr(readbin<int32_t>(d / "ptr.bin")),
        shifts(readbin<U>(d / "shifts.bin")),
        edges(readbin<Parent>(d / "parents.bin")),
        diag(readbin<std::array<int32_t, 3>>(d / "diag.bin")) {
    ix.reserve(raw.size());
    for (int i = 0; i < int(raw.size()); i++)
      ix.emplace(raw[i], i);
    if (ptr.size() != shifts.size() + 1 || ptr.back() != int(edges.size()) ||
        diag.size() != raw.size())
      throw std::runtime_error("layout");
    uint64_t total = 0;
    for (size_t i = 0; i < shifts.size(); i++)
      total += uint64_t(pc(shifts[i])) * (ptr[i + 1] - ptr[i]);
    if (total != uint64_t(raw.size()) * l.h.size())
      throw std::runtime_error("full action count");
  }
  int source(Parent p, int g) const {
    return image[(p.pad / l.V) * l.V + l.sum_t[g][p.pad % l.V]];
  }
  size_t check_rows() const {
    std::ifstream sample(path / "samples.bin", std::ios::binary);
    int32_t i;
    State x;
    size_t n = 0;
    while (sample.read(reinterpret_cast<char *>(&i), sizeof(i))) {
      sample.read(reinterpret_cast<char *>(&x), sizeof(x));
      if (!sample)
        throw std::runtime_error("sample read");
      for (int g : {0, (int(i) * 17 + 13) % l.V}) {
        State y = l.translate(x, g);
        std::vector<std::pair<int, int>> actual, stored;
        for (auto &h : l.h) {
          auto it = ix.find(add(y, neg(h.s)));
          if (it != ix.end())
            actual.emplace_back(it->second, h.c);
        }
        for (int k = ptr[i]; k < ptr[i + 1]; k++)
          stored.emplace_back(source(edges[k], g), edges[k].c);
        std::sort(actual.begin(), actual.end());
        std::sort(stored.begin(), stored.end());
        if (actual != stored)
          throw std::runtime_error("raw pull and orbit edges disagree");
        n++;
      }
    }
    if (!sample.eof() || !n)
      throw std::runtime_error("samples missing");
    return n;
  }
  std::set<State> midpoints(const std::string &words) const {
    std::set<State> shared;
    std::ifstream f(words);
    int a[6];
    size_t nw = 0;
    while (f >> a[0]) {
      for (int i = 1; i < 6; i++)
        f >> a[i];
      if (!f)
        throw std::runtime_error("word file");
      for (int mask = 0; mask < 64; mask++)
        if (pc(mask) == 3) {
          State s{};
          for (int j = 0; j < 6; j++)
            if (mask & (1 << j))
              s = add(s, l.h.at(a[j]).s);
          shared.insert(s);
        }
      nw++;
    }
    if (!nw)
      throw std::runtime_error("six-hop overlaps missing");
    for (auto &u : shared)
      if (!shared.count(add(l.curves[3], neg(u))) || ix.count(u))
        throw std::runtime_error("exterior pair incomplete");
    return shared;
  }
  template <typename T>
  T hopping(const State &u, const std::vector<T> &wave) const {
    T out = 0;
    for (auto &h : l.h) {
      auto it = ix.find(add(u, neg(h.s)));
      if (it != ix.end())
        out += h.c * wave[it->second];
    }
    return out;
  }
  void moments(const std::vector<int64_t> &wave, int tag,
               const std::string &words, std::ostream &out) const {
    const int norb = image.size() / l.V;
    int cut = 0;
    while (cut < norb && image[cut * l.V] < int(wave.size()))
      cut++;
    int last = wave.size() == raw.size() ? int(shifts.size()) : norb;
    std::vector<int64_t> padded(cut * l.V);
    for (size_t j = 0; j < padded.size(); j++)
      padded[j] = wave.at(image[j]);
    // For L<=4 at most 1280 input shifts, each of magnitude <=24.
    // The physical diagonal has magnitude <61000. Thus each 64-bit product
    // sum fits within 92000*2^36, and the 128-bit squared norm is bounded
    // by 92000^2 * 818561 * 2^72 < 2^126 (symmetric operator row bound).
    if (wave.size() > 818561 || l.h.size() > 1280)
      throw std::runtime_error("moment row bound");
    for (auto h : l.h)
      if (std::abs(h.c) > 24)
        throw std::runtime_error("coefficient bound");
    for (auto &row : diag)
      if (std::abs(row[tag]) > 61000)
        throw std::runtime_error("diagonal bound");
    Wide norm = 0, first = 0, inside = 0, outside = 0, overlap = 0;
    for (auto a : wave) {
      if (a < -(int64_t(1) << 36) || a > (int64_t(1) << 36))
        throw std::runtime_error("witness magnitude");
      norm += Wide(a) * a;
    }
    for (int i = 0; i < last; i++) {
      std::array<int64_t, 64> acc{};
      if (i < cut)
        for (int g = 0; g < l.V; g++) {
          int j = image[i * l.V + g];
          acc[g] = int64_t(diag[j][tag]) * wave[j];
        }
      for (int j = ptr[i]; j < ptr[i + 1]; j++) {
        auto p = edges[j];
        if (p.pad >= int(padded.size()))
          continue;
        const auto *src = &padded[(p.pad / l.V) * l.V];
        const auto &perm = l.sum_t[p.pad % l.V];
        for (int g = 0; g < l.V; g++)
          acc[g] += p.c * src[perm[g]];
      }
      for (U a = shifts[i]; a; a &= a - 1) {
        int g = __builtin_ctzll(a);
        Wide h = acc[g];
        if (i < cut) {
          first += h * wave[image[i * l.V + g]];
          inside += h * h;
        } else
          outside += h * h;
      }
    }
    if (tag == 2 && wave.size() == raw.size())
      for (auto &u : midpoints(words))
        overlap +=
            Wide(hopping(u, wave)) * hopping(add(l.curves[3], neg(u)), wave);
    out << "{\"norm\":\"" << decimal(norm) << "\",\"first16\":\""
        << decimal(first) << "\",\"inside_second256\":\"" << decimal(inside)
        << "\",\"outside_second256\":\"" << decimal(outside)
        << "\",\"cross_second256\":\"" << decimal(overlap) << "\"}";
  }
  void residual(const std::vector<double> &wave, int tag, double energy,
                const std::string &words, std::ostream &out) const {
    const int inner_orbits = image.size() / l.V;
    int cut_orbits = 0;
    while (cut_orbits < inner_orbits &&
           image[cut_orbits * l.V] < int(wave.size()))
      cut_orbits++;
    const int max_orbit =
        wave.size() == raw.size() ? shifts.size() : inner_orbits;
    std::vector<double> wpad(cut_orbits * l.V);
    for (size_t p = 0; p < wpad.size(); p++)
      wpad[p] = wave.at(image[p]);
    Sum inside, outside, trial_norm, overlap;
    for (double x : wave)
      trial_norm.add(x * x);
    for (int i = 0; i < max_orbit; i++) {
      std::array<double, 64> acc{};
      if (i < cut_orbits)
        for (int g = 0; g < l.V; g++) {
          int id = image[i * l.V + g];
          acc[g] = (diag[id][tag] / 16. - energy) * wave[id];
        }
      for (int j = ptr[i]; j < ptr[i + 1]; j++) {
        auto p = edges[j];
        if (p.pad >= int(wpad.size()))
          continue;
        const double *src = &wpad[(p.pad / l.V) * l.V];
        const auto &perm = l.sum_t[p.pad % l.V];
        double c = p.c / 16.;
        for (int g = 0; g < l.V; g++)
          acc[g] += c * src[perm[g]];
      }
      double row = 0;
      for (U a = shifts[i]; a; a &= a - 1) {
        double y = acc[__builtin_ctzll(a)];
        row += y * y;
      }
      (i < cut_orbits ? inside : outside).add(row);
    }
    std::set<State> shared;
    if (tag == 2 && wave.size() == raw.size()) {
      shared = midpoints(words);
      for (auto &u : shared) {
        State v = add(l.curves[3], neg(u));
        overlap.add((hopping(u, wave) / 16.) * (hopping(v, wave) / 16.));
      }
    }
    out << std::setprecision(17) << "{\"norm_squared\":" << trial_norm.v
        << ",\"internal_norm\":" << std::sqrt(inside.v)
        << ",\"anchored_outside_squared\":" << outside.v
        << ",\"cross_orientation_inner\":" << overlap.v
        << ",\"shared_raw_targets_per_pair\":" << shared.size()
        << ",\"polarized_outside_norm\":" << std::sqrt(outside.v - overlap.v)
        << ",\"full_residual\":" << std::sqrt(inside.v + outside.v - overlap.v)
        << "}";
  }
};
int main(int argc, char **argv) {
  try {
    if (argc != 5 && argc != 6)
      throw std::runtime_error(
          "model.dat dir jobs.txt six-hop-words [--integer]");
    bool integer = argc == 6;
    if (integer && std::string(argv[5]) != "--integer")
      throw std::runtime_error("unknown option");
    Lattice l(argv[1]);
    Action act(l, argv[2]);
    size_t checked = act.check_rows();
    std::ifstream jobs(argv[3]);
    std::string key;
    int tag;
    double energy;
    std::ofstream f(std::filesystem::path(argv[2]) /
                    (integer ? "moments.json" : "full.json"));
    f << "{\"direct_raw_rows_checked\":" << checked << ",\"states\":{";
    bool first = true;
    while (jobs >> key >> tag >> energy) {
      if (!first)
        f << ",";
      f << "\n\"" << key << "\":";
      first = false;
      if (integer)
        act.moments(
            readbin<int64_t>(std::filesystem::path(argv[2]) / (key + ".iw")),
            tag, argv[4], f);
      else
        act.residual(
            readbin<double>(std::filesystem::path(argv[2]) / (key + ".vec")),
            tag, energy, argv[4], f);
      f.flush();
      std::cerr << key << " checked\n";
    }
    if (first || !jobs.eof())
      throw std::runtime_error("job file");
    f << "}}\n";
    f.close();
    if (!f)
      throw std::runtime_error("certificate write");
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
