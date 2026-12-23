// Direct check of (16H)w and (16H)^2 w at selected relative fourth-shell
// configurations.  The caller has checked separation from every other center.
// This path never uses a short-word list or a reduced Hamiltonian row.
#include "../guwen64/common.hpp"

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "pull root62 stage65 final65 samples.bin output.txt [cross|plus|ground]\n";
    return 1;
  }
  Path root=argv[1], stage=argv[2], final=argv[3];
  const std::string tag=argc==7 ? argv[6] : "cross";
  require(tag=="cross" || tag=="plus" || tag=="ground","channel");
  Lattice l(root/"model4.dat");
  require(l.V==64 && l.h.size()==1280,"lattice");
  const State seed=tag=="ground" ? State{} : l.curves[tag=="cross" ? 3 : 0];
  auto raw=readbin<State>(root/"s4/raw.bin");
  auto core=readbin<int>(root/"s4"/(tag+".labels"));
  auto reps=readbin<State>(stage/"third.bin");
  auto labels=readbin<int>(stage/(tag+".labels"));
  auto w=readbin<I>(final/(tag+".iw"));
  auto samples=readbin<State>(argv[4]);
  require(!samples.empty() && raw.size()==raw2 && core.size()==raw2,"sample or core size");
  const int n=1+*std::max_element(core.begin(),core.end());
  require(!reps.empty() && labels.size()==64*reps.size(),"shell size");
  require(w.size()==size_t(n+1+*std::max_element(labels.begin(),labels.end())),"vector size");

  // Rebuild the rejection filter from the actual retained support. Insert
  // every anchor in the least-populated plane, so a negative query excludes
  // all translated copies. Hash matches always require full state equality.
  ThreeStepFilter filter;
  OrbitTable core_ix(raw);
  for (auto& s:raw) filter.insert(l,s);
  // Store one anchored key per third-shell representative. At lookup try all
  // tied query anchors, avoiding the canonical-frame choice of the main run.
  std::vector<int> shifts;
  for (auto& s:reps) {
    filter.insert(l,s);
    int t=l.minus_t[__builtin_ctzll(filter.anchors(s))];
    shifts.push_back(t);
    s=l.translate(s,t);
  }
  OrbitTable third_ix(reps);
  auto amplitude=[&](const State& x) -> I {
    if (!filter.possible(l,x)) return 0;
    int i=core_ix.find(x);
    if (i>=0) return w.at(core.at(i));
    for (U a=filter.anchors(x);a;a&=a-1) {
      int pivot=__builtin_ctzll(a);
      int p=third_ix.find(l.translate(x,l.minus_t[pivot]));
      if (p<0) continue;
      int t=l.sum_t[shifts[p]][pivot];
      int j=labels[64*p+t];
      return j<0 ? 0 : w.at(n+j);
    }
    return 0;
  };

  std::vector<Hop> inverse;
  for (auto& h:l.h) inverse.push_back({neg(h.s),h.c});
  std::ofstream out(argv[5]);
  require(bool(out),"open output");
  for (const State& x:samples) {
    I wx=amplitude(x);
    const int dx=l.diag16(add(seed,x));
    Wide hw=Wide(dx)*wx, hhw=0;
    for (auto& a:inverse) {
      State y=add(x,a.s);
      I wy=amplitude(y);
      hw+=Wide(a.c)*wy;
      Wide hy=wy ? Wide(l.diag16(add(seed,y)))*wy : 0;
      for (auto& b:inverse)
        hy+=Wide(b.c)*amplitude(add(y,b.s));
      hhw+=Wide(a.c)*hy;
    }
    hhw+=dx*hw;
    out << dx << ' ' << decimal(hw) << ' ' << decimal(hhw) << '\n';
  }
  out.close();
  require(bool(out),"write output");
  std::cerr << tag << " direct pull for " << samples.size() << " rows\n";
}
