#pragma once
#include "../guwen62/lattice.hpp"

// Return unordered words of length 4 and 5 for a target known to have
// minimum Weyl length 4. Instances are read-only after construction.
class WordFinder {
  using State = lattice::State;
  using Lattice = lattice::Lattice;
  using U = lattice::U;
  using Word = std::vector<int>;
  using Result = std::vector<Word>;
  const Lattice& l;
  std::vector<State> backward;
  std::array<std::vector<int>,384> touching;
  std::vector<unsigned> pairs;
  lattice::ThreeStepFilter three;
  static constexpr int bits=11;
  static constexpr unsigned mask=(1u<<bits)-1;
  static constexpr int slots=1<<21;
  static constexpr unsigned empty=~0u;

  void init() {
    if(l.L!=4 || l.h.size()!=1280 || three.flags.size()!=three.words)
      throw std::runtime_error("WordFinder requires the 4^3 model");
    pairs.assign(slots,empty);
    for(int i=0;i<int(l.h.size());i++) {
      const State& h=l.h[i].s;
      backward.push_back(lattice::neg(h));
      for(int k=0;k<6;k++)
        for(U m=h.v[2*k]|h.v[2*k+1];m;m&=m-1)
          touching[64*k+__builtin_ctzll(m)].push_back(i);
      for(int j=0;j<=i;j++) {
        const State y=lattice::add(h,l.h[j].s);
        if(y==State{}) continue;
        U hash=lattice::Hash{}(y);
        int pos=hash&(slots-1);
        while(pairs[pos]!=empty) pos=(pos+1)&(slots-1);
        pairs[pos]=(unsigned(hash>>54)<<22)|(i<<bits)|j;
      }
    }
  }

  // Translate one summand to a representative of its orbit. This
  // generates all sums of <=3 hops up to translation, including zero.
  void build_three() {
    std::set<State> taken, basis;
    for(const auto& h:l.h) if(!taken.count(h.s)) {
      basis.insert(h.s);
      for(int t=0;t<64;t++) taken.insert(l.translate(h.s,t));
    }
    for(const State& x:basis)
      for(int i=0;i<int(l.h.size());i++) {
        const auto y=lattice::add(x,l.h[i].s);
        three.insert(l,y);
        for(int j=0;j<=i;j++) three.insert(l,lattice::add(y,l.h[j].s));
      }
  }

  // Any representation of y must have at least one hop touching a
  // chosen nonzero digit. We can remove that hop first, using
  // commutativity. The caller guarantees the remainder is nonzero.
  const std::vector<int>& options(const State& y) const {
    for(int k=0;k<6;k++) {
      U m=y.v[2*k]|y.v[2*k+1];
      if(m) return touching[k*64+__builtin_ctzll(m)];
    }
    throw std::runtime_error("WordFinder used on a lower shell");
  }

  void finish(const State& y, Word& prefix, Result& out) const {
    U hash=lattice::Hash{}(y);
    for(unsigned pos=hash&(slots-1);pairs[pos]!=empty;pos=(pos+1)&(slots-1)){
      unsigned item=pairs[pos];
      if((item>>22)!=unsigned(hash>>54)) continue;
      int a=(item>>bits)&mask, b=item&mask;
      if(lattice::add(l.h[a].s,l.h[b].s)==y) {
        auto& w=out.emplace_back(prefix);
        w.push_back(a);
        w.push_back(b);
        std::sort(w.begin(),w.end());
      }
    }
  }

public:
  explicit WordFinder(const Lattice& lat):l(lat) { init(); build_three(); }
  WordFinder(const Lattice& lat,const lattice::ThreeStepFilter& f):l(lat),three(f){init();}
  Result find(const State& x) const {
    Word prefix(3);
    Result out;
    for(int i:options(x)) {
      State y=lattice::add(x,backward[i]);
      prefix[0]=i;
      for(int j:options(y)) {
        State z=lattice::add(y,backward[j]);
        if(!three.possible(l,z)) continue;
        prefix[1]=j;
        prefix.resize(2);
        finish(z,prefix,out);
        prefix.resize(3);
        for(int k:options(z)){
          prefix[2]=k;
          finish(lattice::add(z,backward[k]),prefix,out);
        }
      }
    }
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
    return out;
  }
};
