#pragma once
// Construct all outgoing rows for the selected fourth-shell orbit basis.
// A linear ternary fingerprint accelerates symmetry reduction. Equal hashes
// always trigger comparison of exact physical states, including all ties.
#include "../guwen66/channel.hpp"
#include "../guwen66/words.hpp"
#include <random>
#include <mutex>
constexpr int bins=128;
constexpr U header=38;
constexpr U mask=0xffffffffULL;
using Diag=std::array<I,3>;
struct Finger {
  U a=0,b=0;
  Finger operator+(Finger v)const{
    U p=~(a|b),q=~(v.a|v.b);
    return {(p&v.a)|(q&a)|(b&v.b),(p&v.b)|(q&b)|(a&v.a)};
  }
  U hash()const{return (a*0x9e3779b185ebca87ULL)^(b*0xc2b2ae3d27d4eb4fULL);}
};
struct Project {
  std::array<Finger,384> coeff;
  explicit Project(U seed){
    std::mt19937_64 gen(seed);
    for(auto& v:coeff)for(int j=0;j<64;j++){
      int z=gen()%3;
      v.a|=U(z==1)<<j;v.b|=U(z==2)<<j;
    }
  }
  Finger operator()(const State& s)const{
    Finger r;
    for(int j=0;j<12;j++)for(U v=s.v[j];v;v&=v-1){
      auto c=coeff[j/2*64+__builtin_ctzll(v)];
      if(j&1)std::swap(c.a,c.b);
      r=r+c;
    }
    return r;
  }
};
using Orbit=std::array<Finger,16>;
struct Entry{ State y; int m,i,h,k; };
inline Entry recover(const Lattice& l,const Point& point,const std::vector<Candidate>& basis,U v,bool far){
  uint32_t code=uint32_t(v);
  int i=code/1281,h=code%1281;
  State y=basis.at(i).x;
  if(h<1280)y=add(y,l.h[h].s);
  int m=16;
  if((v>>36)&1){auto f=point.reduce(y);y=f.first;m=f.second;}
  else y=point.op[(v>>32)&15](y);
  return {y,m,i,h,far?5:int(3+((v>>37)&1))};
}
inline int locate(const Point& g,const OrbitTable& table,const State& x){
  return table.find(g.reduce(x).first);
}
inline Path bucket(Path d,int i){return d/("fifth"+std::to_string(i)+".bin");}
