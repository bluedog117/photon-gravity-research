#pragma once
#include "../guwen62/lattice.hpp"
#include <numeric>
#include <chrono>
using namespace lattice;
namespace fs = std::filesystem;
using Path = fs::path;
using Wide = __int128_t;
using I = int64_t;
inline std::string decimal(Wide x){
  if(x<0)return "-"+decimal(-x);
  std::string s;do{s.push_back(char('0'+x%10));x/=10;}while(x);
  std::reverse(s.begin(),s.end());return s;
}
constexpr int inner=12861, raw2=818561, volume=64;
const std::array<std::string,3> tags={"ground","plus","cross"};
struct Parent{int32_t pad,c;};
inline void require(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
template<class T>void save(const Path& p,const std::vector<T>& data){
  std::ofstream f(p,std::ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T));
  f.close();require(bool(f),"write "+p.string());
}
// A canonical frame for a translation orbit, anchoring one digit in
// the least populated nonempty bit plane. Ties give the same minimum.
struct Frame{State key;int shift;U stabilizer;};
inline Frame frame(const Lattice& l,const State& v){
  U mask=0;int best=65;
  for(auto w:v.v){int n=pc(w);if(n&&n<best){mask=w;best=n;if(n==1)break;}}
  if(!mask)return {v,0,~U(0)};
  int t=l.minus_t[__builtin_ctzll(mask)];
  State minimum=l.translate(v,t);
  U matches=U(1)<<t;
  while((mask&=mask-1)){
    int j=l.minus_t[__builtin_ctzll(mask)];
    auto x=l.translate(v,j);
    if(x<minimum){minimum=x;t=j;matches=0;}
    if(x==minimum)matches|=U(1)<<j;
  }
  U stab=1;
  if(matches&(matches-1))for(U a=matches;a;a&=a-1)
    stab|=U(1)<<l.sum_t[l.minus_t[t]][__builtin_ctzll(a)];
  return {minimum,t,stab};
}
struct Permutation{
  int sign,to[6],moves[64];
  U lut[6][8][256]{};
  Permutation(const Lattice& l,std::istream& src){
    src>>sign;
    int origin=0;
    for(int c=0;c<6;c++)for(int i=0;i<64;i++){
      int dest;src>>dest;
      if(i)require(to[c]==dest/64,"component transform");
      to[c]=dest/64;
      if(!i)origin=dest%64;
      int r=l.sum_t[dest%64][l.minus_t[origin]];
      if(!c)moves[i]=r;else require(r==moves[i],"translation action");
      for(int b=0;b<256;b++)if(b>>(i%8)&1)lut[c][i/8][b]|=U(1)<<(dest%64);
    }
    require(bool(src),"permutation read");
  }
  State operator()(const State& x)const{
    State y{};
    for(int c=0;c<6;c++)for(int b=0;b<2;b++){
      U mask=0,w=x.v[2*c+b];
      for(int i=0;w;i++,w>>=8)mask|=lut[c][i][w&255];
      y.v[2*to[c]+(sign==1?b:1-b)]=mask;
    }return y;
  }
};
inline std::vector<Permutation> group(const Lattice& l,const Path& source){
  std::ifstream f(source);int n;f>>n;require(bool(f),"permutations absent");
  std::vector<Permutation> all;all.reserve(n);
  for(int i=0;i<n;i++)all.emplace_back(l,f);
  return all;
}
struct Union{
  std::vector<int> p;
  explicit Union(size_t n):p(n,-1){}
  int root(int i){return p[i]<0?i:p[i]=root(p[i]);}
  void merge(int i,int j){
    i=root(i);j=root(j);if(i==j)return;
    if(p[i]>p[j])std::swap(i,j);
    p[i]+=p[j];p[j]=i;
  }
};
// A table over existing keys. Hashes only index candidates, every hit
// requires equality of all 384 trits.
struct OrbitTable{
  const std::vector<State>& reps;
  std::vector<int> slots;
  std::vector<uint32_t> fp;
  OrbitTable(const std::vector<State>& data):reps(data){
    size_t n=16;while(n<data.size()*1.5)n*=2;
    slots.assign(n,-1);fp.resize(n);
    for(int i=0;i<int(data.size());i++){
      U h=Hash{}(data[i]);size_t j=h&(n-1);
      while(slots[j]>=0)j=(j+1)&(n-1);
      slots[j]=i;fp[j]=h>>32;
    }
  }
  int find(const State& x)const{
    U h=Hash{}(x);size_t j=h&(slots.size()-1);
    while(slots[j]>=0){
      if(fp[j]==uint32_t(h>>32)&&reps[slots[j]]==x)return slots[j];
      j=(j+1)&(slots.size()-1);
    }
    return -1;
  }
};
