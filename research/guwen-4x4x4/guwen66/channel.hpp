#pragma once
#include "../guwen64/common.hpp"
#include <thread>
#include <atomic>
#include <memory>
#include <sstream>
struct Point {
  using Map=std::array<int,384>;
  std::vector<Permutation> op;
  explicit Point(const Lattice& l,const Path& root){
    std::ifstream f(root/"cross.perms");
    int n=0; f>>n;
    std::vector<Map> gen(n);
    for(auto& g:gen){int s;f>>s;require(s==1,"unsigned symmetry");for(auto& v:g)f>>v;}
    require(bool(f)&&n==4,"generators");
    Map identity;
    std::iota(identity.begin(),identity.end(),0);
    std::vector<Map> all{identity};
    for(size_t i=0;i<all.size();i++)for(auto& g:gen){
      Map a;
      for(int j=0;j<384;j++)a[j]=g[all[i][j]];
      if(std::find(all.begin(),all.end(),a)==all.end())all.push_back(a);
    }
    require(all.size()==16,"stabilizer group");
    std::map<State,int> c;for(auto& h:l.h)c[h.s]=h.c;
    std::set<State> q; for(auto& a:l.q)q.insert(a);
    op.reserve(16);
    for(auto& a:all){
      std::stringstream t;t<<"1 ";for(auto v:a)t<<v<<" ";
      op.emplace_back(l,t);auto& p=op.back();
      require(p(l.curves[3])==l.curves[3],"seed");
      for(auto& h:l.h)require(c.at(p(h.s))==h.c,"hop symmetry");
      for(auto& b:l.q)require(q.count(p(b)),"charge symmetry");
      for(int j=0;j<64;j++)for(int k=1;k<3;k++)require(a[64*k+j]%64==a[j]%64,"trace");
    }
  }
  std::pair<State,int> reduce(const State& x)const {
    State m=x;int count=0;
    for(auto& p:op){State y=p(x);if(y<m)m=y;count+=(y==x);}
    if(count<1||16%count)throw std::runtime_error("orbit size");
    return {m,16/count};
  }
};
template<class Task>void parallel(size_t n,int nt,Task task){
  std::vector<std::thread> jobs;
  std::atomic<size_t> next{0};
  for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
    for(size_t a=next.fetch_add(32);a<n;a=next.fetch_add(32))
      for(size_t i=a;i<std::min(a+32,n);i++)task(i,id);
  });
  for(auto& job:jobs)job.join();
}
struct Candidate{
  State x;
  I mult,diag,first,second,score,parent,b3;
};
static_assert(sizeof(Candidate)==152);
