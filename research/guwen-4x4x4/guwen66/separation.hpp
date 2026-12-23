#pragma once
#include "../guwen64/common.hpp"

// Prove that every other translated signed xy center is at least seven
// steps away. A nonzero trit must be covered by some move. A greedy
// disjoint packing therefore supplies a rigorous lower bound. At depth
// three the archived A3 filter is only a negative test. A match is
// resolved by recursion to the exact two-step dictionary.
struct CrossSeparation {
  // Split the 384 coordinates into 12 disjoint pairs of planes:
  // (xx,yz) at fixed x, (yy,zx) at fixed y, (zz,xy) at fixed z.
  // A hop of coefficient -24, -6, or +/-3 touches respectively 3, 4,
  // or 2 such blocks. Charge 4, 3, or 6 per touched block so each hop
  // costs 12. Relax by allowing independent projected moves in each
  // block. The summed projected cost can never exceed 12 times the
  // true hop distance.
  struct Projection {
   using W=uint32_t;
   struct Pair{
     W d=0,f=0;
     static W sum(W a,W b){
       W x=a&65535,y=a>>16,u=b&65535,v=b>>16,p=~(x|y),q=~(u|v);
       return ((p&u)|(q&x)|(y&v))|(((p&v)|(q&y)|(x&u))<<16);
     }
     Pair operator+(const Pair& b)const{return {sum(d,b.d),sum(f,b.f)};}
     bool operator<(const Pair& b)const{return d==b.d?f<b.f:d<b.d;}
   };
   struct Term{Pair p;int cost;};
   struct Group{W d;int begin,end;};
   struct Variant{W f;int cost;};
   using Block=std::array<Pair,12>;
   Block project(const State& x)const{
     Block b{};
     for(int a=0;a<3;a++)for(int p=0;p<2;p++)for(int s=0;s<2;s++){
       int c=p?(a+1)%3+3:a;
       for(U m=x.v[c*2+s];m;m&=m-1){
         int j=__builtin_ctzll(m);
         int layer=(j>>(2*a))&3;
         int bit=((j>>(2*((a+1)%3)))&3)+4*((j>>(2*((a+2)%3)))&3);
         auto& p0=b[4*a+layer];(p?p0.f:p0.d)|=1u<<(16*s+bit);
       }
     }
     return b;
   }
   std::vector<Group> tab;
   std::vector<Variant> vars;
   static constexpr int limit=16;
   Projection(const Lattice& l) {
     std::map<Pair,int> costs;
     for(auto h:l.h){
       int total=0;
       for(auto p:project(h.s))if(p.d||p.f){
         int c=h.c==-24?4:h.c==-6?3:6;
         auto entry=costs.emplace(p,c);
         require(entry.first->second==c,"projected weight");
         total+=c;
       }
       require(total==12,"budget");
     }
     std::vector<Term> m;
     for(auto [p,c]:costs){
       require(costs.at(p+p)==c,"opposite projected move");
       if(!p.d){require(c==3&&pc(p.f)==1,"M");continue;}
       m.push_back({p,c});
     }
     // Two copies of a projected move reduce to its inverse. Enumerate
     // distinct moves with a nonzero diagonal component, truncating the
     // minimum cost at 16. A remaining face discrepancy needs at least
     // one cost-3 singleton per nonzero trit. Dropping all costs >=16
     // only weakens the bound.
     std::vector<Term> all;
     auto grow=[&](auto&& self,int i,Pair p,int c)->void{
       all.push_back({p,c});
       for(;i<int(m.size());i++)if(c+m[i].cost<limit)self(self,i+1,p+m[i].p,c+m[i].cost);
     };
     grow(grow,0,{},0);
     std::sort(all.begin(),all.end(),[](const Term& a,const Term& b){
      return a.p<b.p||(!(b.p<a.p)&&a.cost<b.cost);});
     int count=0; W prev=1;
     for(auto t:all)if(t.p.d!=prev){count++;prev=t.p.d;}
     size_t n=1;while(n<size_t(count)*2)n*=2;
     tab.assign(n,{~W(0),0,0});
     for(size_t i=0;i<all.size();){
       size_t j=i;
       int start=vars.size();
       while(j<all.size()&&all[j].p.d==all[i].p.d){
         if(j==i||all[j-1].p.f!=all[j].p.f)vars.push_back({all[j].p.f,all[j].cost});
         j++;
       }
       size_t k=hash(all[i].p.d);
       while(tab[k].d!=~W(0))k=(k+1)&(n-1);
       tab[k]={all[i].p.d,start,int(vars.size())};
       i=j;
     }
   }
   size_t hash(W d)const{return (U(d)*0x9e3779b185ebca87ULL>>23)&(tab.size()-1);}
   int cost(Pair p)const{
     int best=limit;
     size_t k=hash(p.d);
     while(tab[k].d!=~W(0)){
       if(tab[k].d==p.d){
         for(int j=tab[k].begin;j<tab[k].end;j++){
           auto v=vars[j];W diff=p.f^v.f;
           best=std::min(best,v.cost+pc((diff|(diff>>16))&65535)*3);
         }
         break;
       }
       k=(k+1)&(tab.size()-1);
     }
     return best;
   }
  };

  Projection proj;
  std::vector<Projection::Block> pm;
  struct Update{
    std::array<Projection::Pair,4> v;
    std::array<int,4> id{};
    int n=0;
    State h;
  };
  struct Layer{
     Projection::Block b;
     int sum=0;
     int val[12];
  };

  const Lattice& lat;
  ThreeStepFilter filter;
  std::vector<State> delta;
  std::array<std::array<U,6>,384> share{};
  std::array<std::vector<Update>,384> pivot;
  std::vector<State> pair;
  std::vector<int> index;
  explicit CrossSeparation(const Lattice& l,const Path& root62):proj(l),lat(l) {
    require(l.V==64 && l.h.size()==1280,"expected 4^3 lattice");
    filter.flags=readbin<U>(root62/"s4/a3filter.bin");
    require(filter.flags.size()==filter.words,"A3 filter size");
    for(int t=0;t<64;t++){
      auto other=l.translate(l.curves[3],t);
      delta.push_back(add(l.curves[3],other));
      if(t)delta.push_back(add(l.curves[3],neg(other)));
    }
    require(std::set<State>(delta.begin(),delta.end()).size()==127,"cross centers");
    for(auto d:delta)pm.push_back(proj.project(d));
    std::set<State> directed;
    for(auto& h:l.h)directed.insert(h.s);
    for(auto& h:l.h)require(directed.count(neg(h.s))==1,"opposite move");
    for(auto& h:l.h)for(int c=0;c<6;c++)
      for(U m=h.s.v[2*c]|h.s.v[2*c+1];m;m&=m-1){
        int j=c*64+__builtin_ctzll(m);
        Update u;
        u.h=neg(h.s);
        auto v=proj.project(u.h);
        for(int i=0;i<12;i++)if(v[i].d||v[i].f){
          require(u.n<4,"update");
          u.id[u.n]=i;u.v[u.n++]=v[i];
        }
        pivot[j].push_back(u);
        for(int k=0;k<6;k++)share[j][k]|=h.s.v[2*k]|h.s.v[2*k+1];
      }
    // Repeated equal moves give the inverse move, already included.
    pair.reserve(820000);pair.push_back({});
    for(size_t i=0;i<l.h.size();i++){
      pair.push_back(l.h[i].s);
      for(size_t j=0;j<i;j++)pair.push_back(add(l.h[i].s,l.h[j].s));
    }
    index.assign(1<<21,-1);
    for(int i=0;i<int(pair.size());i++){
      U j=Hash{}(pair[i])&(index.size()-1);
      while(index[j]>=0)j=(j+1)&(index.size()-1);
      index[j]=i;
    }
  }
  bool within(const State& x,int depth,const Layer& layer) const {
    if(depth==2){
      U j=Hash{}(x)&(index.size()-1);
      while(index[j]>=0){
        if(pair[index[j]]==x)return true;
        j=(j+1)&(index.size()-1);
      }
      return false;
    }
    if(depth==3 && !filter.possible(lat,x))return false;
    // Greedily choose occupied coordinates such that a single move
    // cannot touch two of them. The selected coordinates require at
    // least that many distinct moves in any word for x.
    std::array<U,6> a;
    for(int c=0;c<6;c++)a[c]=x.v[2*c]|x.v[2*c+1];
    int best=-1,n=0;
    for(int c=0;c<6;c++)while(a[c]){
      if(++n>depth)return false;
      int j=64*c+__builtin_ctzll(a[c]);
      if(best<0||pivot[j].size()<pivot[best].size())best=j;
      for(int k=c;k<6;k++)a[k]&=~share[j][k];
    }
    if(best<0)return true;
    // One move must touch the chosen nonzero coordinate. Move that
    // summand to the front, using commutativity of Weyl offsets.
    for(auto& u:pivot[best]){
      Layer fresh=layer;
      if(depth>4){
        for(int i=0;i<u.n;i++){
          int k=u.id[i];
          fresh.b[k]=fresh.b[k]+u.v[i];
          int v=proj.cost(fresh.b[k]);
          fresh.sum+=v-fresh.val[k];
          fresh.val[k]=v;
        }
        if(fresh.sum>12*(depth-1))continue;
      }
      if(within(add(x,u.h),depth-1,fresh))return true;
    }
    return false;
  }
  // x is relative to +xy at cell zero. The tested displacement is
  // x + curve[3] - sign * translated(curve[3],t).
  bool safe(const State& x) const {
    auto a=proj.project(x);
    for(int j=0;j<127;j++){
      Layer f;
      for(int i=11;i>=0;i--){
        f.b[i]=a[i]+pm[j][i];
        f.val[i]=proj.cost(f.b[i]);
        f.sum+=f.val[i];
        if(f.sum>72)break;
      }
      if(f.sum<=72&&within(add(delta[j],x),6,f))return false;
    }
    return true;
  }
};
