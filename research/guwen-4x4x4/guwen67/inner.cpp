// Extra inner directions around large second-shell residuals.
// Compute both contractions by raw pulls against the entire round-65 vector.
#define GUWEN_NO_SELECT_MAIN
#include "../guwen66/select.cpp"

#include "../guwen66/separation.hpp"

int main(int argc,char**argv){
  if(argc!=8)return 1;
  Path root=argv[1],stage=argv[3],out=argv[5];
  Lattice l(root/"model4.dat");
  Point sym(l,root); Lookup prev(l,root,argv[2],stage,argv[4]);
  int nt=std::stoi(argv[6]);int extra=1000;
  CrossSeparation sep(l,root);
  const int shift=7054;
  // IDs of the most prominent low-diagonal core rows, fixed for this experiment.
  std::set<int> core{3409,692,5021,3436,1990,19,1208,20704,13753,1,269,3364,3824,37,13705,21389,987,5036,7365,109,73};
  std::set<int> third;
  std::ifstream in(stage/"cross.coo",std::ios::binary);
  std::vector<std::array<int,3>> buf(1<<17);
  while(in){
    in.read((char*)buf.data(),buf.size()*12);
    for(int j=0;j<in.gcount()/12;j++){
      auto [a,b,c]=buf[j];
      if(b<prev.n&&core.count(b))third.insert(a);
    }
  }
  require(in.eof(),"coo input");
  auto magnitude=[&](int a,int b){
    auto x=std::abs(prev.w[a+prev.n]),y=std::abs(prev.w[b+prev.n]);
    return x==y?a<b:x>y;
  };
  std::vector<int> ids(prev.w.size()-prev.n);
  std::iota(ids.begin(),ids.end(),0);
  std::partial_sort(ids.begin(),ids.begin()+extra,ids.end(),magnitude);
  third.insert(ids.begin(),ids.begin()+extra);
  std::ifstream more(argv[7]);
  int idx; size_t old=third.size();
  while(more>>idx)third.insert(idx);
  require(more.eof()&&third.size()==old+4000,"extra ids");
  std::vector<int> first(prev.w.size()-prev.n,-1);
  for(int i=0;i<int(prev.labels.size());i++){
    int j=prev.labels[i];if(j>=0&&first[j]<0)first[j]=i;
  }
  std::vector<Candidate> a;
  auto add_class=[&](State x,int depth,int label){
    auto [key,m]=sym.reduce(x);
    require(prev.get(key)==prev.w[label],"original amplitude");
    a.push_back({key,m,l.diag16(add(key,l.curves[3]))-shift,0,0,-depth,prev.w[label],0});
  };
  auto raw=readbin<State>(root/"s4/raw.bin");
  std::set<int> skip;
  for(int j:core){
    size_t i=std::find(prev.core.begin(),prev.core.end(),j)-prev.core.begin();
    // If a core row reaches another center in <=4 steps, an extra
    // signed cross term might be needed. Leave such rows fixed.
    bool ok=true;
    for(auto& c:sep.delta)if(sep.within(add(raw[i],c),4,CrossSeparation::Layer{})){ok=false;break;}
    if(ok)add_class(raw[i],2,j);else skip.insert(j);
  }
  for(int j:third)add_class(prev.state(first[j]),3,j+prev.n);
  std::cerr<<"core "<<core.size()-skip.size()<<" third "<<third.size()<<"\n";
  auto& filter=sep.filter;

  auto archived=readbin<Candidate>(out/"inner66.bin");
  std::unordered_map<State,Candidate,Hash> reuse;
  for(auto& c:archived)reuse.emplace(c.x,c);
  require(reuse.size()==4418,"old inner directions");
  parallel(a.size(),nt,[&](size_t k,int){
    auto& c=a[k];auto x=c.x;
    auto it=reuse.find(x);
    if(it!=reuse.end()){
      require(c.parent==it->second.parent&&c.diag==it->second.diag&&c.mult==it->second.mult,"old row");
      c=it->second;return;
    }
    Wide first=Wide(c.diag)*c.parent,sec=0,low=0;
    std::array<bool,1280> inside;
    std::array<State,1280> y;
    auto index=[&](State s){return filter.possible(l,s)&&prev.index->find(frame(l,s).key)>=0;};
    for(int i=0;i<1280;i++){
      auto& h=l.h[i];y[i]=add(x,neg(h.s));
      inside[i]=index(y[i]);
      if(c.score==-2&&!inside[i])throw std::runtime_error("inner reach");
      if(inside[i]){
        I z=prev.get(y[i]);
        first+=Wide(h.c)*z;
        if(z)low+=Wide(h.c)*(l.diag16(add(y[i],l.curves[3]))-shift)*z;
      }
    }
    low+=first*c.diag;
    sec=low;
    for(int i=0;i<1280;i++)for(int j=0;j<=i;j++){
      auto z=add(y[i],neg(l.h[j].s));
      if(!index(z))continue;
      Wide v=Wide(prev.get(z))*l.h[i].c*l.h[j].c;
      sec+=(i==j?1:2)*v;
      low+=(int(inside[i])+int(i!=j&&inside[j]))*v;
    }
    for(auto v:{first,sec,low})if(v<INT64_MIN||v>INT64_MAX)throw std::overflow_error("row action");
    c.first=first;c.second=sec;c.b3=low;
    if(c.score==-2&&low!=sec)throw std::runtime_error("core projection");
  });
  for(auto& c:a)reuse.erase(c.x);
  require(reuse.empty(),"lost old direction");
  save(out/"inner.bin",a);
  std::cerr<<"computed "<<a.size()<<" inner directions\n";
}
