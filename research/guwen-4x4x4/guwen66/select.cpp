#include "channel.hpp"
#include "words.hpp"

struct Lookup{
  const Lattice& l;
  std::vector<State> v;
  std::vector<uint8_t> shifts;
  std::unique_ptr<OrbitTable> index;
  std::vector<int> chosen,pos,labels,core,images;
  std::vector<I> w;
  int n;
  Lookup(const Lattice& l,Path root,Path shared,Path stage,Path final):l(l),
    v(readbin<State>(shared/"representatives.bin")),shifts(readbin<uint8_t>(shared/"frames.bin")),
    chosen(readbin<int>(stage/"chosen.bin")),pos(v.size(),-1),labels(readbin<int>(stage/"cross.labels")),
    core(readbin<int>(root/"s4/cross.labels")),images(readbin<int>(root/"s4/images.bin")),
    w(readbin<I>(final/"cross.iw")){
    n=1+*std::max_element(core.begin(),core.end());
    require(v.size()==5435873&&shifts.size()==v.size()&&n==61932&&labels.size()==chosen.size()*64&&w.size()==12749573,"layout");
    for(size_t j=0;j<v.size();j++)v[j]=l.translate(v[j],shifts[j]);
    index=std::make_unique<OrbitTable>(v);
    for(int i=0;i<int(chosen.size());i++)pos[chosen[i]]=i;
  }
  State state(int a)const{
    int i=chosen[a/64];
    return l.translate(v[i],l.sum_t[a%64][l.minus_t[shifts[i]]]);
  }
  I get(const State& s) const{
    auto f=frame(l,s);
    int i=index->find(f.key);
    if(i<0)throw std::runtime_error("expected A3 parent");
    int t=l.sum_t[shifts[i]][l.minus_t[f.shift]];
    if(i<inner)return w[core[images[i*64+t]]];
    if(pos[i]<0)return 0;
    int j=labels[64*pos[i]+t];
    return j<0?0:w[n+j];
  }
};

// Each distinct last hop and each distinct ordered last pair is used once.
// Completing a length 4 or 5 word exhausts the paths back into A3.
void pull(const Lattice& l,const Lookup& prev,const WordFinder& finder,Candidate& c){
  std::vector<int> one,two;
  for(const auto& word:finder.find(c.x)){
    if(word.size()==4)one.insert(one.end(),word.begin(),word.end());
    for(int i=0;i<int(word.size());i++)for(int j=0;j<i;j++)
      two.push_back(word[i]*1280+word[j]);
  }
  auto unique=[](auto& a){std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());};
  unique(one);unique(two);
  if(one.empty())throw std::runtime_error("not a fourth-shell state");
  c.diag=l.diag16(add(c.x,l.curves[3]));
  Wide a=0,b=0,b3=0;
  for(auto i:one){
    auto y=add(c.x,neg(l.h[i].s));
    I v=prev.get(y)*l.h[i].c;
    a+=v;
    if(v){auto d=l.diag16(add(y,l.curves[3]));b+=Wide(v)*(d+c.diag);b3+=Wide(v)*d;}
  }
  for(int ij:two){
    int i=ij/1280,j=ij%1280;
    auto y=add(c.x,neg(add(l.h[i].s,l.h[j].s)));
    Wide term=Wide(prev.get(y))*l.h[i].c*l.h[j].c;
    b+=term*(i==j?1:2);
    if(std::binary_search(one.begin(),one.end(),i))b3+=term;
    if(i!=j&&std::binary_search(one.begin(),one.end(),j))b3+=term;
  }
  if(a<INT64_MIN||a>INT64_MAX||b<INT64_MIN||b>INT64_MAX)throw std::overflow_error("pull");
  if(b3<INT64_MIN||b3>INT64_MAX)throw std::overflow_error("b3");
  c.first=a;c.second=b;c.b3=b3;
}
#ifndef GUWEN_NO_SELECT_MAIN
int main(int argc,char**argv){
  if(argc!=8)return 1;
  Path root=argv[1],out=argv[5];
  I cutoff=std::stoll(argv[6]);int nt=std::stoi(argv[7]);
  Lattice l(root/"model4.dat");Point group(l,root);
  Lookup prev(l,root,argv[2],argv[3],argv[4]);
  ThreeStepFilter filter;filter.flags=readbin<U>(root/"s4/a3filter.bin");
  WordFinder finder(l,filter);
  std::vector<int> first(prev.w.size()-prev.n,-1),seeds;
  for(int i=0;i<int(prev.labels.size());i++){
    int j=prev.labels[i];if(j>=0&&first[j]<0)first[j]=i;
  }
  for(int i=0;i<int(first.size());i++)if(std::abs(prev.w[prev.n+i])*24>=cutoff){
    require(first[i]>=0,"missing representative");seeds.push_back(i);
  }
  std::sort(seeds.begin(),seeds.end(),[&](int a,int b){I x=std::abs(prev.w[prev.n+a]),y=std::abs(prev.w[prev.n+b]);return x==y?a<b:x>y;});
  std::vector<std::vector<Candidate>> local(nt);
  std::vector<State> parents(seeds.size());
  parallel(seeds.size(),nt,[&](size_t i,int id){
    auto s=parents[i]=prev.state(first[seeds[i]]);
    for(auto& h:l.h){
      I score=std::abs(prev.w[prev.n+seeds[i]]*h.c);
      if(score<cutoff)continue;
      auto x=add(s,h.s);
      if(filter.possible(l,x)&&prev.index->find(frame(l,x).key)>=0)continue;
      auto [key,m]=group.reduce(x);
      local[id].push_back({key,m,0,0,0,score,I(i)});
    }
  });
  save(out/"parents.bin",parents);
  std::vector<Candidate> a;
  for(auto& z:local)a.insert(a.end(),z.begin(),z.end());
  size_t total=a.size();
  std::sort(a.begin(),a.end(),[](const auto& x,const auto& y){
    if(!(x.x==y.x))return x.x<y.x;
    if(x.score!=y.score)return x.score>y.score;
    return x.parent<y.parent;
  });
  a.erase(std::unique(a.begin(),a.end(),[](auto& x,auto& y){return x.x==y.x;}),a.end());
  std::cerr<<"parent classes "<<seeds.size()<<" raw proposals "<<total<<" unique orbits "<<a.size()<<"\n";
  parallel(a.size(),nt,[&](size_t i,int){pull(l,prev,finder,a[i]);});
  save(out/"candidates.bin",a);
  std::ofstream f(out/"selection.txt");
  f<<cutoff<<" "<<seeds.size()<<" "<<total<<" "<<a.size()<<"\n";
  std::cerr<<"pulled first + second actions\n";
}

#endif
