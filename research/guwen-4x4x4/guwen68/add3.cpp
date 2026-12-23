// Add previously unrepresented third-shell point orbits. All amplitudes use
// the round-65 parent and L = 16 H - 7054 I. Only the last column has a
// projection on the intermediate state, b3 = L P_{<=3} L w.
#define GUWEN_NO_SELECT_MAIN
#include "../guwen66/select.cpp"

int main(int argc,char**argv){
  if(argc!=8)return 1;
  Path root=argv[1],shared=argv[2],stage=argv[3],out=argv[5];
  int nt=std::stoi(argv[6]);require(nt>0,"threads");
  const int shift=7054;
  Lattice l(root/"model4.dat"); Point sym(l,root);
  Lookup prev(l,root,shared,stage,argv[4]);
  auto pads=readbin<int>(argv[7]);
  require(!pads.empty(),"empty ranking");
  std::vector<Candidate> basis;
  std::vector<int> row(pads.size()),seen,leader;
  {
    std::unordered_set<State,Hash> omit;
    for(auto x:readbin<State>(shared/"cross.omit"))omit.insert(x);
    std::unordered_map<State,int,Hash> ids;
    std::vector<bool> visited(prev.v.size()*64);
    for(size_t k=0;k<pads.size();k++){
      int pad=pads[k],i=pad/64;
      require(i>=inner&&!visited.at(pad)&&prev.pos.at(i)<0,"duplicate or represented pad");
      visited[pad]=true;
      auto x=l.translate(prev.v[i],l.sum_t[pad%64][l.minus_t[prev.shifts[i]]]);
      require(!omit.count(x)&&prev.get(x)==0,"center separation or support");
      auto f=frame(l,x);
      require(f.stabilizer==1&&prev.v[i]==f.key&&l.sum_t[prev.shifts[i]][l.minus_t[f.shift]]==pad%64,"pad round trip");
      auto [key,m]=sym.reduce(x);
      auto item=ids.emplace(key,int(basis.size()));
      if(item.second){
        int d=l.diag16(add(key,l.curves[3]))-shift;
        basis.push_back({key,m,d,0,0,-3,0,0});
        seen.push_back(0);leader.push_back(pad);
      }
      int a=row[k]=item.first->second;
      require(basis[a].mult==m,"orbit multiplicity");
      seen[a]++;
    }
  }
  for(size_t i=0;i<seen.size();i++)require(seen[i]==basis[i].mult,"incomplete symmetry orbit");
  std::cerr<<"eligible third shell: "<<pads.size()<<" configurations -> "<<basis.size()<<" orbits\n";
  auto ptr=readbin<int>(root/"s4/ptr.bin");
  auto edges=readbin<Parent>(root/"s4/parents.bin");
  auto sp=readbin<int>(stage/"sameptr.bin");
  auto same=readbin<Parent>(stage/"same.bin");
  auto move=[&](int p,int t){return p/64*64+l.sum_t[p%64][t];};
  auto inner_w=[&](int p){return prev.w[prev.core[prev.images[p]]];};
  auto third_w=[&](int p){int j=prev.labels[p];return j<0?I(0):prev.w[prev.n+j];};
  // Compute T w on every raw core row directly from the old graph.
  std::vector<I> tw(raw2);
  for(auto [i,j,c]:readbin<std::array<int,3>>(root/"s4/T.bin"))tw[i]+=c*prev.w[prev.core[j]];
  for(size_t a=0;a<prev.chosen.size();a++){
    int i=prev.chosen[a];
    for(int j=ptr[i];j<ptr[i+1];j++){
      auto e=edges[j];
      for(int t=0;t<64;t++)tw[prev.images[move(e.pad,t)]]+=e.c*third_w(64*a+t);
    }
  }
  ThreeStepFilter filter;filter.flags=readbin<U>(root/"s4/a3filter.bin");
  WordFinder finder(l,filter);
  auto locate=[&](const State& z){
    auto f=frame(l,z);int i=prev.index->find(f.key);
    return i<0?-1:i*64+l.sum_t[prev.shifts[i]][l.minus_t[f.shift]];
  };
  std::vector<State> back;
  for(auto& h:l.h)back.push_back(neg(h.s));
  parallel(basis.size(),nt,[&](size_t k,int){
    auto& b=basis[k];
    std::array<State,1280> y;
    std::array<int,1280> index;
    std::vector<int> core,third;
    Wide first=0,dt=0,total=0,low=0;
    for(int i=0;i<1280;i++){
      y[i]=add(b.x,back[i]);
      int p=index[i]=filter.possible(l,y[i])?locate(y[i]):-1;
      if(p<0)continue;
      (p<64*inner?core:third).push_back(i);
      I v=prev.get(y[i]);
      first+=Wide(l.h[i].c)*v;
      if(v)dt+=Wide(l.h[i].c)*(l.diag16(add(y[i],l.curves[3]))-shift)*v;
    }
    // All ordered pairs with at least one hop reaching the core. In low,
    // only the FIRST hop is constrained to lie at distance <= 3.
    total=low=first*b.diag+dt;
    for(int i:core){
      Wide z=Wide(l.h[i].c)*tw[prev.images[index[i]]];
      low+=z;total+=2*z;
      for(int j:core)total-=Wide(l.h[i].c)*l.h[j].c*prev.get(add(y[i],back[j]));
      for(int j:third)low+=Wide(l.h[i].c)*l.h[j].c*prev.get(add(y[i],back[j]));
    }
    // Other nonzero two-hop terms end at distance 2 or 3, hence produce
    // a word of length 4 or 5. A missing length-5 word with a cancelling
    // pair either ends at x (w[x]=0) or has a hop to the core (above).
    std::vector<int> pairs;
    for(auto& word:finder.find(b.x)){
      for(int a=0;a<int(word.size());a++){
        int i=word[a];if(index[i]>=0&&index[i]<64*inner)continue;
        for(int j=0;j<a;j++){
          int h=word[j];if(index[h]<0||index[h]>=64*inner)pairs.push_back(1280*i+h);
        }
      }
    }
    std::sort(pairs.begin(),pairs.end());
    pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
    for(int code:pairs){
      int i=code/1280,j=code%1280;
      Wide z=Wide(l.h[i].c)*l.h[j].c*prev.get(add(y[i],back[j]));
      total+=(i==j?1:2)*z;
      low+=(int(index[i]>=0)+int(i!=j&&index[j]>=0))*z;
    }
    for(Wide v:{first,total,low})if(v<INT64_MIN||v>INT64_MAX)throw std::overflow_error("row action");
    b.first=first;b.second=total;b.b3=low;
  });
  // Independent check of every physical first action against prebuilt edges.
  for(size_t k=0;k<pads.size();k++){
    int i=pads[k]/64,t=pads[k]%64;
    Wide first=0;
    for(int j=ptr[i];j<ptr[i+1];j++)first+=Wide(edges[j].c)*inner_w(move(edges[j].pad,t));
    for(int j=sp[i];j<sp[i+1];j++)first+=Wide(same[j].c)*third_w(move(same[j].pad,t));
    require(first==basis[row[k]].first,"first action mismatch");
  }
  std::cerr<<"all physical first actions matched\n";
  int samples=std::min<int>(32,basis.size());
  std::vector<int> ids(samples);
  for(int j=0;j<samples;j++)ids[j]=j*(basis.size()-1)/std::max(1,samples-1);
  // Separate ordered double scan: no filter, word or stored graph needed.
  std::atomic<int> job{0};
  std::vector<std::thread> jobs;
  for(int t=0;t<nt;t++)jobs.emplace_back([&]{
    for(int j=job++;j<samples;j=job++){
      auto& b=basis[ids[j]];
      Wide f=0,s=0,p=0;
      for(auto& h:l.h){
        auto y=add(b.x,neg(h.s));
        bool inside=locate(y)>=0;
        if(inside){
          Wide v=Wide(h.c)*prev.get(y);
          f+=v;
          v*=l.diag16(add(y,l.curves[3]))-shift+b.diag;
          s+=v;p+=v;
        }
        for(auto& g:l.h){
          auto z=add(y,neg(g.s));
          if(locate(z)<0)continue;
          Wide v=Wide(h.c)*g.c*prev.get(z);
          s+=v;if(inside)p+=v;
        }
      }
      require(f==b.first&&s==b.second&&p==b.b3,"ordered pull mismatch");
    }
  });
  for(auto& job:jobs)job.join();
  save(out/"add3.bin",basis);
  save(out/"add3map.bin",row);
  std::ofstream log(out/"add3check.txt");
  log<<pads.size()<<" "<<basis.size()<<" "<<samples<<"\n";
  for(int i:ids){
    auto& b=basis[i];
    log<<i<<" "<<leader[i]<<" "<<b.mult<<" "<<b.diag<<" "<<b.first<<" "<<b.second<<" "<<b.b3<<"\n";
  }
  log.close();require(bool(log),"write checks");
  std::cerr<<samples<<" ordered double scans matched\n";
}
