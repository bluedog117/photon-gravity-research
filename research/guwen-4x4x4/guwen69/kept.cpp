// Exact mixed moments for the retained third-shell directions.
// Use the order of the input int32 labels (local to the third shell).
// L = 16 H - 7054 I. The last field is (L P_{<=3} L w)_x.
#define GUWEN_NO_SELECT_MAIN
#include "../guwen66/select.cpp"

int main(int argc,char**argv){
  if(argc!=8)return 1;
  Path root=argv[1],shared=argv[2],stage=argv[3],out=argv[5];
  int nt=std::stoi(argv[6]);require(nt>0,"threads");
  constexpr int shift=7054;
  Lattice l(root/"model4.dat"); Point sym(l,root);
  Lookup prev(l,root,shared,stage,argv[4]);
  auto ids=readbin<int>(argv[7]);
  require(!ids.empty(),"empty label list");
  std::vector<Candidate> basis(ids.size());
  std::vector<int> pads,rows;
  {
    auto diag=readbin<int>(stage/"cross.diag");
    std::vector<int> code(prev.w.size()-prev.n,-1),seen(ids.size());
    for(size_t k=0;k<ids.size();k++){
      int j=ids[k];
      require(j>=0&&code.at(j)<0,"duplicate or invalid label");
      code[j]=int(k);
    }
    for(int a=0;a<int(prev.labels.size());a++){
      int j=prev.labels[a];if(j<0||code[j]<0)continue;
      int k=code[j];int pad=64*prev.chosen[a/64]+a%64;
      pads.push_back(pad);rows.push_back(k);
      if(!seen[k]++){
        auto [key,m]=sym.reduce(prev.state(a));
        int d=l.diag16(add(key,l.curves[3]))-shift;
        I v=prev.w[prev.n+j];
        require(prev.get(key)==v && diag.at(j)-shift==d,"old row identity");
        basis[k]={key,m,d,0,0,-3,v,0};
        for(auto& op:sym.op){
          auto f=frame(l,op(key));
          int i=prev.index->find(f.key);
          require(i>=inner&&prev.pos[i]>=0,"old orbit closure");
          int t=l.sum_t[prev.shifts[i]][l.minus_t[f.shift]];
          require(prev.labels.at(64*prev.pos[i]+t)==j,"old point label");
        }
      }
    }
    for(size_t i=0;i<ids.size();i++)
      require(seen[i]>0&&seen[i]==basis[i].mult,"orbit size");
  }
  std::cerr<<"retained shell: "<<pads.size()<<" configurations -> "<<ids.size()<<" classes\n";
  auto ptr=readbin<int>(root/"s4/ptr.bin");
  auto edges=readbin<Parent>(root/"s4/parents.bin");
  auto sp=readbin<int>(stage/"sameptr.bin");
  auto same=readbin<Parent>(stage/"same.bin");
  auto move=[&](int p,int t){return p/64*64+l.sum_t[p%64][t];};
  auto inner_w=[&](int p){return prev.w[prev.core[prev.images[p]]];};
  auto third_w=[&](int p){int j=prev.labels[p];return j<0?I(0):prev.w[prev.n+j];};
  // Compute the hopping-only action on every core row.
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
  std::map<State,int> hop;
  for(int i=0;i<1280;i++){back.push_back(neg(l.h[i].s));hop.emplace(l.h[i].s,i);}
  require(hop.size()==1280,"duplicate hop");
  std::vector<int> inverse;
  for(auto& x:back)inverse.push_back(hop.at(x));

  parallel(basis.size(),nt,[&](size_t k,int){
    auto& b=basis[k];
    std::array<State,1280> y;
    std::array<int,1280> index;
    std::vector<int> core,third;
    Wide first=Wide(b.diag)*b.parent,dt=0;
    for(int i=0;i<1280;i++){
      y[i]=add(b.x,back[i]);
      int p=index[i]=filter.possible(l,y[i])?locate(y[i]):-1;
      if(p<0)continue;
      (p<64*inner?core:third).push_back(i);
      I v=prev.get(y[i]);
      first+=Wide(l.h[i].c)*v;
      if(v)dt+=Wide(l.h[i].c)*(l.diag16(add(y[i],l.curves[3]))-shift)*v;
    }
    // D^2 w + D T w + T D w is included once in both contractions.
    Wide total=first*b.diag+dt,low=total;
    // Ordered pairs with a core neighbor in either order. The projected
    // contraction only includes orders whose first inverse hop stays in A3.
    for(int i:core){
      Wide z=Wide(l.h[i].c)*tw[prev.images[index[i]]];
      low+=z;total+=2*z;
      for(int j:core)total-=Wide(l.h[i].c)*l.h[j].c*prev.get(add(y[i],back[j]));
      for(int j:third)low+=Wide(l.h[i].c)*l.h[j].c*prev.get(add(y[i],back[j]));
    }
    auto in_core=[&](int i){return index[i]>=0&&index[i]<64*inner;};
    // Cancelling inverse pairs return to x. Count each allowed ORDER
    // explicitly because the last two summands of a short word may cancel.
    // Leave pairs with a core neighbor to the preceding sum.
    for(int i=0;i<1280;i++){
      int j=inverse[i];
      if(in_core(i)||in_core(j))continue;
      Wide z=Wide(l.h[i].c)*l.h[j].c*b.parent;
      total+=z;if(index[i]>=0)low+=z;
    }
    // Other pairs reaching support give a length-four or length-five
    // word. A cancelling pair spanning one hop and a remaining summand
    // would make the other hop reach the core, already handled above.
    std::vector<int> pairs;
    for(auto& word:finder.find(b.x)){
      for(int a=0;a<int(word.size());a++){
        int i=word[a];if(in_core(i))continue;
        for(int j=0;j<a;j++){
          int v=word[j];
          if(!in_core(v)&&v!=inverse[i])pairs.push_back(1280*i+v);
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
  for(size_t k=0;k<pads.size();k++){
    int i=pads[k]/64,t=pads[k]%64;
    auto& b=basis[rows[k]];
    Wide first=Wide(b.parent)*b.diag;
    for(int j=ptr[i];j<ptr[i+1];j++)first+=Wide(edges[j].c)*inner_w(move(edges[j].pad,t));
    for(int j=sp[i];j<sp[i+1];j++)first+=Wide(same[j].c)*third_w(move(same[j].pad,t));
    require(first==b.first,"first action mismatch");
  }
  std::cerr<<"all physical first actions matched\n";
  int n=std::min<int>(32,basis.size());
  std::vector<int> sample(n);
  for(int j=0;j<n;j++)sample[j]=j*(basis.size()-1)/std::max(1,n-1);
  // Direct ordered inverse scan without the filter or short-word list.
  std::atomic<int> job{0};std::vector<std::thread> jobs;
  for(int t=0;t<nt;t++)jobs.emplace_back([&]{
    for(int j=job++;j<n;j=job++){
      auto& b=basis[sample[j]];
      Wide f=Wide(b.diag)*b.parent,s=f*b.diag,p=s;
      for(auto& h:l.h){
        auto y=add(b.x,neg(h.s));
        bool inside=locate(y)>=0;
        if(inside){
          Wide v=Wide(h.c)*prev.get(y);
          f+=v;v*=l.diag16(add(y,l.curves[3]))-shift+b.diag;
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
  save(out/"kept.bin",basis);
  std::ofstream log(out/"keptcheck.txt");
  log<<pads.size()<<" "<<basis.size()<<" "<<n<<"\n";
  for(int i:sample){
    auto& b=basis[i];
    log<<i<<" "<<ids[i]<<" "<<b.mult<<" "<<b.diag<<" "<<b.first<<" "<<b.second<<" "<<b.b3<<" "<<b.parent<<"\n";
  }
  log.close();require(bool(log),"write checks");
  std::cerr<<n<<" ordered double scans matched\n";
}
