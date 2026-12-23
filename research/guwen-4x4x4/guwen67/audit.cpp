// Independent through-shell-three check of the updated physical wavefunction.
// Locate every fourth-to-third neighbor by a full inverse one-hop scan, then
// expand it in the original translation basis. No short word classification.
#include "../guwen66/channel.hpp"
#include "full.hpp"

int main(int argc,char**argv){
  if(argc!=7)return 1;
  Path root=argv[1],shared=argv[2],stage=argv[3],final=argv[4],out=argv[5];
  int nt=std::stoi(argv[6]);
  Lattice l(root/"model4.dat");Point group(l,root);
  auto chosen=readbin<int>(stage/"chosen.bin");
  auto labels=readbin<int>(stage/"cross.labels");
  auto old=readbin<int>(root/"s4/cross.labels");
  auto iw=readbin<I>(final/"cross.iw");
  auto data=readbin<Candidate>(out/"basis.bin");
  auto u=readbin<I>(out/"joint.iw");
  std::vector<int> pos(5435873,-1);
  for(int i=0;i<int(chosen.size());i++)pos.at(chosen[i])=i;
  std::vector<I> updates(pos.size()*64);U cursor=0;
  // Keep the largest unrepresented third-shell rows, excluding any rows
  // barred by the old center-separation test. Retain complete magnitude ties.
  std::vector<bool> forbidden(updates.size());
  std::vector<std::pair<I,int>> top;
  constexpr size_t limit=1000000;
  top.reserve(limit*2);
  Wide blocked=0;U nskip=0,allowed=0;
  I floor=0;
  {
    auto basis=readbin<State>(shared/"representatives.bin");
    auto shift=readbin<uint8_t>(shared/"frames.bin");
    auto image=readbin<int>(root/"s4/images.bin");
    ThreeStepFilter filter;
    for(size_t i=0;i<basis.size();i++){
      filter.insert(l,basis[i]);basis[i]=l.translate(basis[i],shift[i]);
    }
    OrbitTable index(basis);
    auto locate=[&](State y){
      auto f=frame(l,y);
      int j=index.find(f.key);
      if(j<0)return -1;
      return 64*j+l.sum_t[shift[j]][l.minus_t[f.shift]];
    };
    for(auto x:readbin<State>(shared/"cross.omit")){
      int pad=locate(x);
      require(pad>=inner*64&&!forbidden.at(pad),"bad exclusion");
      forbidden[pad]=true;
    }
    std::set<int> changed;
    for(size_t i=0;i<data.size();i++)if(data[i].score<0){
      int pad=locate(data[i].x);
      require(pad>=0,"missing inner state");
      int a=pad/64<inner?old.at(image.at(pad)):61932+labels.at(pos.at(pad/64)*64+pad%64);
      require(changed.insert(a).second&&iw.at(a)==data[i].parent,"inner identity");
      iw[a]+=u[i];
    }
    save(out/"updated.iw",iw);
    std::vector<U> counts(nt);
    parallel(data.size(),nt,[&](size_t i,int id){
      if(data[i].score<0)return;
      auto& x=data[i].x;
      std::vector<State> orbit;
      std::vector<int> ops;
      for(int j=0;j<16;j++){
        auto y=group.op[j](x);
        if(std::find(orbit.begin(),orbit.end(),y)==orbit.end()){
          orbit.push_back(y);ops.push_back(j);
        }
      }
      if(orbit.size()!=size_t(data[i].mult)||locate(x)>=0)throw std::runtime_error("unexpected shell");
      for(auto& h:l.h){
        auto y=add(x,h.s);
        if(!filter.possible(l,y)||locate(y)<0)continue;
        for(int p:ops){
          int pad=locate(group.op[p](y));
          if(pad<64*inner)throw std::runtime_error("bad third row");
          __atomic_fetch_add(&updates[pad],h.c*u[i],__ATOMIC_RELAXED);counts[id]++;
        }
      }
    });
    cursor=std::accumulate(counts.begin(),counts.end(),U(0));
  }
  Action act(l,root/"s4");
  require(act.check_rows()==1382,"original rows");
  auto ptr=readbin<int>(stage/"sameptr.bin");
  auto same=readbin<Parent>(stage/"same.bin");
  auto diag=readbin<int>(stage/"cross.diag");
  std::vector<I> core,pad,tail(labels.size()),h2(raw2);
  for(int i:old)core.push_back(iw[i]);
  for(int j:act.image)pad.push_back(core[j]);
  for(size_t i=0;i<labels.size();i++)if(labels[i]>=0)tail[i]=iw[61932+labels[i]];
  for(int i=0;i<inner;i++)for(U m=act.shifts[i];m;m&=m-1){
    int g=__builtin_ctzll(m),r=act.image[64*i+g];
    I h=core[r]*act.diag[r][2];
    for(int j=act.ptr[i];j<act.ptr[i+1];j++)h+=act.edges[j].c*core[act.source(act.edges[j],g)];
    h2[r]=h;
  }
  for(size_t a=0;a<chosen.size();a++){
    int i=chosen[a];
    for(int j=act.ptr[i];j<act.ptr[i+1];j++)for(int t=0;t<64;t++){
      auto e=act.edges[j];h2[act.source(e,t)]+=e.c*tail[64*a+t];
    }
  }
  Wide n=0,a=0,b=0,miss=0,cross=0;
  auto row=[&](I w,I h){n+=Wide(w)*w;a+=Wide(w)*h;b+=Wide(h)*h;};
  for(int j=0;j<raw2;j++)row(core[j],h2[j]);

  for(size_t i=inner;i<act.shifts.size();i++){
    I block[64]={};
    for(int j=act.ptr[i];j<act.ptr[i+1];j++){
      auto e=act.edges[j];
      for(int t=0;t<64;t++)block[t]+=e.c*pad[e.pad/64*64+l.sum_t[t][e.pad%64]];
    }
    for(int j=ptr[i];j<ptr[i+1];j++){
      auto e=same[j];
      for(int t=0;t<64;t++)block[t]+=e.c*tail[e.pad/64*64+l.sum_t[t][e.pad%64]];
    }
    for(int t=0;t<64;t++)block[t]+=updates[i*64+t];
    for(int t=0;t<64;t++){
      int j=pos[i]*64+t;
      if(j>=0&&labels[j]>=0)row(tail[j],block[t]+tail[j]*diag[labels[j]]);
      else {
        int pad=int(64*i+t);
        Wide value=Wide(block[t])*block[t];
        miss+=value;
        if(forbidden[pad]){blocked+=value;nskip++;continue;}
        require(j<0,"masked row outside forbidden set");
        allowed++;
        I mag=std::abs(block[t]);
        if(mag>floor){
          top.push_back({mag,pad});
          if(top.size()==2*limit){
            std::nth_element(top.begin(),top.begin()+limit,top.end(),std::greater<>());
            floor=top[limit].first;top.resize(limit);
          }
        }
      }
    }
  }

  auto m=act.midpoints((root/"records/distances8.txt.words").string());
  require(m.size()==40,"midpoints");
  for(auto& x:m)cross+=Wide(act.hopping(x,core))*act.hopping(add(l.curves[3],neg(x)),core);
  std::ofstream f(out/"through3.txt");
  for(auto v:{n,a,b,miss,cross,Wide(cursor)})f<<decimal(v)<<"\n";
  require(nskip==U(std::count(forbidden.begin(),forbidden.end(),true))&&blocked>=cross,"exclusions");
  std::sort(top.begin(),top.end(),std::greater<>());
  if(top.size()>limit)floor=top[limit].first;
  while(!top.empty()&&top.back().first<=floor)top.pop_back();
  std::ofstream ranking(out/"ranking.txt");
  ranking<<allowed<<" "<<nskip<<" "<<decimal(miss-blocked)<<" "<<decimal(blocked-cross)<<" "<<floor<<"\n";
  for(auto [mag,pad]:top)ranking<<pad<<" "<<mag<<"\n";
  require(bool(ranking),"ranking output");
  std::cerr<<"checked all through-third rows with "<<cursor<<" fourth-to-third edges\n";
}
