// Independent through-shell-three check of the updated physical wavefunction.
// Locate every fourth-to-third neighbor by a full inverse one-hop scan, then
// expand it in the original translation basis. No short word classification.
#include "channel.hpp"
#include "full.hpp"
struct Term{int pad;I v;bool operator<(const Term& b)const{return pad<b.pad;}};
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
  std::vector<Term> updates;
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
    std::set<int> changed;
    for(size_t i=0;i<data.size();i++)if(data[i].score<0){
      int pad=locate(data[i].x);
      require(pad>=0,"missing inner state");
      int a=pad/64<inner?old.at(image.at(pad)):61932+labels.at(pos.at(pad/64)*64+pad%64);
      require(changed.insert(a).second&&iw.at(a)==data[i].parent,"inner identity");
      iw[a]+=u[i];
    }
    save(out/"updated.iw",iw);
    std::vector<std::vector<Term>> local(nt);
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
          local[id].push_back({pad,h.c*u[i]});
        }
      }
    });
    size_t count=0;for(auto& z:local)count+=z.size();updates.reserve(count);
    for(auto& z:local)updates.insert(updates.end(),z.begin(),z.end());
    std::sort(updates.begin(),updates.end());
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
  size_t cursor=0;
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
    while(cursor<updates.size()&&size_t(updates[cursor].pad/64)==i){
      auto e=updates[cursor++];block[e.pad%64]+=e.v;
    }
    for(int t=0;t<64;t++){
      int j=pos[i]*64+t;
      if(j>=0&&labels[j]>=0)row(tail[j],block[t]+tail[j]*diag[labels[j]]);
      else miss+=Wide(block[t])*block[t];
    }
  }
  require(cursor==updates.size(),"updates");
  auto m=act.midpoints((root/"records/distances8.txt.words").string());
  require(m.size()==40,"midpoints");
  for(auto& x:m)cross+=Wide(act.hopping(x,core))*act.hopping(add(l.curves[3],neg(x)),core);
  std::ofstream f(out/"through3.txt");
  for(auto v:{n,a,b,miss,cross,Wide(cursor)})f<<decimal(v)<<"\n";
  std::cerr<<"checked all through-third rows with "<<cursor<<" fourth-to-third edges\n";
}
