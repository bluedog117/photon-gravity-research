// Exact integer action up to and including all third-shell rows.
#include "common.hpp"
#include "full.hpp"
struct Moments{
  Wide n=0,a=0,b=0,miss=0,cross=0;
  void included(I w,I h){n+=Wide(w)*w;a+=Wide(w)*h;b+=Wide(h)*h;}
};
void evaluate(const Action& act,const Path& root,const Path& out,int k,const std::string& witness){
  auto& l=act.l;auto tag=tags[k];
  auto chosen=readbin<int>(out/"chosen.bin");
  auto sp=readbin<int>(out/"sameptr.bin");
  auto same=readbin<Parent>(out/"same.bin");
  auto old=readbin<int>(root/"s4"/(tag+".labels"));
  int n0=*std::max_element(old.begin(),old.end())+1;
  auto labels=readbin<int>(out/(tag+".labels"));
  auto iw=readbin<I>(out/(witness+".iw"));
  auto diag=readbin<int>(out/(tag+".diag"));
  require(iw.size()==n0+diag.size()&&labels.size()==chosen.size()*64,"layout");
  for(I v:iw)require(v>=-(I(1)<<45)&&v<=(I(1)<<45),"integer range");
  std::vector<I> w2,h2,w3(labels.size()),pad;
  for(int j:old)w2.push_back(iw[j]);
  for(int j:act.image)pad.push_back(w2[j]);
  for(size_t i=0;i<labels.size();i++)if(labels[i]>=0)w3[i]=iw[n0+labels[i]];
  save(out/(witness+".raw3"),w3);
  h2.resize(raw2);
  for(int i=0;i<inner;i++)for(U m=act.shifts[i];m;m&=m-1){
    int g=__builtin_ctzll(m),r=act.image[64*i+g];
    I h=w2[r]*act.diag[r][k];
    for(int j=act.ptr[i];j<act.ptr[i+1];j++){
      auto e=act.edges[j];h+=e.c*w2[act.source(e,g)];
    }
    h2[r]=h;
  }
  std::vector<int> pos(act.shifts.size(),-1);
  for(int i=0;i<int(chosen.size());i++){
    int o=chosen[i];pos[o]=i;
    for(int j=act.ptr[o];j<act.ptr[o+1];j++){
      auto e=act.edges[j];
      for(int t=0;t<64;t++)h2[act.source(e,t)]+=e.c*w3[64*i+t];
    }
  }
  Moments s;
  for(int i=0;i<raw2;i++)s.included(w2[i],h2[i]);
  for(size_t i=inner;i<act.shifts.size();i++){
    I row[64]={};
    auto append=[&](Parent e,const I* src){
      auto v=src+e.pad/64*64;auto p=l.sum_t[e.pad%64];
      for(int t=0;t<64;t++)row[t]+=e.c*v[p[t]];
    };
    for(int j=act.ptr[i];j<act.ptr[i+1];j++)append(act.edges[j],pad.data());
    for(int j=sp[i];j<sp[i+1];j++)append(same[j],w3.data());
    for(int t=0;t<64;t++){
      int a=pos[i]*64+t;
      if(a>=0&&labels[a]>=0)s.included(w3[a],row[t]+diag[labels[a]]*w3[a]);
      else s.miss+=Wide(row[t])*row[t];
    }
  }
  if(k==2){
    auto shared=act.midpoints((root/"records/distances8.txt.words").string());
    require(shared.size()==40,"cross overlap count");
    for(auto& u:shared)s.cross+=Wide(act.hopping(u,w2))*act.hopping(add(l.curves[3],neg(u)),w2);
  }
  require(s.n>0&&s.n<(Wide(1)<<91)&&s.b>0&&s.miss>=s.cross,"moment bound");
  std::ofstream f(out/(witness+".moments"));
  f<<decimal(s.n)<<" "<<decimal(s.a)<<" "<<decimal(s.b)<<" "<<decimal(s.miss)<<" "<<decimal(s.cross)<<"\n";
  f.close();require(bool(f),"moment write");
  std::cerr<<witness<<" through third shell complete\n";
}
int main(int argc,char**argv){
  if(argc!=3&&argc!=4)return 1;
  Path root=argv[1],out=argv[2];Lattice l(root/"model4.dat"); Action act(l,root/"s4");
  require(act.check_rows()==1382,"parent sample");
  if(argc==4){
    require(std::string(argv[3])=="cross_damped","unknown witness");
    evaluate(act,root,out,2,argv[3]);
  }else for(int k=0;k<3;k++)evaluate(act,root,out,k,tags[k]);
}
