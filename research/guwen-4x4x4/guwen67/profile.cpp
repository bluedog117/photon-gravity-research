// Split ||(H-E)v||^2 into the changed and unchanged portions of each shell.
// Store unshifted integer moments so the subtractions are exact in profile.py.
#include "../guwen66/channel.hpp"
struct Part {
  Wide n=0,a=0,b=0;
  void add(I m, I w, Wide h){n+=Wide(m)*w*w;a+=Wide(m)*w*h;b+=m*h*h;}
  void print()const {std::cout<<decimal(n)<<" "<<decimal(a)<<" "<<decimal(b)<<"\n";}
};
int main(int argc,char**argv){
  if(argc!=4)return 1;
  Path core=Path(argv[1])/"s4", stage=Path(argv[2])/"b3000000", dir=Path(argv[3])/"joint";
  auto w=readbin<I>(dir/"updated.iw");
  auto label=readbin<int>(core/"cross.labels");
  auto count=readbin<int>(stage/"cross.counts");
  using Row=std::array<int,3>;
  auto diag=readbin<Row>(core/"diag.bin");
  const int nc=*std::max_element(label.begin(),label.end())+1;
  require(nc==61932&&w.size()==nc+count.size()&&label.size()==diag.size(),"sizes");
  std::vector<Wide> total(nc);std::vector<int> mult(nc);
  for(size_t k=0;k<label.size();++k){
    int j=label[k];mult.at(j)++;total[j]+=Wide(diag[k][2])*w[j];
  }
  for(auto [i,j,v]:readbin<Row>(core/"T.bin"))total.at(label.at(i))+=Wide(w[label.at(j)])*v;
  std::ifstream in(stage/"cross.coo",std::ios::binary);
  std::vector<Row> buf(1<<16);
  while(in){
    in.read((char*)buf.data(),buf.size()*sizeof(Row));
    require(in.gcount()%sizeof(Row)==0,"truncated coo");
    for(size_t j=0;j<in.gcount()/sizeof(Row);j++){
      auto [i,z,v]=buf[j];
      if(z<nc)total.at(z)+=Wide(w.at(nc+i))*v*count.at(i);
    }
  }
  require(in.eof(),"coo error");
  Part all;
  for(int j=0;j<nc;j++){
    require(mult[j]>0&&total[j]%mult[j]==0,"core symmetry");
    all.add(mult[j],w[j],total[j]/mult[j]);
  }
  all.print();
  auto b=readbin<Candidate>(dir/"basis.bin");
  auto u=readbin<I>(dir/"joint.iw");
  require(b.size()==u.size(),"increments");
  std::vector<Wide> h(u.size());
  for(size_t i=0;i<u.size();i++)h[i]=b[i].first+Wide(b[i].diag)*u[i]+7054*Wide(u[i]+b[i].parent);
  auto r=readbin<int>(dir/"rows.bin");
  for(size_t j=0;j<r.size();){
    int len=r.at(j),t=r.at(j+3);
    require(len>=1&&len<=1280&&j+4+2*len<=r.size(),"near row");
    if(t>=0){
      require(r[j+1]==b.at(t).mult,"multiplicity");
      for(int a=0;a<len;a++)h[t]+=Wide(r[j+5+2*a])*u.at(r[j+4+2*a]);
    }
    j+=4+2*len;
  }
  Part p[3];
  for(size_t i=0;i<u.size();i++){
    int k=b[i].score<0?-b[i].score-2:2;
    require(k>=0&&k<3,"category");
    p[k].add(b[i].mult,b[i].parent+u[i],h[i]);
  }
  for(auto& x:p)x.print();
}
