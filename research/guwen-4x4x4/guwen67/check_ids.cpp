// Direct source-ID audit independent of the target sorting.
#include "pack.hpp"
int main(int argc,char**argv){
  if(argc!=4)return 1;
  Path root=argv[1],dir=argv[2];Lattice l(root/"model4.dat");Point sym(l,root);
  Project proj(std::stoull(argv[3]));
  auto basis=readbin<Candidate>(dir/"basis.bin");auto degree=readbin<int>(dir/"degree.bin");
  std::vector<U> seen(basis.size()*20);
  std::vector<U> a(1<<18);
  U checked=0,all=0,high=0,checkedHigh=0;
  for(int j=0;j<bins;j++){
    std::ifstream f(bucket(dir,j),std::ios::binary);require(bool(f),"open");
    while(f){
      f.read((char*)a.data(),a.size()*8);
      require(f.gcount()%8==0,"truncated row");
      for(int t=0;t<f.gcount()/8;t++){
        U v=a[t];uint32_t code=uint32_t(v);int i=code/1281,h=code%1281;
        if(h>=1280||size_t(i)>=basis.size())throw std::runtime_error("ID");
        U& m=seen[20*i+h/64];U bit=U(1)<<(h%64);
        if(m&bit)throw std::runtime_error("duplicate ID");
        m|=bit;high+=code>>31;all++;
        if(!t){
          auto x=add(basis[i].x,l.h[h].s);
          U best=0;int arg=0,ties=0;
          for(int p=0;p<16;p++){
            U hsh=proj(sym.op[p](x)).hash();
            if(hsh>best){best=hsh;arg=p;ties=0;}
            ties+=(hsh==best);
          }
          U z=(best^(best>>30))*0x94d049bb133111ebULL;
          require(int(z&(bins-1))==j&&(z>>header)==(v>>header)&&int((v>>32)&15)==arg
                  &&((v>>36)&1)==U(ties>1),"incorrect target fingerprint");
          checked++;checkedHigh+=code>>31;
        }
      }
    }
    require(f.eof(),"read");
  }
  for(size_t i=0;i<degree.size();i++){
    int got=0;
    for(int k=0;k<20;k++)got+=pc(seen[20*i+k]);
    require(got==degree[i],"degree mismatch");
  }
  std::ofstream log(dir/"ids.txt");log<<all<<" "<<high<<" "<<checked<<" "<<checkedHigh<<"\n";
  std::cerr<<"distinct IDs "<<all<<" high "<<high<<" checked "<<checked<<" high checked "<<checkedHigh<<"\n";
}
