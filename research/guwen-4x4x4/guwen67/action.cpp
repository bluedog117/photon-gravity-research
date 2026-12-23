// Evaluate Q^T Q x in shell five, and independently accumulate ||Qx||^2.
// Q is the full one-step image of the fourth-shell increment in 16H units.
#include "pack.hpp"
int main(int argc,char**argv){
  if(argc<4)return 1;
  Path dir=argv[1];int nt=std::stoi(argv[2]);
  auto basis=readbin<Candidate>(dir/"basis.bin");
  auto near=readbin<Diag>(dir/"single.bin");
  auto single=readbin<I>(dir/"single5.bin");
  auto degree=readbin<int>(dir/"degree.bin");
  int n=basis.size();std::vector<int> mult(n);
  for(int i=0;i<n;i++){
    mult[i]=basis[i].mult;
    if(basis[i].score<0)require(degree[i]==0&&single[i]==0,"wrong source");
  }
  std::vector<Candidate>().swap(basis);
  const int c[4]={-24,-6,-3,3};
  int runs=argc-3;
  std::vector<std::vector<I>> x;
  std::vector<std::vector<std::vector<I>>> local(nt);
  std::vector<std::vector<Wide>> terms(nt,std::vector<Wide>(runs));
  for(int r=0;r<runs;r++){
    x.push_back(readbin<I>(dir/(std::string(argv[r+3])+".iw")));
    require(int(x.back().size())==n,"coefficient length");
    for(int i=0;i<n;i++)if(degree[i]>0)require(std::abs(x.back()[i])<(1LL<<32),"fourth coefficient");
  }
  std::vector<U> count(nt),rows(nt);
  std::atomic<int> next{0};std::vector<std::thread> jobs;
  for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
    local[id].resize(runs,std::vector<I>(n));
    for(int j=next++;j<bins;j=next++){
      auto data=readbin<uint32_t>(dir/("row5_"+std::to_string(j)+".bin"));
      count[id]+=data.size();
      for(int r=0;r<runs;r++){
        auto& a=x[r];auto& out=local[id][r];
        size_t p=0;
        for(size_t t=0;t<data.size();t++)if(data[t]>>24){
          int m=data[t]>>24;
          I sum=0;
          for(size_t k=p;k<=t;k++){
            auto v=data[k];int i=v&0x3fffff;
            sum+=I(mult[i])*c[(v>>22)&3]*a[i];
          }
          if(sum%m)throw std::runtime_error("orbit amplitude");
          I amp=sum/m;terms[id][r]+=Wide(amp)*sum;
          for(size_t k=p;k<=t;k++){
            auto v=data[k];int i=v&0x3fffff;
            out[i]+=I(mult[i])*c[(v>>22)&3]*amp;
          }
          p=t+1;
          if(!r)rows[id]++;
        }
        require(p==data.size(),"partial row");
      }
    }
  });
  for(auto& t:jobs)t.join();
  U edges,targets,raw,kept;std::ifstream f(dir/"fifth.txt");f>>edges>>targets>>raw>>kept;
  require(std::accumulate(count.begin(),count.end(),U(0))==kept,"encoded edge count");
  require(std::accumulate(rows.begin(),rows.end(),U(0))+edges-kept==targets,"encoded row count");
  for(int r=0;r<runs;r++){
    auto tag=std::string(argv[r+3]);std::vector<I> correction(n);
    Wide norm=0,dot=0,diag=0;
    for(int t=0;t<nt;t++)norm+=terms[t][r];
    for(int i=0;i<n;i++){
      I v=x[r][i];I g=single[i]*v;
      norm+=Wide(g)*v;
      for(int t=0;t<nt;t++)g+=local[t][r][i];
      dot+=Wide(g)*v;diag+=Wide(near[i][2])*v*v;
      correction[i]=g-near[i][2]*v;
    }
    require(dot==norm&&norm>0,"fifth action mismatch");
    save(dir/(tag+".off"),correction);
    std::ofstream dest(dir/(tag+".far"));
    dest<<decimal(norm)<<" "<<decimal(diag)<<"\n";
    std::cerr<<tag<<" full fifth "<<decimal(norm)<<" diagonal "<<decimal(diag)<<"\n";
  }
}
