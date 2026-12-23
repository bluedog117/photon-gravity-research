#include "common.hpp"
#include "shells.hpp"

// Recover all third-shell representatives in exactly the order of parents.bin.
std::vector<State> recover(const Lattice& l,Path d,size_t count){
  auto im=readbin<int32_t>(d/"images.bin");
  auto raw=readbin<State>(d/"raw.bin");
  std::vector<State> v;v.reserve(count);
  for(int i=0;i<inner;i++)v.push_back(raw[im[i*64]]);
  Symmetry sym(l);
  std::unordered_set<State,Hash> known(v.begin(),v.end());known.reserve(count);
  for(int i=0;i<inner;i++)for(auto& h:l.h){
    State y=sym.canonical(add(v[i],h.s)).key;
    if(known.insert(y).second)v.push_back(y);
  }
  require(v.size()==count,"A3 orbit count");
  std::ifstream samples(d/"samples.bin",std::ios::binary);int j;State x;
  while(samples.read(reinterpret_cast<char*>(&j),sizeof(j))){
    samples.read(reinterpret_cast<char*>(&x),sizeof(x));require(x==v.at(j),"A3 orbit ordering");
  }
  return v;
}

int main(int argc,char**argv){
  if(argc!=3)return 1;
  Path root=argv[1],d=root/"s4",out=argv[2];Lattice l(root/"model4.dat");
  auto masks=readbin<U>(d/"shifts.bin");size_t n=masks.size();
  for(size_t i=inner;i<n;i++)require(masks[i]==~U(0),"third-shell stabilizer");
  auto v=recover(l,d,n);save(out/"representatives.bin",v);
  std::vector<uint8_t> shifts(n);
  for(size_t i=0;i<n;i++){
    auto w=frame(l,v[i]);v[i]=w.key;shifts[i]=w.shift;
    require(64/pc(w.stabilizer)==pc(masks[i]),"stabilizer count");
  }
  std::cerr<<"recovered "<<n<<" orbits\n";
  save(out/"frames.bin",shifts);
  Union u(n);
  {
    OrbitTable table(v);
    for(auto& p:group(l,root/"ground.perms")){
      for(int i=inner;i<int(n);i++){
        int j=table.find(frame(l,p(v[i])).key);
        require(j>=inner,"cubic closure");u.merge(i,j);
      }
    }
  }
  v.clear();v.shrink_to_fit();
  std::vector<int> roots(n);
  for(size_t i=0;i<n;i++)roots[i]=u.root(i);
  save(out/"groups.bin",roots);
  auto ptr=readbin<int32_t>(d/"ptr.bin"),images=readbin<int32_t>(d/"images.bin");
  auto edges=readbin<Parent>(d/"parents.bin");
  std::vector<std::array<double,3>> score(n);
  for(int k=0;k<3;k++){
    auto w=readbin<double>(d/(tags[k]+"2.selected.vec"));
    std::vector<double> pad;for(int j:images)pad.push_back(w[j]);
    double total=0;
    for(size_t i=inner;i<n;i++){
      double row[64]={};
      for(int j=ptr[i];j<ptr[i+1];j++){
        auto e=edges[j];auto* src=&pad[e.pad/64*64];auto* p=l.sum_t[e.pad%64];
        for(int t=0;t<64;t++)row[t]+=e.c*src[p[t]]/16.;
      }
      double mass=0;for(auto a:row)mass+=a*a;
      score[roots[i]][k]+=mass;total+=mass;
    }
    std::cerr<<tags[k]<<" outer squared "<<std::setprecision(14)<<total<<"\n";
  }
  std::ofstream f(out/"scores.txt");f<<std::setprecision(17);
  for(size_t i=inner;i<n;i++)if(u.p[i]<0)
     f<<i<<" "<<-u.p[i]<<" "<<score[i][0]<<" "<<score[i][1]<<" "<<score[i][2]<<"\n";
  f.close();require(bool(f),"scores");
}
