#include "common.hpp"
struct Edge{int target,pad,c;};
// Stable bucket assignment. Fingerprints are only a first partition; for
// equal fingerprints the residual pass compares complete canonical keys.
struct Buckets{
  static constexpr int n=128,block=8192;
  std::vector<std::ofstream> streams;
  std::vector<std::vector<U>> buffers;
  Buckets(const Path& dir):streams(n),buffers(n){
    for(int i=0;i<n;i++){
      streams[i].open(dir/("bucket"+std::to_string(i)),std::ios::binary);
      buffers[i].reserve(block);
    }
  }
  void flush(int i){
    streams[i].write(reinterpret_cast<const char*>(buffers[i].data()),8*buffers[i].size());
    if(!streams[i])throw std::runtime_error("bucket write");
    buffers[i].clear();
  }
  void push(U hash,uint32_t code){
    int i=hash&(n-1);auto& b=buffers[i];b.push_back((hash&0xffffffff00000000ULL)|code);
    if(b.size()==block)flush(i);
  }
  void finish(){
    for(int i=0;i<n;i++){flush(i);streams[i].close();require(bool(streams[i]),"bucket close");}
  }
};
int main(int argc,char** argv){
  if(argc!=4)return 1;
  Path root=argv[1],shared=argv[2],out=argv[3];Lattice l(root/"model4.dat");
  auto ids=readbin<int>(out/"chosen.bin");
  auto v=readbin<State>(shared/"representatives.bin");
  auto shifts=readbin<uint8_t>(shared/"frames.bin");
  require(v.size()==shifts.size()&&ids.size()*1280<(U(1)<<31),"graph size");
  std::vector<State> basis;basis.reserve(ids.size());
  for(int i:ids)basis.push_back(v[i]);
  save(out/"third.bin",basis);
  std::vector<int> inverse(v.size(),-1);
  for(int i=0;i<int(ids.size());i++)inverse[ids[i]]=i;
  for(size_t i=0;i<v.size();i++)v[i]=l.translate(v[i],shifts[i]);
  OrbitTable map(v);Buckets files(out);
  std::vector<Edge> same;size_t fourth=0,third=0,second=0;
  auto ptr=readbin<int>(root/"s4/ptr.bin");
  for(int i=0;i<int(basis.size());i++){
    int back=0;
    for(int j=0;j<1280;j++){
      auto& h=l.h[j];auto z=frame(l,add(basis[i],h.s));
      int k=map.find(z.key);
      if(k<0){
        uint32_t code=uint32_t(i*1280+j);
        if(z.stabilizer!=1)code|=0x80000000U;
        files.push(Hash{}(z.key),code);fourth++;
      }else if(k<inner){back++;second++;}
      else{
        int t=l.sum_t[z.shift][l.minus_t[shifts[k]]];
        same.push_back({k,i*64+t,h.c});third++;
      }
    }
    require(back==ptr[ids[i]+1]-ptr[ids[i]],"reverse count");
    if((i+1)%100000==0)std::cerr<<i+1<<" orbits scanned\n";
  }
  files.finish();
  std::sort(same.begin(),same.end(),[](Edge a,Edge b){return a.target<b.target;});
  std::vector<int> p(v.size()+1);
  std::vector<Parent> rows;
  for(auto e:same){p[e.target+1]++;rows.push_back({e.pad,e.c});}
  std::partial_sum(p.begin(),p.end(),p.begin());
  save(out/"sameptr.bin",p);save(out/"same.bin",rows);
  std::ofstream f(out/"graph.json");f<<"{\"third_to_second\":"<<second<<",\"third_to_third\":"<<third
      <<",\"third_to_fourth\":"<<fourth<<",\"total\":"<<second+third+fourth<<"}\n";
  std::cerr<<"third to shells "<<second<<" "<<third<<" "<<fourth<<std::endl;
}
