// Parallel one-hop action on up to floor(2^32/1280) third-shell orbits.
#include "../guwen64/common.hpp"
#include <thread>
#include <mutex>
#include <atomic>

constexpr int bucketCount = 128;
struct Writer {
  std::mutex lock;
  std::ofstream stream;
  void flush(std::vector<U>& rows) {
    std::lock_guard<std::mutex> guard(lock);
    stream.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(U));
    require(bool(stream),"bucket write");
    rows.clear();
  }
};
struct Edge { int target, pad, coeff; };
struct Part {
  std::vector<Edge> same;
  size_t second=0, fourth=0;
};

int main(int argc,char** argv) {
  if (argc!=5) return 1;
  Path root=argv[1], shared=argv[2], stage=argv[3];
  int threads=std::stoi(argv[4]);
  require(threads>=1 && threads<=32,"threads");
  Lattice l(root/"model4.dat");
  auto ids=readbin<int>(stage/"chosen.bin");
  auto v=readbin<State>(shared/"representatives.bin");
  auto shifts=readbin<uint8_t>(shared/"frames.bin");
  auto ptr=readbin<int>(root/"s4/ptr.bin");
  require(v.size()==shifts.size() && ids.size()*1280<(U(1)<<32),"graph size");
  std::vector<State> basis;
  basis.reserve(ids.size());
  for (int i:ids) basis.push_back(v.at(i));
  save(stage/"third.bin",basis);
  for (size_t i=0;i<v.size();i++) v[i]=l.translate(v[i],shifts[i]);
  OrbitTable map(v);
  std::array<Writer,bucketCount> output;
  for (int b=0;b<bucketCount;b++)
    output[b].stream.open(stage/("bucket"+std::to_string(b)),std::ios::binary);
  std::vector<Part> pieces(threads);
  std::vector<std::thread> workers;
  std::atomic<int> next{0};
  constexpr int block=2048;
  for (int id=0;id<threads;id++) workers.emplace_back([&,id] {
    std::array<std::vector<U>,bucketCount> buffer;
    for (auto& b:buffer) b.reserve(16384);
    auto& part=pieces[id];
    for (int lo=next.fetch_add(block);lo<int(ids.size());lo=next.fetch_add(block)) {
      int end=std::min(lo+block,int(ids.size()));
      for (int i=lo;i<end;i++) {
        int back=0;
        for (int j=0;j<1280;j++) {
          const auto& h=l.h[j];
          auto f=frame(l,add(basis[i],h.s));
          int k=map.find(f.key);
          if (k<0) {
            U hash=Hash{}(f.key);
            U code=U(i)*1280+j;
            if (f.stabilizer!=1) code|=U(1)<<32;
            int b=hash&(bucketCount-1);
            buffer[b].push_back((hash&0xfffffffe00000000ULL)|code);
            if (buffer[b].size()>=16384) output[b].flush(buffer[b]);
            part.fourth++;
          } else if (k<inner) {
            back++;
          } else {
            int t=l.sum_t[f.shift][l.minus_t[shifts[k]]];
            part.same.push_back({k,64*i+t,h.c});
          }
        }
        require(back==ptr[ids[i]+1]-ptr[ids[i]],"reverse count");
        part.second+=back;
      }
    }
    for (int b=0;b<bucketCount;b++) output[b].flush(buffer[b]);
  });
  for (auto& worker:workers) worker.join();
  for (auto& b:output) {
    b.stream.close();
    require(bool(b.stream),"bucket close");
  }
  std::vector<int> start(v.size()+1);
  size_t second=0, fourth=0;
  for (auto& part:pieces) {
    second+=part.second;
    fourth+=part.fourth;
    for (auto& e:part.same) start[e.target+1]++;
  }
  std::partial_sum(start.begin(),start.end(),start.begin());
  auto dest=start;
  std::vector<Parent> rows(start.back());
  for (auto& part:pieces)
    for (auto& e:part.same) rows[dest[e.target]++]={e.pad,e.coeff};
  for (size_t j=0;j<v.size();j++)
    std::sort(rows.begin()+start[j],rows.begin()+start[j+1],
              [](Parent a,Parent b){ return a.pad<b.pad; });
  save(stage/"sameptr.bin",start);
  save(stage/"same.bin",rows);
  size_t total=second+rows.size()+fourth;
  require(total==1280*ids.size(),"edge count");
  std::ofstream out(stage/"graph.json");
  out<<"{\"third_to_second\":"<<second<<",\"third_to_third\":"<<rows.size()
     <<",\"third_to_fourth\":"<<fourth<<",\"total\":"<<total<<"}\n";
  std::cerr<<"third to shells "<<second<<" "<<rows.size()<<" "<<fourth<<"\n";
}
