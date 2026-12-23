// Check every packed edge ID once, including the range above INT32_MAX.
#include "../guwen64/common.hpp"

int main(int argc,char** argv) {
  if (argc!=3) return 1;
  Path root=argv[1], dir=argv[2];
  Lattice l(root/"model4.dat");
  auto basis=readbin<State>(dir/"third.bin");
  auto ids=readbin<int>(dir/"chosen.bin");
  auto ptr=readbin<int>(root/"s4/ptr.bin");
  require(ids.size()==basis.size(),"layout");
  std::vector<U> mask(ids.size()*20);
  std::vector<int> degree(ids.size());
  for (size_t i=0;i<ids.size();i++)
    degree[i]=ptr[ids[i]+1]-ptr[ids[i]];
  for (auto e:readbin<Parent>(dir/"same.bin")) degree.at(e.pad/64)++;
  U count=0,high=0,samples=0,highSamples=0;
  std::vector<U> buffer(1<<18);
  for (int bucket=0;bucket<128;bucket++) {
    std::ifstream input(dir/("bucket"+std::to_string(bucket)),std::ios::binary);
    require(bool(input),"bucket missing");
    while (input) {
      input.read(reinterpret_cast<char*>(buffer.data()),buffer.size()*8);
      require(input.gcount()%8==0,"truncated bucket");
      size_t length=input.gcount()/8;
      for (size_t j=0;j<length;j++) {
        U word=buffer[j];
        uint32_t code=uint32_t(word);
        U bit=U(1)<<(code&63);
        U& block=mask.at(code>>6);
        if (block&bit) throw std::runtime_error("duplicate input hop");
        block|=bit;
        high+=code>>31;
        if (!j) {
          auto f=frame(l,add(basis[code/1280],l.h[code%1280].s));
          U h=Hash{}(f.key);
          require(int(h&127)==bucket && (h>>33)==(word>>33),"packed target");
          require((f.stabilizer!=1)==bool((word>>32)&1),"packed stabilizer");
          samples++;
          highSamples+=code>>31;
        }
      }
      count+=length;
    }
    require(input.eof(),"read error");
  }
  for (size_t i=0;i<ids.size();i++) {
    for (int j=0;j<20;j++) degree[i]+=pc(mask[20*i+j]);
    require(degree[i]==1280,"source degree");
  }
  require(highSamples>0,"missing high-ID samples");
  std::ofstream result(dir/"edge-check.json");
  result<<"{\"verified_source_orbits\":"<<ids.size()<<",\"distinct_fourth_hops\":"<<count
        <<",\"high_bit_hops\":"<<high<<",\"checked_targets\":"<<samples
        <<",\"high_bit_checked_targets\":"<<highSamples<<"}\n";
  std::cout<<"verified "<<count<<" unique fourth hops, "<<high<<" high IDs\n";
}
