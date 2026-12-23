#include "channel.hpp"
#include "separation.hpp"
int main(int argc,char** argv){
  if(argc!=4)return 1;
  Path root=argv[1],dir=argv[2];int nt=std::stoi(argv[3]);
  Lattice l(root/"model4.dat");Point group(l,root);
  CrossSeparation sep(l,root);
  for(auto& p:group.op)for(auto& d:sep.delta)
    require(std::find(sep.delta.begin(),sep.delta.end(),p(d))!=sep.delta.end(),"center set symmetry");
  auto a=readbin<Candidate>(dir/"candidates.bin");
  std::vector<char> safe(a.size());
  parallel(a.size(),nt,[&](size_t i,int){safe[i]=sep.safe(a[i].x);});
  std::vector<Candidate> keep;
  for(size_t i=0;i<a.size();i++)if(safe[i])keep.push_back(a[i]);
  std::sort(keep.begin(),keep.end(),[](const auto& x,const auto& y){
    if(x.score!=y.score)return x.score>y.score;
    return x.x<y.x;
  });
  save(dir/"basis.bin",keep);
  std::cerr<<"safe "<<keep.size()<<" excluded "<<a.size()-keep.size()<<"\n";
}
