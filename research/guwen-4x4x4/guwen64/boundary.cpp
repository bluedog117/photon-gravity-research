#include "common.hpp"
#include "distance.hpp"

// If s+u (|u|=3) is at most five steps from another optical center,
// it could create interference in the fourth shell. Enumerate every such u.
// Any realizing word has length <=8. Once its sum vanishes the only
// possible unused suffix at these distances is an inverse pair.
struct Boundary{
  const Lattice& l;
  const Decoder& decoder;
  std::set<std::vector<int>> words;
  std::vector<int> inverse;
  Boundary(const Lattice& l,const Decoder& d):l(l),decoder(d){
    std::map<State,int> ids;
    for(size_t j=0;j<l.h.size();j++)ids[l.h[j].s]=j;
    for(auto& h:l.h)inverse.push_back(ids.at(neg(h.s)));
  }
  void record(std::vector<int> seq){
    std::sort(seq.begin(),seq.end());words.insert(std::move(seq));
  }
  void collect(const State& y,int left,std::vector<int>& seq){
    if(y==State{}){
      require(left<=2,"shorter center separation");record(seq);
      if(left==2)for(int j=0;j<int(inverse.size());j++)if(j<inverse[j]){
        auto s=seq;s.push_back(j);s.push_back(inverse[j]);record(std::move(s));
      }
      return;
    }
    if(!left)return;
    int target=-1;
    for(int c=0;c<6;c++){
      U a=y.v[2*c]|y.v[2*c+1];if(!a)continue;
      int q=c*64+__builtin_ctzll(a);
      if(target<0||decoder.by_bit[q].size()<decoder.by_bit[target].size())target=q;
    }
    for(int j:decoder.by_bit[target]){
      State z=add(y,neg(l.h[j].s));if(!decoder.reaches(z,left-1))continue;
      seq.push_back(j);collect(z,left-1,seq);seq.pop_back();
    }
  }
  void mark(const State& delta,std::set<State>& exclude){
    std::vector<int> seq;words.clear();collect(delta,8,seq);
    require(!words.empty(),"missing word");
    for(const auto& w:words){
      State sum{};for(int i:w)sum=add(sum,l.h[i].s);
      require(sum==delta&&w.size()>=6&&w.size()<=8,"sum check");
      for(int i=0;i<int(w.size());i++)for(int j=0;j<i;j++)for(int k=0;k<j;k++){
        auto u=add(l.h[w[i]].s,add(l.h[w[j]].s,l.h[w[k]].s));
        if(!decoder.two.count(u))exclude.insert(u);
      }
    }
  }
};
int main(int argc,char**argv){
  if(argc!=3)return 1;
  Path root=argv[1],out=argv[2];Lattice l(root/"model4.dat");
  ThreeStepFilter f;f.flags=readbin<U>(root/"s4/a3filter.bin");
  Decoder decoder(l);decoder.filter=&f;Boundary b(l,decoder);
  std::array<std::set<State>,3> omit;
  std::ifstream pairs(root/"records/distances8.txt");int a,c,sign,t,d,n=0;
  std::ofstream log(out/"boundary.txt");
  while(pairs>>a>>c>>sign>>t>>d){
    n++;
    if((a!=0&&a!=3)||d==0||d>8)continue;
    int k=a==0?1:2;
    State other=l.translate(l.curves[c],t);if(sign<0)other=neg(other);
    State delta=add(other,neg(l.curves[a]));
    b.mark(delta,omit[k]);
    std::cerr<<tags[k]<<" "<<c<<" sign "<<sign<<" t "<<t<<" words "<<b.words.size()<<" excluded "<<omit[k].size()<<std::endl;
    log<<a<<" "<<c<<" "<<sign<<" "<<t<<" "<<d<<" "<<b.words.size()<<" "<<omit[k].size()<<"\n";
  }
  require(n==640&&pairs.eof(),"pair file");
  for(int k=0;k<3;k++){
    // xx alone has a larger stabilizer than the two-polarization comparison.
    for(auto& p:group(l,root/(tags[k]+".perms"))){
      auto copy=omit[k];for(auto& x:copy)omit[k].insert(p(x));
    }
    auto sym=group(l,root/(tags[k]+".perms"));
    for(;;){
      size_t before=omit[k].size();
      for(auto& p:sym){auto copy=omit[k];for(auto& x:copy)omit[k].insert(p(x));}
      if(omit[k].size()==before)break;
    }
    save(out/(tags[k]+".omit"),std::vector<State>(omit[k].begin(),omit[k].end()));
  }
}
