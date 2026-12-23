// Previously omitted third-shell configurations that stay >=5 hops from
// every other translated signed xy center. Coherent fourth-shell Gram term.
// Each line i j v represents the ordered entry, including both orientations
// for off-diagonal terms. Units are (16H)^2, no per-class normalization.
#include "../guwen66/channel.hpp"
#include "distance.hpp"

namespace {
struct Center {
  int sign,t,phase[2];
  State delta;
};
using Row=std::map<int,I>;
using Matrix=std::map<std::pair<int,int>,I>;
using Table=std::unordered_map<State,Row,Hash>;
struct Stats {
  U candidates=0,contacts=0,pulls=0;
};
}

int main(int argc,char** argv) {
  if(argc!=4)return 1;
  Path root=argv[1],shared=argv[2],out=argv[3];
  Lattice l(root/"model4.dat");Point group(l,root);
  auto center=l.curves[3];
  ThreeStepFilter filter;
  filter.flags=readbin<U>(root/"s4/a3filter.bin");
  Decoder decoder(l);decoder.filter=&filter;
  // Only distance <= 8 can allow two sources at distance 3 and two
  // additional hops to coincide. The reference table covers all 128 centers.
  std::vector<Center> centers;
  std::set<std::pair<int,int>> seen;
  std::ifstream pairs(root/"records/distances8.txt");
  int i,j,s,t,d;
  while(pairs>>i>>j>>s>>t>>d) {
    if(i!=3||j!=3)continue;
    require(seen.insert({s,t}).second,"duplicate signed cell");
    if(s==1&&!t){require(d==0,"origin");continue;}
    if(d>8)continue;
    State c=l.translate(center,t);
    State delta=add(center,s==1?neg(c):c);
    auto [x,y,z]=l.xyz(t);
    require(z==0,"complex phase");
    int sign=((x+y)%2?-s:s);
    centers.push_back({s,t,{sign,sign},delta});
  }
  require(seen.size()==128&&centers.size()==5,"distance table");
  for(auto& c:centers)require(c.phase[0]==-1&&c.phase[1]==-1,"phase");

  auto omit=readbin<State>(shared/"cross.omit");
  std::map<State,std::vector<State>> classes;
  std::map<int,int> hist;
  for(auto& x:omit) {
    require(!decoder.reaches(x,2)&&decoder.reaches(x,3),"source outside exact third shell");
    int depth=6;
    for(auto& c:centers) {
      State z=add(x,c.delta);
      if(!decoder.reaches(z,depth-1))continue;
      do{--depth;}while(depth>0&&decoder.reaches(z,depth-1));
    }
    hist[depth]++;
    if(depth>=5)classes[group.reduce(x).first].push_back(x);
  }

  std::unordered_map<State,int,Hash> ids;
  std::vector<int> pads;
  std::vector<State> keys;
  {
    auto basis=readbin<State>(shared/"representatives.bin");
    auto shift=readbin<uint8_t>(shared/"frames.bin");
    require(basis.size()==5435873&&shift.size()==basis.size(),"reference basis");
    for(size_t k=0;k<basis.size();k++)basis[k]=l.translate(basis[k],shift[k]);
    OrbitTable index(basis);
    std::set<int> visited;
    for(auto& [key,orbit]:classes) {
      std::set<State> reconstructed;
      for(auto& op:group.op)reconstructed.insert(op(key));
      require(orbit.size()==reconstructed.size()&&std::set<State>(orbit.begin(),orbit.end())==reconstructed,"orbit closure");
      auto [rep,m]=group.reduce(key);
      require(rep==key&&m==int(orbit.size()),"class multiplicity");
      auto first=pads.size();
      for(auto& x:orbit) {
        auto f=frame(l,x);
        int k=index.find(f.key);
        require(k>=inner&&f.stabilizer==1,"third-shell translation");
        int u=l.sum_t[shift[k]][l.minus_t[f.shift]];
        int pad=64*k+u;
        require(l.translate(basis[k],l.sum_t[u][l.minus_t[shift[k]]])==x&&visited.insert(pad).second,"physical pad");
        pads.push_back(pad);
        require(ids.emplace(x,int(keys.size())).second,"duplicate state");
      }
      std::sort(pads.begin()+first,pads.end());
      keys.push_back(key);
    }
  }
  save(out/"contact.bin",keys);
  save(out/"contactpads.bin",pads);
  std::cerr<<"eligible physical "<<pads.size()<<" classes "<<keys.size()<<" distances";
  for(auto [d,n]:hist)std::cerr<<" "<<d<<":"<<n;
  std::cerr<<std::endl;

  std::map<State,int> coeff;
  for(auto& h:l.h)require(coeff.emplace(h.s,h.c).second,"hop uniqueness");
  for(auto& h:l.h)require(coeff.at(neg(h.s))==h.c,"sign symmetry");

  // A physical source y in this set is >=5 from all other centers.
  // Any cross-center overlap must be exactly fourth shell on both sides.
  // For source-to-other-center separation 5, all admissible last hops
  // are precisely the moves appearing in a shortest five-hop word.
  std::vector<Table> maps(centers.size());
  std::vector<Stats> stats(centers.size());
  for(auto& [x,a]:ids)for(size_t k=0;k<centers.size();k++) {
    State z=add(x,centers[k].delta);
    if(!decoder.reaches(z,5))continue;
    std::set<std::vector<int>> words;
    std::vector<int> partial;
    decoder.shortest_words(z,5,partial,words);
    require(!words.empty(),"missing five-hop word");
    std::set<int> choices;
    for(auto& v:words)choices.insert(v.begin(),v.end());
    for(int h:choices) {
      State y=add(x,neg(l.h[h].s));
      if(decoder.reaches(y,3))continue;
      require(!decoder.reaches(add(y,centers[k].delta),3),"wrong outer layer");
      maps[k][y][a]+=l.h[h].c;
    }
  }
  auto reverse=[&](const State& y){
    Row result;
    for(auto& h:l.h){
      auto it=ids.find(add(y,neg(h.s)));
      if(it!=ids.end())result[it->second]+=h.c;
    }
    return result;
  };
  Matrix gram[2];
  std::ofstream log(out/"contact.txt");
  log<<omit.size()<<" "<<pads.size()<<" "<<keys.size()<<"\n";
  for(int n=0;n<=6;n++)log<<hist[n]<<(n==6?'\n':' ');
  for(size_t k=0;k<centers.size();k++) {
    auto& c=centers[k];auto& stat=stats[k];
    size_t inv=0;
    while(inv<centers.size()&&(centers[inv].sign!=c.sign||centers[inv].t!=l.minus_t[c.t]))inv++;
    require(inv<centers.size(),"inverse center");
    for(auto& [y,v]:maps[k]){
      stat.candidates++;
      auto q=l.translate(add(y,c.delta),l.minus_t[c.t]);
      if(c.sign<0)q=neg(q);
      auto it=maps[inv].find(q);
      // Direct inverse scans also test misses. The two sides of a
      // shared target are recovered independently in their own frames.
      require(v==reverse(y),"reference incoming row");
      Row u=reverse(q);stat.pulls+=2;
      if(it==maps[inv].end()){require(u.empty(),"missed opposite row");continue;}
      require(u==it->second,"opposite incoming row");
      stat.contacts++;
      for(auto [a,x]:v)for(auto [b,z]:u)for(int r=0;r<2;r++)
        gram[r][{a,b}]+=c.phase[r]*x*z;
    }
    log<<c.sign<<" "<<c.t<<" "<<stat.candidates<<" "<<stat.contacts<<" "<<stat.pulls<<"\n";
  }
  require(gram[0]==gram[1],"unexpected momentum split");
  for(int r=0;r<2;r++) {
    std::ofstream f(out/("correction"+std::to_string(r)+".txt"));
    size_t nnz=0;
    for(auto [ij,v]:gram[r]) {
      if(!v)continue;
      auto [a,b]=ij;
      require(gram[r].at({b,a})==v,"non-Hermitian correction");
      f<<a<<" "<<b<<" "<<v<<"\n";nnz++;
    }
    f.close();require(bool(f),"write correction");
    log<<nnz<<"\n";
    std::cerr<<"correction "<<r<<" nnz "<<nnz<<"\n";
  }
  log.close();require(bool(log),"contact checks");
}
