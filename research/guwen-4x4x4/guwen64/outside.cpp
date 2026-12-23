// Fourth-shell norm of the integer trial vectors. Each stored B-to-fourth
// transition has 64 physical lifts because all selected input orbits are free.
#include "common.hpp"
#include <atomic>
#include <mutex>
#include <thread>

using Totals = std::array<Wide,4>;
struct Counts {
  Totals norm{};
  U edges=0,targets=0,orbits=0,nonfree=0,split=0,checks=0;
  void merge(const Counts& b){
    for(int k=0;k<4;k++)norm[k]+=b.norm[k];
    edges+=b.edges; targets+=b.targets; orbits+=b.orbits;
    nonfree+=b.nonfree; split+=b.split; checks+=b.checks;
  }
};
struct Entry {
  State y;
  U stabilizer;
  int i,j,shift;
};

struct Run {
  const Lattice& l;
  Path out;
  std::vector<State> basis,canonical;
  std::vector<int> shifts;
  std::vector<Totals> local;
  std::array<std::vector<I>,4> w;
  std::unique_ptr<OrbitTable> lookup;
  std::vector<std::string> names{tags.begin(),tags.end()};

  Run(const Lattice& model,Path dir):l(model),out(dir),basis(readbin<State>(dir/"third.bin")),
      local(basis.size()){
    if(fs::exists(out/"cross_damped.raw3"))names.push_back("cross_damped");
    for(int k=0;k<int(names.size());k++){
      w[k]=readbin<I>(dir/(names[k]+".raw3"));
      require(w[k].size()==basis.size()*64,"third wave layout");
    }
    for(size_t i=0;i<basis.size();i++){
      auto f=frame(l,basis[i]); require(f.stabilizer==1,"input orbit is not free");
      canonical.push_back(f.key); shifts.push_back(f.shift);
      for(int t=0;t<64;t++){
        require(w[0][i*64+t]==w[0][i*64],"ground translation");
        for(int k=0;k<int(names.size());k++){
          I v=w[k][i*64+t]; local[i][k]+=Wide(v)*v;
        }
      }
    }
    lookup=std::make_unique<OrbitTable>(canonical);
  }

  Entry reconstruct(U record,int bucket)const{
    uint32_t id=uint32_t(record)&0x7fffffffU;
    int i=id/1280,j=id%1280;
    require(size_t(i)<basis.size(),"edge index");
    auto f=frame(l,add(basis[i],l.h[j].s));
    auto h=Hash{}(f.key);
    require((h>>32)==(record>>32)&&int(h&127)==bucket,"fingerprint mismatch");
    require((f.stabilizer!=1)==bool(uint32_t(record)>>31),"stabilizer flag");
    return {f.key,f.stabilizer,i,j,f.shift};
  }

  // Independent inverse action from a physical target, using all 1280 Weyl
  // shifts. Compare the signed coefficient attached to every input, including
  // those whose quantized wave amplitude happens to vanish.
  void check(const Entry* a,const Entry* b,int g)const{
    auto y=l.translate(a->y,g);
    std::vector<std::pair<int,int>> direct,listed;
    for(auto& h:l.h){
      auto f=frame(l,add(y,neg(h.s)));
      int i=lookup->find(f.key);
      if(i>=0){
        int t=l.sum_t[shifts[i]][l.minus_t[f.shift]];
        direct.emplace_back(64*i+t,h.c);
      }
    }
    for(auto e=a;e!=b;e++){
      for(U s=a->stabilizer;s;s&=s-1){
        int t=l.sum_t[l.sum_t[g][e->shift]][__builtin_ctzll(s)];
        listed.emplace_back(64*e->i+t,l.h[e->j].c);
      }
    }
    std::sort(listed.begin(),listed.end());
    std::sort(direct.begin(),direct.end());
    require(listed==direct,"reverse pull differs from incoming edges");
  }

  void accumulate(Counts& c,const Entry* a,const Entry* b,
                  std::vector<U>& single)const{
    U stab=a->stabilizer;
    int m=pc(stab);
    require((b-a)*m<=1280,"in-degree exceeds model");
    c.orbits++; c.targets+=64/m; c.nonfree+=(m>1);
    if(b==a+1 && m==1){
      int coeff=l.h[a->j].c;
      single[a->i]+=coeff*coeff; return;
    }
    I ground=0;
    std::array<std::array<I,64>,3> rows{};
    for(auto e=a;e!=b;e++){
      require(e->stabilizer==stab,"key subgroup differs");
      int coeff=l.h[e->j].c;
      ground+=I(coeff*m)*w[0][64*e->i];
      auto plus=&w[1][64*e->i],cross=&w[2][64*e->i];
      for(U s=stab;s;s&=s-1){
        auto p=l.sum_t[l.sum_t[e->shift][__builtin_ctzll(s)]];
        for(int g=0;g<64;g++){
          rows[0][g]+=coeff*plus[p[g]];
          rows[1][g]+=coeff*cross[p[g]];
        }
        if(names.size()>3){
          auto extra=&w[3][64*e->i];
          for(int g=0;g<64;g++)rows[2][g]+=coeff*extra[p[g]];
        }
      }
    }
    c.norm[0]+=Wide(ground)*ground*(64/m);
    // All 64 translates occur, each unique target m times. The squared norm
    // over the complete orbit therefore divides exactly by m.
    for(int k=0;k<int(names.size())-1;k++){
      Wide n=0; for(I v:rows[k])n+=Wide(v)*v;
      if(m>1)require(n%m==0,"coset multiplicity");
      c.norm[1+k]+=n/m;
    }
  }

  void bucket(int id,Counts& c,std::vector<U>& single)const{
    auto records=readbin<U>(out/("bucket"+std::to_string(id)));
    std::sort(records.begin(),records.end());
    std::vector<Entry> group;
    c.edges+=records.size();
    // Per bucket check a singleton, a multiply-hit target, and (when
    // available) a non-free target against an independent physical pull.
    bool sampled[3]={};
    for(size_t i=0;i<records.size();){
      size_t j=i+1;
      while(j<records.size()&&(records[j]>>32)==(records[i]>>32))j++;
      if(j==i+1 && !(uint32_t(records[i])>>31) && sampled[0]){
        uint32_t code=uint32_t(records[i]);
        int coeff=l.h[code%1280].c;
        single[code/1280]+=coeff*coeff; c.orbits++; c.targets+=64;
      }else{
        group.clear();
        for(size_t t=i;t<j;t++)group.push_back(reconstruct(records[t],id));
        if(group.size()>1)
          std::sort(group.begin(),group.end(),[](const Entry& x,const Entry& y){return x.y<y.y;});
        size_t nkeys=0;
        for(size_t p=0;p<group.size();){
          size_t q=p+1;
          while(q<group.size() && group[p].y==group[q].y)q++;
          auto a=group.data()+p,b=group.data()+q;
          int kind=a->stabilizer!=1?2:(q>p+1);
          if(!sampled[kind]){
            check(a,b,(17*id+kind*19+7)%64); sampled[kind]=true; c.checks++;
          }
          accumulate(c,a,b,single); nkeys++; p=q;
        }
        c.split+=(nkeys>1);
      }
      i=j;
    }
  }
};

int main(int argc,char** argv){
  if(argc!=4){std::cerr<<"outside parent_root stage_dir thread_count\n";return 1;}
  Path root=argv[1],out=argv[2];
  int n=std::stoi(argv[3]);require(n>=1&&n<=128,"thread count");
  Lattice l(root/"model4.dat");Run run(l,out);
  std::atomic<int> next{0},done{0};std::vector<Counts> partial(n);
  std::vector<std::thread> workers;
  for(int k=0;k<n;k++)workers.emplace_back([&,k]{
    std::vector<U> single(run.basis.size());
    int id;
    while((id=next.fetch_add(1))<128){
      run.bucket(id,partial[k],single);
      int progress=++done;
      if(progress%16==0)std::cerr<<"fourth shell buckets "<<progress<<"/128\n";
    }
    for(size_t i=0;i<single.size();i++)
      for(int s=0;s<int(run.names.size());s++)partial[k].norm[s]+=Wide(single[i])*run.local[i][s];
  });
  for(auto& t:workers)t.join();
  Counts c;for(auto& p:partial)c.merge(p);
  std::ifstream gf(out/"graph.json");
  std::string rec((std::istreambuf_iterator<char>(gf)),{});
  std::string token="\"third_to_fourth\":";auto j=rec.find(token);
  require(j!=std::string::npos && c.edges==std::stoull(rec.substr(j+token.size())),"graph edge total");
  require(c.checks>=256&&c.targets<=64*c.edges,"total targets or reverse checks");
  std::ofstream f(out/"fourth.json");
  f<<"{\n  \"tags\": [";
  for(size_t k=0;k<run.names.size();k++)f<<(k?", ":"")<<"\""<<run.names[k]<<"\"";
  f<<"],\n  \"fourth_squared_action\": [";
  for(int k=0;k<int(run.names.size());k++)f<<(k?", ":"")<<"\""<<decimal(c.norm[k])<<"\"";
  f<<"],\n  \"directed_orbit_edges\": "<<c.edges
   <<",\n  \"raw_edges\": "<<64*c.edges<<",\n  \"raw_targets\": "<<c.targets
   <<",\n  \"target_orbits\": "<<c.orbits<<",\n  \"nonfree_target_orbits\": "<<c.nonfree
   <<",\n  \"fingerprint_split_groups\": "<<c.split<<",\n  \"direct_pull_checks\": "<<c.checks<<"\n}\n";
  f.close();require(bool(f),"fourth result write");
}
