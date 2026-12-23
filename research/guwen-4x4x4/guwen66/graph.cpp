// Construct all outgoing rows for the selected fourth-shell orbit basis.
// A linear ternary fingerprint accelerates symmetry reduction. Equal hashes
// always trigger comparison of exact physical states, including all ties.
#include "channel.hpp"
#include "words.hpp"
#include <random>
#include <mutex>
constexpr int bins=64;
constexpr uint32_t mask=(1u<<29)-1;
using Diag=std::array<I,3>;
struct Finger {
  U a=0,b=0;
  Finger operator+(Finger v)const{
    U p=~(a|b),q=~(v.a|v.b);
    return {(p&v.a)|(q&a)|(b&v.b),(p&v.b)|(q&b)|(a&v.a)};
  }
  U hash()const{return (a*0x9e3779b185ebca87ULL)^(b*0xc2b2ae3d27d4eb4fULL);}
};
struct Project {
  std::array<Finger,384> coeff;
  explicit Project(U seed){
    std::mt19937_64 gen(seed);
    for(auto& v:coeff)for(int j=0;j<64;j++){
      int z=gen()%3;
      v.a|=U(z==1)<<j;v.b|=U(z==2)<<j;
    }
  }
  Finger operator()(const State& s)const{
    Finger r;
    for(int j=0;j<12;j++)for(U v=s.v[j];v;v&=v-1){
      auto c=coeff[j/2*64+__builtin_ctzll(v)];
      if(j&1)std::swap(c.a,c.b);
      r=r+c;
    }
    return r;
  }
};
using Orbit=std::array<Finger,16>;
struct Bin {
  std::vector<U> codes;
  std::mutex lock;
  std::vector<int> rows;
  U targets[3]{},raw[3]{},nonfree=0,collisions=0,terms=0,checks=0;
  void push(std::vector<U>& buffer){
    std::lock_guard<std::mutex> g(lock);
    codes.insert(codes.end(),buffer.begin(),buffer.end());buffer.clear();
  }
};
struct Entry{ State y; int m,i,h,k; };
struct Build{
  const Lattice& l;
  Point point;
  const std::vector<Candidate>& basis;
  ThreeStepFilter filter;
  Project project;
  std::array<Bin,bins> parts;
  std::vector<Orbit> hop;
  std::vector<int> inverse;
  std::vector<unsigned char> kinds;
  std::vector<std::vector<Diag>> diag;
  std::vector<State> raw;
  std::vector<int> owner;
  Build(const Lattice& l,Path root,const std::vector<Candidate>& basis,int nt,U seed):
    l(l),point(l,root),basis(basis),project(seed),hop(1281),kinds(1281*basis.size(),5),
    diag(nt,std::vector<Diag>(basis.size())){
    require(!basis.empty()&&basis.size()*1281<=mask,"source count");
    filter.flags=readbin<U>(root/"s4/a3filter.bin");
    std::map<State,int> index;
    for(int i=0;i<1280;i++){
      index[l.h[i].s]=i;
      for(int p=0;p<16;p++)hop[i][p]=project(point.op[p](l.h[i].s));
    }
    for(auto& h:l.h)inverse.push_back(index.at(neg(h.s)));
    for(auto& part:parts)part.codes.reserve(basis.size()*1281/bins*103/100+1000);
  }
  void emit(int nt,Path shared){
    std::vector<State> a3;
    std::unique_ptr<OrbitTable> table;
    if(basis.back().score<0){
      a3=readbin<State>(shared/"representatives.bin");
      auto offsets=readbin<uint8_t>(shared/"frames.bin");
      for(size_t i=0;i<a3.size();i++)a3[i]=l.translate(a3[i],offsets.at(i));
      table=std::make_unique<OrbitTable>(a3);
    }
    WordFinder finder(l,filter);
    std::vector<std::array<std::vector<U>,bins>> local(nt);
    parallel(basis.size(),nt,[&](size_t i,int id){
      auto& x=basis[i].x;
      if(point.reduce(x)!=std::make_pair(x,int(basis[i].mult)))throw std::runtime_error("input orbit");
      auto d=kinds.data()+1281*i;
      // y=x+h has distance 3 or 4 exactly if x has a word of length 4 or 5
      // containing -h. No shorter y exists because x has depth four.
      if(basis[i].score<0){
        d[1280]=3;
        for(int h=0;h<1280;h++){
          auto y=add(x,l.h[h].s);
          d[h]=(filter.possible(l,y)&&table->find(frame(l,y).key)>=0)?3:4;
        }
      }else{
      for(auto& w:finder.find(x))for(int j:w)
        d[inverse[j]]=std::min<int>(d[inverse[j]],int(w.size())-1);
      d[1280]=4;
      }
      Orbit base;
      for(int p=0;p<16;p++)base[p]=project(point.op[p](x));
      for(int h=0;h<=1280;h++){
        U best=0;int arg=0;bool tie=false;
        for(int p=0;p<16;p++){
          U val=(base[p]+hop[h][p]).hash();
          if(val>best){best=val;arg=p;tie=false;}
          else if(val==best&&p)tie=true;
        }
        U z=(best^(best>>30))*0x94d049bb133111ebULL;
        int b=z&(bins-1);
        auto& buffer=local[id][b];
        buffer.push_back((z&(~U(0)<<34))|(U(tie)<<33)|(U(arg)<<29)|(1281*i+h));
        if(buffer.size()==8192)parts[b].push(buffer);
      }
    });
    for(auto& a:local)for(int b=0;b<bins;b++)parts[b].push(a[b]);
    U count=0;for(auto& p:parts)count+=p.codes.size();
    require(count==basis.size()*1281,"outgoing count");
    std::cerr<<"orbit records including diagonal "<<count<<"\n";
  }
  Entry recover(U v)const{
    int code=v&mask,i=code/1281,h=code%1281;
    State y=basis[i].x;
    if(h<1280)y=add(y,l.h[h].s);
    int m=16;
    if((v>>33)&1){auto f=point.reduce(y);y=f.first;m=f.second;}
    else y=point.op[(v>>29)&15](y);
    return {y,m,i,h,kinds[code]};
  }
  void handle(Bin& b,Entry* a,Entry* end,int id,const OrbitTable& table,bool& check){
    int m=a->m,k=a->k-3;
    b.targets[k]++;b.raw[k]+=m;b.nonfree+=(m!=16);
    int target=-1;
    std::vector<std::pair<int,int>> row;
    for(auto e=a;e<end;){
      if(e->k!=k+3||e->m!=m)throw std::runtime_error("inconsistent target shell");
      int i=e->i;int value=0;
      while(e<end&&e->i==i){
        if(e->h==1280){
          if(target!=-1||k!=int(basis[i].score>=0)||m!=basis[i].mult)throw std::runtime_error("diagonal entry");
          target=i;
        }else value+=l.h[e->h].c;
        e++;
      }
      value*=basis[i].mult;
      if(value%m)throw std::runtime_error("fractional weight");
      if(value)row.emplace_back(i,value/m);
    }
    if(!check){
      std::map<int,int> direct;
      for(auto& h:l.h){
        int r=table.find(add(a->y,neg(h.s)));
        if(r>=0)direct[owner[r]]+=h.c;
      }
      for(auto [i,c]:row)direct[i]-=c;
      for(auto item:direct)require(item.second==0,"physical pull mismatch");
      int f=table.find(a->y);
      require((f<0?-1:owner[f])==target,"physical diagonal mismatch");
      check=true;b.checks++;
    }
    if(row.empty())return;
    if(row.size()==1&&target<0){
      auto [i,c]=row[0];diag[id][i][k]+=I(m)*c*c;return;
    }
    b.rows.push_back(row.size());b.rows.push_back(m);b.rows.push_back(k);b.rows.push_back(target);
    for(auto [i,c]:row){b.rows.push_back(i);b.rows.push_back(c);}
    b.terms+=row.size();
  }
  void process(int nt,Path dir){
    for(size_t i=0;i<basis.size();i++){
      std::array<State,16> orbit;
      for(int j=0;j<16;j++)orbit[j]=point.op[j](basis[i].x);
      std::sort(orbit.begin(),orbit.end());
      auto end=std::unique(orbit.begin(),orbit.end());
      require(end-orbit.begin()==basis[i].mult,"multiplicity");
      raw.insert(raw.end(),orbit.begin(),end);
      owner.insert(owner.end(),end-orbit.begin(),i);
    }
    OrbitTable table(raw);
    std::atomic<int> next{0};std::vector<std::thread> jobs;
    for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
      for(int j=next++;j<bins;j=next++){
        auto& b=parts[j];auto& z=b.codes;
        std::sort(z.begin(),z.end());
        std::vector<Entry> groups;
        bool checked[3][3]={};
        for(size_t p=0;p<z.size();){
          size_t q=p+1;
          while(q<z.size()&&(z[q]>>34)==(z[p]>>34))q++;
          int code=z[p]&mask,h=code%1281,i=code/1281,k=kinds[code]-3;
          if(q==p+1&&!((z[p]>>33)&1)&&checked[k][0]){
            if(basis[i].mult!=16)throw std::runtime_error("missing orbit partner");
            b.targets[k]++;b.raw[k]+=16;
            if(h<1280)diag[id][i][k]+=16*l.h[h].c*l.h[h].c;
          }else{
            groups.clear();
            for(size_t r=p;r<q;r++)groups.push_back(recover(z[r]));
            if(q>p+1)std::sort(groups.begin(),groups.end(),[](const Entry& x,const Entry& y){
              return x.y==y.y?x.i<y.i:x.y<y.y;
            });
            for(size_t r=0;r<groups.size();){
              size_t end=r+1;
              while(end<groups.size()&&groups[end].y==groups[r].y)end++;
              if(r)b.collisions++;
              auto a=groups.data()+r;
              handle(b,a,groups.data()+end,id,table,checked[a->k-3][a->m!=16?2:int(end>r+1)]);
              r=end;
            }
          }
          p=q;
        }
        std::vector<U>().swap(z);
      }
    });
    for(auto& t:jobs)t.join();
    std::ofstream f(dir/"rows.bin",std::ios::binary);
    U counts[3]{},sizes[3]{},terms=0,collisions=0,nonfree=0,checks=0;
    for(auto& b:parts){
      for(int k=0;k<3;k++){counts[k]+=b.targets[k];sizes[k]+=b.raw[k];}
      terms+=b.terms;collisions+=b.collisions;nonfree+=b.nonfree;checks+=b.checks;
      f.write((char*)b.rows.data(),b.rows.size()*4);
    }
    f.close();require(bool(f),"row write");
    for(int j=1;j<nt;j++)for(size_t i=0;i<basis.size();i++)
      for(int k=0;k<3;k++)diag[0][i][k]+=diag[j][i][k];
    save(dir/"single.bin",diag[0]);
    std::ofstream log(dir/"graph.txt");
    for(int k=0;k<3;k++)log<<k+3<<" "<<counts[k]<<" "<<sizes[k]<<"\n";
    log<<raw.size()<<" "<<terms<<" "<<nonfree<<" "<<collisions<<" "<<checks<<"\n";
    std::cerr<<"configs "<<raw.size()<<" terms "<<terms<<" direct checks "<<checks<<"\n";
  }
};
int main(int argc,char**argv){
  if(argc!=7)return 1;
  Path root=argv[1],dir=argv[2];Lattice l(root/"model4.dat");
  int n=std::stoi(argv[3]),nt=std::stoi(argv[4]);
  auto basis=readbin<Candidate>(dir/"basis.bin");
  if(n>0)basis.resize(std::min(basis.size(),size_t(n)));
  Build build(l,root,basis,nt,std::stoull(argv[5]));
  build.emit(nt,argv[6]);build.process(nt,dir);
}
