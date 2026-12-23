// Compress shell-five target orbits. The short fingerprint is an index only.
// Every tie is resolved with the full 384-trit key. Rows with only one
// incident edge are accumulated separately in the exact diagonal.
#include "pack.hpp"
struct Stats {
  U rows=0,raw=0,checks=0,split=0,edges=0,kept=0,nonfree=0,high=0;
  std::vector<I> single;
};
inline int encode(int c){
  switch(c){case -24:return 0;case -6:return 1;case -3:return 2;case 3:return 3;}
  throw std::runtime_error("unknown coefficient");
}
int main(int argc,char** argv){
  if(argc!=4)return 1;
  Path root=argv[1],dir=argv[2];int nt=std::stoi(argv[3]);
  Lattice l(root/"model4.dat");Point group(l,root);
  auto basis=readbin<Candidate>(dir/"basis.bin");
  require(basis.size()<(1u<<22),"packed index");
  std::vector<State> raw;raw.reserve(basis.size());
  std::vector<int> mult;
  for(auto& a:basis){raw.push_back(a.x);mult.push_back(a.mult);}
  OrbitTable table(raw);
  std::vector<Stats> partial(nt);
  std::atomic<int> next{0};std::vector<std::thread> jobs;
  for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
    auto& stat=partial[id];stat.single.resize(basis.size());
    std::vector<Entry> hits;
    for(int j=next++;j<bins;j=next++){
      auto z=readbin<U>(bucket(dir,j));stat.edges+=z.size();
      std::vector<uint32_t> stream;stream.reserve(z.size());
      std::sort(z.begin(),z.end());
      bool tested[3]={};
      for(size_t p=0;p<z.size();){
        size_t q=p+1;
        while(q<z.size()&&(z[p]>>header)==(z[q]>>header))q++;
        if(q==p+1&&!((z[p]>>36)&1)&&tested[0]){
          uint32_t code=uint32_t(z[p]);int i=code/1281,h=code%1281;
          stat.high+=code>>31;
          if(mult[i]!=16||h>=1280)throw std::runtime_error("singleton stabilizer");
          int c=l.h[h].c;
          stat.rows++;stat.raw+=16;stat.single[i]+=16*c*c;
        }else{
          hits.clear();
          for(size_t a=p;a<q;a++){
            hits.push_back(recover(l,group,basis,z[a],true));
            stat.high+=uint32_t(z[a])>>31;
          }
          if(hits.size()>1)std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.y<b.y;});
          for(size_t a=0;a<hits.size();){
            size_t b=a+1;
            while(b<hits.size()&&hits[b].y==hits[a].y)b++;
            if(a)stat.split++;
            int m=hits[a].m,k=m<16?2:int(b>a+1);
            stat.rows++;stat.raw+=m;stat.nonfree+=(m<16);
            if(!tested[k]){
              std::map<int,int> direct;
              for(auto& h:l.h){
                int r=locate(group,table,add(hits[a].y,neg(h.s)));
                if(r>=0)direct[r]+=m*h.c;
              }
              for(size_t t=a;t<b;t++)direct[hits[t].i]-=mult[hits[t].i]*l.h.at(hits[t].h).c;
              for(auto e:direct)require(e.second==0,"direct fifth row");
              require(locate(group,table,hits[a].y)<0,"fifth inside support");
              tested[k]=true;stat.checks++;
            }
            if(k==0){
              int c=l.h.at(hits[a].h).c;
              require(mult[hits[a].i]==16,"singleton source");
              stat.single[hits[a].i]+=16*c*c;
            }else{
              unsigned deg=0;
              for(size_t t=a;t<b;t++){
                auto& e=hits[t];
                if(e.m!=m||e.h>=1280)throw std::runtime_error("row");
                deg+=mult[e.i];
                uint32_t item=e.i|(encode(l.h[e.h].c)<<22);
                if(t+1==b)item|=uint32_t(m)<<24;
                stream.push_back(item);
              }
              if(deg%m||deg/m>1280)throw std::runtime_error("row multiplicity");
            }
            a=b;
          }
        }
        p=q;
      }
      stat.kept+=stream.size();
      save(dir/("row5_"+std::to_string(j)+".bin"),stream);
    }
  });
  for(auto& job:jobs)job.join();
  Stats s;s.single.resize(basis.size());
  for(auto& a:partial){
    s.rows+=a.rows;s.raw+=a.raw;s.split+=a.split;s.checks+=a.checks;s.nonfree+=a.nonfree;
    s.edges+=a.edges;s.kept+=a.kept;s.high+=a.high;
    for(size_t i=0;i<basis.size();i++)s.single[i]+=a.single[i];
  }
  auto degree=readbin<int>(dir/"degree.bin");
  require(s.edges==std::accumulate(degree.begin(),degree.end(),U(0))&&s.checks>=bins*2,"edge count");
  save(dir/"single5.bin",s.single);
  std::ofstream f(dir/"fifth.txt");
  f<<s.edges<<" "<<s.rows<<" "<<s.raw<<" "<<s.kept<<" "<<s.checks<<" "<<s.nonfree<<" "<<s.split<<" "<<s.high<<"\n";
  std::cerr<<"fifth edges "<<s.edges<<" kept "<<s.kept<<" rows "<<s.rows<<" raw "<<s.raw<<" checked "<<s.checks<<"\n";
}
