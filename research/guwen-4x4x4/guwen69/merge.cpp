// Contract the fixed fourth-shell column into the mixed moments for all
// variable directions. The round-68 action on shell 5 stays unchanged.
#include "pack.hpp"
constexpr int NF=4116496;
struct Term {Wide lo=0,hi=0;I single[2]={},first=0,from4=0;};
struct Stats {
 U count=0,near[2]={},multi=0,conflicts=0,checks=0,packed=0;
 std::vector<Term> terms;
};
I narrow(Wide x){require(x>=INT64_MIN&&x<=INT64_MAX,"overflow");return I(x);}
int main(int argc,char**argv){
 if(argc!=6)return 1;
 Path root=argv[1],base=argv[2],dir=argv[3],disk=argv[4];int nt=std::stoi(argv[5]);
 Lattice l(root/"model4.dat");Point point(l,root);
 auto b=readbin<Candidate>(base/"basis.bin");
 auto v=readbin<I>(base/"joint.iw");
 auto local=readbin<Candidate>(dir/"local.bin");
 int n=local.size();
 std::vector<I> offset(n);
 for(int i=0;i<11690;i++)offset[i]=v[NF+i];
 for(int i=0;i<65926;i++)offset[111690+i]=v[4128186+i];
 b.resize(NF);v.resize(NF);
 b.insert(b.end(),local.begin(),local.end());v.insert(v.end(),offset.begin(),offset.end());
 save(dir/"offset.bin",offset);
 std::vector<State> keys;keys.reserve(b.size());for(auto& c:b)keys.push_back(c.x);
 OrbitTable index(keys);
 for(int i=0;i<int(b.size());i++)require(index.find(b[i].x)==i,"duplicate direction");
 std::vector<Stats> part(nt);std::atomic<int> next{0};std::vector<std::thread> jobs;
 for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
   auto& s=part[id];s.terms.resize(n);
   std::vector<Entry> cluster;std::vector<std::pair<int,int>> row;
   for(int j=next++;j<bins;j=next++){
     std::vector<int> rows;auto z=readbin<U>(disk/("u"+std::to_string(j)+".bin"));
     for(std::string prefix:{"f","x"}){
       auto other=readbin<U>(disk/(prefix+std::to_string(j)+".bin"));
       z.insert(z.end(),other.begin(),other.end());
     }
     s.count+=z.size();
     std::sort(z.begin(),z.end());
     bool tested[2][3]{};
     for(size_t p=0,q=0;p<z.size();p=q){
       q=p+1;while(q<z.size()&&z[q]>>header==z[p]>>header)q++;
       int k0=(z[p]>>38)&1;
       U code=z[p]&mask;int i0=code/1281,h0=code%1281;
       if(q==p+1&&h0<1280&&!((z[p]>>37)&1)&&tested[k0][0]){
          require(b[i0].mult==16,"unpaired stabilizer");s.near[k0]++;
          if(i0>=NF){
            auto& t=s.terms[i0-NF];I c=l.h[h0].c;t.single[k0]+=16*c*c;
            (k0?t.hi:t.lo)+=Wide(16)*c*c*v[i0];
          }
          continue;
       }
       cluster.clear();
       for(size_t a=p;a<q;a++)cluster.push_back(recover(l,point,b,z[a],false));
       if(cluster.size()>1)std::sort(cluster.begin(),cluster.end(),[](auto& x,auto& y){return x.y==y.y?x.i<y.i:x.y<y.y;});
       for(size_t a=0,c=0;a<cluster.size();a=c){
         c=a+1;while(c<cluster.size()&&cluster[c].y==cluster[a].y)c++;
         int m=cluster[a].m,k=cluster[a].k-3;
         if(a)s.conflicts++;if(c>a+1)s.multi++;
         s.near[k]++;
         int target=-1;Wide value=0,from4=0;
         row.clear();
         for(size_t r=a;r<c;){
           int i=cluster[r].i,coef=0;
           while(r<c&&cluster[r].i==i){
              auto& e=cluster[r++];
              require(e.k==k+3&&e.m==m,"row group");
              if(e.h==1280){
                require(target==-1&&b[i].mult==m&&k==int(i<NF),"diagonal");
                target=i;value+=Wide(b[i].diag)*v[i];
              }else coef+=l.h[e.h].c;
           }
           coef*=b[i].mult;require(coef%m==0,"physical entry");coef/=m;
           value+=Wide(coef)*v[i];
           if(i<NF)from4+=Wide(coef)*v[i];else if(coef)row.emplace_back(i-NF,coef);
         }
         int type=(m<16?2:int(c>a+1));
         if(!tested[k][type]){
           std::map<int,int> direct;
           for(auto& h:l.h){
             int r=locate(point,index,add(cluster[a].y,neg(h.s)));
             if(r>=0)direct[r]+=h.c*m;
           }
           for(size_t r=a;r<c;r++){
              auto& z=cluster[r];if(z.h!=1280)direct[z.i]-=l.h[z.h].c*b[z.i].mult;
           }
           for(auto it:direct)require(it.second==0,"direct incoming row");
           require(locate(point,index,cluster[a].y)==target,"diagonal lookup");
           tested[k][type]=true;s.checks++;
         }
         int t=target>=NF?target-NF:-1;
         if(t>=0){
           auto& z=s.terms[t];
           z.first=narrow(value);z.from4=narrow(from4);z.lo+=value*m*local[t].diag;
         }
         for(auto [i,h]:row){
           auto& z=s.terms[i];(k?z.hi:z.lo)+=value*m*h;
         }
         if(row.empty())continue;
         if(t<0&&row.size()==1){
           auto [i,h]=row[0];s.terms[i].single[k]+=I(m)*h*h;continue;
         }
         rows.push_back(row.size());rows.push_back(m);rows.push_back(k);rows.push_back(t);
         for(auto [i,h]:row){rows.push_back(i);rows.push_back(h);}
         s.packed+=row.size();
       }
     }
     save(disk/("r"+std::to_string(j)+".bin"),rows);
   }
 });
 for(auto& t:jobs)t.join();
 std::vector<Diag> single(n);std::vector<I> t4(n);
 for(int i=0;i<n;i++){
    Wide lo=0,hi=0;auto& a=local[i];
    for(auto& s:part){
      auto& z=s.terms[i];lo+=z.lo;hi+=z.hi;a.first+=z.first;t4[i]+=z.from4;
      for(int k=0;k<2;k++)single[i][k]+=z.single[k];
    }
    require(lo%a.mult==0&&hi%a.mult==0,"multiplicity");
    a.b3=narrow(a.b3+lo/a.mult);
    a.second=narrow(a.second+(lo+hi)/a.mult);
    a.parent+=offset[i];
 }
 auto mag=readbin<I>(dir/"mags.bin");auto mapping=readbin<int>(dir/"add3map.bin");
 for(size_t i=1000000;i<mag.size();i++){
    auto& a=local[111690+mapping[i]];
    require(a.parent==0&&std::abs(a.first)==mag[i],"ranked third amplitude");
 }
 save(dir/"basis.bin",local);save(dir/"t4.bin",t4);save(dir/"single.bin",single);
 std::ofstream out(dir/"rows.bin",std::ios::binary);
 for(int j=0;j<bins;j++){
   auto r=readbin<int>(disk/("r"+std::to_string(j)+".bin"));
   out.write((char*)r.data(),4*r.size());
 }
 out.close();require(bool(out),"row stream");
 Stats s;
 for(auto& p:part){
   s.count+=p.count;s.near[0]+=p.near[0];s.near[1]+=p.near[1];s.multi+=p.multi;
   s.conflicts+=p.conflicts;s.checks+=p.checks;s.packed+=p.packed;
 }
 require(s.count==U(1281)*n+50195120,"action coverage");
 std::ofstream log(dir/"graph.txt");log<<n<<" "<<s.count<<" "<<s.near[0]<<" "<<s.near[1]<<" "<<s.multi<<" "<<s.conflicts<<" "<<s.checks<<" "<<s.packed<<"\n";
 std::cerr<<"measured "<<s.count<<" records and checked every new third residual, packed "<<s.packed<<" nontrivial entries\n";
}
