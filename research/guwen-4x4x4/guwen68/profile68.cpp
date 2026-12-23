// Exact row-by-row check of new third-shell input and new fourth-shell score.
// Report the actual row moments for each disjoint portion of the support.
#include "../guwen66/channel.hpp"
struct Part{
 Wide n=0,a=0,b=0;
 void add(I m,I w,Wide h){n+=Wide(m)*w*w;a+=Wide(m)*w*h;b+=m*h*h;}
 void print(std::ostream& f)const{f<<decimal(n)<<" "<<decimal(a)<<" "<<decimal(b)<<"\n";}
};
int main(int argc,char**argv){
 if(argc<3)return 1;
 Path dir=argv[1];
 auto b=readbin<Candidate>(dir/"basis.bin");
 auto r=readbin<int>(dir/"rows.bin");
 auto row=readbin<int>(dir/"add3map.bin");
 auto mag=readbin<I>(dir/"mags.bin");
 size_t n=b.size();
 constexpr size_t prev4=2216496,all4=4116496,new3=4128186;
 require(n==4194112&&row.size()==mag.size(),"sizes");
 for(int it=2;it<argc;it++){
   std::string tag=argv[it];auto u=readbin<I>(dir/(tag+".iw"));require(u.size()==n,"input");
   bool check=tag=="old";
   std::vector<Wide> h(n);
   for(size_t i=0;i<n;i++)h[i]=b[i].first+Wide(b[i].diag)*u[i]+7054*Wide(u[i]+b[i].parent);
   std::vector<Wide> low;
   if(check)low=h;
   for(size_t j=0;j<r.size();){
     int len=r.at(j),t=r.at(j+3);
     require(len>=1&&len<=1280&&j+4+2*len<=r.size(),"row");
     if(t>=0){
       require(r[j+1]==b.at(t).mult,"multiplicity");
       for(int a=0;a<len;a++){
         int z=r[j+4+2*a];Wide v=Wide(r[j+5+2*a])*u.at(z);
         h[t]+=v;
         if(check&&size_t(z)>=all4)low[t]+=v;
       }
     }
     j+=4+2*len;
   }
   if(check){
     for(size_t i=prev4;i<all4;i++)require((low[i]<0?-low[i]:low[i])==b[i].score,"fourth score");
     for(size_t i=0;i<row.size();i++){
       Wide s=h.at(new3+row[i]);
       require((s<0?-s:s)==mag[i],"upper row ranking mismatch");
     }
     std::cerr<<"verified all "<<all4-prev4<<" new fourth scores and "<<row.size()<<" old omitted third rows\n";
   }
   Part p[5];
   for(size_t i=0;i<n;i++){
     int k=i<prev4?0:i<all4?1:i>=new3?4:b[i].score==-2?2:3;
     p[k].add(b[i].mult,b[i].parent+u[i],h[i]);
   }
   std::ofstream out(dir/(tag+".parts"));
   for(auto& x:p)x.print(out);
   require(bool(out),"write");
 }
}
