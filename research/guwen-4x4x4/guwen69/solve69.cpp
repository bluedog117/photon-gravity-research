// Each unknown is an increment to round 68. The frozen fourth-shell
// amplitudes produce a nonzero mixed term but no quadratic shell-five term.
#include "../guwen66/channel.hpp"
using Vec=std::vector<double>;
struct Edge{int i,k,w;
 bool operator<(const Edge& b)const{return std::tie(i,k,w)<std::tie(b.i,b.k,b.w);}
};
struct Gram{
 Path dir;
 int n,nt;
 std::vector<Candidate> b;
 std::vector<std::array<I,3>> single;
 std::vector<int> rows;
 std::vector<size_t> start;
 std::vector<I> diag,mult,t4;
 std::vector<Vec> work;
 std::vector<bool> linked;
 std::vector<Edge> hops,extra;
 Gram(Path dir,int threads):dir(dir),nt(threads){
   b=readbin<Candidate>(dir/"basis.bin");n=b.size();require(n==447768,"size");
   single=readbin<std::array<I,3>>(dir/"single.bin");t4=readbin<I>(dir/"t4.bin");
   require(int(t4.size())==n&&int(single.size())==n,"tables");
   rows=readbin<int>(dir/"rows.bin");
   linked.resize(n);work.resize(nt,Vec(n));
   for(auto& a:b){diag.push_back(a.diag);mult.push_back(a.mult);}
   start.push_back(0);
   for(size_t j=0;j<rows.size();){
      int len=rows[j],m=rows[j+1],k=rows[j+2],t=rows[j+3];
      if(len<1||len>1280||k<0||k>1||m<1||m>16)throw std::runtime_error("row");
      if(t>=0){
        require(m==mult.at(t)&&!linked[t]&&!k,"linked");linked[t]=true;
        for(int i=0;i<len;i++)hops.push_back({t,rows[j+4+2*i],m*rows[j+5+2*i]});
      }
      j+=4+2*len;
      if(start.size()<size_t(nt)&&j>=rows.size()*start.size()/nt)start.push_back(j);
      if(j>rows.size())throw std::runtime_error("truncated");
   }
   start.push_back(rows.size());require(start.size()==size_t(nt+1),"workers");
   std::ifstream f(dir/"correction.txt");int i,k,v;
   while(f>>i>>k>>v)extra.push_back({i+444254,k+444254,v});
   require(f.eof()&&extra.size()==18854,"contact matrix");
   for(auto* a:{&hops,&extra}){
     std::sort(a->begin(),a->end());
     for(auto e:*a)require(e.i<n&&e.k<n&&std::binary_search(a->begin(),a->end(),Edge{e.k,e.i,e.w}),"Hermitian");
   }
   std::cerr<<"weighted Hermitian entries "<<hops.size()<<" contact "<<extra.size()<<"\n";
 }
 void apply(const Vec& x,Vec& q,double lambda,double var){
    std::vector<std::thread> pool;
    for(int id=0;id<nt;id++)pool.emplace_back([&,id]{
       auto& y=work[id];std::fill(y.begin(),y.end(),0.);
       auto p=rows.data()+start[id],end=rows.data()+start[id+1];
       while(p!=end){
         int len=p[0],m=p[1],t=p[3];p+=4;
         double a=(t<0?0.:(diag[t]-lambda)*x[t]);
         for(int k=0;k<len;k++)a+=p[2*k+1]*x[p[2*k]];
         a*=m;
         if(t>=0)y[t]+=(diag[t]-lambda)*a;
         for(int k=0;k<len;k++)y[p[2*k]]+=p[2*k+1]*a;
         p+=2*len;
       }
    });
    for(auto& job:pool)job.join();
    for(int i=0;i<n;i++){
       double d=diag[i]-lambda;
       q[i]=(single[i][0]+single[i][1]+mult[i]*((linked[i]?0.:d*d)-var))*x[i];
       for(auto& w:work)q[i]+=w[i];
    }
    for(auto e:extra)q[e.i]+=e.w*x[e.k];
 }
 double dot(const Vec& x,const Vec& y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);}
 void measure(const std::string& tag,const std::vector<I>& x){
   Wide norm=0,overlap=0,mixed=0,own=0,from4=0,c3=0,c4=0,q3=0,q4=0,cross=0;
   for(int i=0;i<n;i++){
     I v=x[i];require(std::abs(v)<(1LL<<42),"increment range");
     Wide a=Wide(mult[i])*v;
     norm+=a*v;overlap+=a*b[i].parent;mixed+=a*b[i].first;own+=a*diag[i]*v;
     from4+=a*t4[i];c3+=a*b[i].b3;c4+=a*(b[i].second-b[i].b3);
     q3+=Wide(v)*v*single[i][0];q4+=Wide(v)*v*single[i][1];
     if(!linked[i])q3+=a*v*diag[i]*diag[i];
   }
   for(auto e:hops)own+=Wide(x[e.i])*e.w*x[e.k];
   for(auto e:extra)cross+=Wide(x[e.i])*e.w*x[e.k];
   for(size_t j=0;j<rows.size();){
      int len=rows[j],m=rows[j+1],k=rows[j+2],t=rows[j+3];j+=4;
      I v=t<0?0:diag[t]*x[t];
      for(int i=0;i<len;i++,j+=2)v+=rows[j+1]*x[rows[j]];
      (k?q4:q3)+=Wide(v)*v*m;
   }
   std::ofstream out(dir/(tag+".moments"));
   for(auto v:{norm,overlap,mixed,own,from4,c3,c4,q3,q4,cross})out<<decimal(v)<<"\n";
   out<<hops.size()<<" "<<extra.size()<<"\n";out.close();require(bool(out),"moment write");
 }
 void solve(std::string tag,int cut,double lambda,double var,double tol){
   Vec x(n),p(n),rhs(n),pre(n),r(n),z(n),q(n);
   for(int i=0;i<cut;i++){
     double a=diag[i]-lambda;
     pre[i]=1./(mult[i]*(a*a+94464.));
     r[i]=rhs[i]=mult[i]*(2.*lambda*b[i].first-b[i].second+(var-lambda*lambda)*b[i].parent);
     p[i]=z[i]=pre[i]*r[i];
   }
   std::ofstream log(dir/(tag+".log"));log<<std::setprecision(17);
   double rz=dot(r,z),init=rz;
   for(int k=1;k<=240;k++){
      apply(p,q,lambda,var);
      double den=dot(p,q);require(den>0,"Gram positive");
      double a=rz/den;
      for(int i=0;i<cut;i++){
        x[i]+=a*p[i];r[i]-=a*q[i];z[i]=r[i]*pre[i];
      }
      double next=dot(z,r),err=sqrt(next/init);
      log<<k<<" "<<err<<" "<<dot(rhs,x)<<"\n";
      if(k%10==0)std::cerr<<tag<<" step "<<k<<" "<<err<<"\n";
      if(err<tol){
        apply(x,q,lambda,var);
        for(int i=0;i<cut;i++){r[i]=rhs[i]-q[i];z[i]=pre[i]*r[i];}
        double check=sqrt(dot(r,z)/init);require(check<1.02*tol,"true linear residual");
        log<<k<<" "<<check<<" "<<dot(rhs,x)<<"\n";
        std::vector<I> answer(n);
        for(int i=0;i<n;i++)answer[i]=std::llround(x[i]);
        save(dir/(tag+".iw"),answer);measure(tag,answer);
        std::cerr<<tag<<" finished "<<k<<" recomputed "<<check<<"\n";return;
      }
      for(int i=0;i<cut;i++)p[i]=z[i]+(next/rz)*p[i];
      rz=next;
   }
   throw std::runtime_error("PCG limit");
 }
};
int main(int argc,char**argv){
 if(argc!=4)return 1;
 Path dir=argv[1];Gram g(dir,std::stoi(argv[2]));
 std::ifstream jobs(argv[3]);std::string tag;int cut;double center,var,tol;
 while(jobs>>tag>>cut>>center>>var>>tol){
    if(tol>0)g.solve(tag,cut,center,var,tol);
    else g.measure(tag,readbin<I>(dir/(tag+".iw")));
 }
 require(jobs.eof(),"solve plan");
}
