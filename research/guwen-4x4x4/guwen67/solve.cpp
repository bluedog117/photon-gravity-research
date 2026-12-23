#include "../guwen66/channel.hpp"
using Vec=std::vector<double>;
using Diag=std::array<I,3>;
struct Edge {int r,c,w;bool operator<(const Edge& e)const{return r!=e.r?r<e.r:c<e.c;}};
struct Gram {
  std::vector<Candidate> basis;
  std::vector<Diag> single;
  std::vector<int> data;
  int n,nt;
  std::vector<size_t> start;
  std::vector<Vec> sums;
  std::vector<I> mult,d;
  std::vector<Edge> edges;
  std::vector<char> linked;
  Gram(Path dir,int jobs):basis(readbin<Candidate>(dir/"basis.bin")),single(readbin<Diag>(dir/"single.bin")),
    data(readbin<int>(dir/"rows.bin")),n(basis.size()),nt(jobs),sums(nt,Vec(n)),linked(n){
    require(n>0&&n==int(single.size())&&nt>0,"sizes");
    for(auto& a:basis){mult.push_back(a.mult);d.push_back(a.diag);}
    start.push_back(0);
    for(size_t j=0;j<data.size();){
      int len=data[j],m=data[j+1],k=data[j+2],t=data[j+3];
      if(t>=0){
        require(m==mult.at(t)&&!linked[t]&&k==int(basis[t].score>=0),"linked");
        linked[t]=1;
        for(int i=0;i<len;i++)edges.push_back({t,data[j+4+2*i],m*data[j+5+2*i]});
      }
      if(len<1||len>1280||k<0||k>2||m<1||m>16)throw std::runtime_error("row");
      j+=4+2*len;
      if(start.size()<size_t(nt)&&j>=data.size()*start.size()/nt)start.push_back(j);
      if(j>data.size())throw std::runtime_error("truncated");
    }
    start.push_back(data.size());require(start.size()==size_t(nt+1),"block split");
    std::sort(edges.begin(),edges.end());
    for(auto e:edges){
      auto it=std::lower_bound(edges.begin(),edges.end(),Edge{e.c,e.r,0});
      if(it==edges.end()||it->r!=e.c||it->c!=e.r||it->w!=e.w)throw std::runtime_error("T44 not Hermitian");
    }
    std::cerr<<"weighted Hermitian edges "<<edges.size()<<"\n";
  }
  // Preconditioned normal equation. All paths through shells 0..4 are
  // included; shell 5 is initially represented by the sum of edge squares.
  // certify.py always replaces the latter by the exact coherent sum.
  void apply(const Vec& x,Vec& out,double lambda,int cut){
    std::vector<std::thread> jobs;
    for(int k=0;k<nt;k++)jobs.emplace_back([&,k]{
      auto& s=sums[k];std::fill(s.begin(),s.end(),0.);
      const int* a=data.data()+start[k];const int* end=data.data()+start[k+1];
      while(a<end){
        int len=*a,m=a[1],t=a[3];a+=4;
        double z=t>=0?(d[t]-lambda)*x[t]:0.;
        for(int j=0;j<len;j++)z+=a[2*j+1]*x[a[2*j]];
        z*=m;
        if(t>=0)s[t]+=(d[t]-lambda)*z;
        for(int j=0;j<len;j++)s[a[2*j]]+=a[2*j+1]*z;
        a+=2*len;
      }
    });
    for(auto& t:jobs)t.join();
    for(int i=0;i<cut;i++){
      double y=single[i][0]+single[i][1]+single[i][2];
      if(!linked[i])y+=mult[i]*(d[i]-lambda)*(d[i]-lambda);
      y*=x[i];
      for(auto& s:sums)y+=s[i];
      out[i]=y;
    }
  }
  static double dot(const Vec& x,const Vec& y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);}
  Vec solve(int cut,double lambda,std::ostream& log,const std::vector<I>& correction){
    Vec x(n),r(n),p(n),z(n),pre(n),q(n),b(n);
    for(int i=0;i<cut;i++){
      double a=d[i]-lambda;
      pre[i]=1./(mult[i]*(a*a+94464.));
      // Inner corrections overlap the original vector. The last term
      // is zero only for the genuinely new fourth-shell directions.
      double overlap=basis[i].score<0?basis[i].parent:0.;
      r[i]=b[i]=mult[i]*(2.*lambda*basis[i].first-basis[i].second-lambda*lambda*overlap);
      if(!correction.empty())r[i]=b[i]=b[i]-correction.at(i);
      p[i]=z[i]=pre[i]*r[i];
    }
    double rz=dot(r,z),initial=rz;
    for(int step=1;step<=200;step++){
      apply(p,q,lambda,cut);
      double den=dot(p,q);require(den>0,"positive Gram");
      double alpha=rz/den;
      for(int i=0;i<cut;i++){
        x[i]+=alpha*p[i];r[i]-=alpha*q[i];z[i]=pre[i]*r[i];
      }
      double next=dot(r,z),ratio=std::sqrt(next/initial);
      log<<step<<" "<<std::setprecision(17)<<ratio<<" "<<dot(b,x)<<"\n";
      if(step%5==0)std::cerr<<"pcg "<<step<<" "<<ratio<<"\n";
      if(ratio<1e-9){
        apply(x,q,lambda,cut);
        for(int i=0;i<cut;i++){r[i]=b[i]-q[i];z[i]=pre[i]*r[i];}
        require(std::sqrt(dot(r,z)/initial)<1.1e-9,"recomputed error");
        return x;
      }
      for(int i=0;i<cut;i++)p[i]=z[i]+(next/rz)*p[i];
      rz=next;
    }
    throw std::runtime_error("PCG did not converge");
  }
  void measure(const std::vector<I>& u,Path dest){
    require(u.size()==size_t(n),"coefficient size");
    Wide norm=0,a=0,b3=0,b4=0,self=0,term[3]={};
    for(int i=0;i<n;i++){
      I v=u[i];
      require(v>-(I(1)<<42)&&v<(I(1)<<42),"coefficient range");
      Wide mv=Wide(mult[i])*v;
      norm+=mv*v;
      a+=mv*basis[i].first;
      b3+=mv*basis[i].b3;
      b4+=mv*(basis[i].second-basis[i].b3);
      self+=mv*d[i]*v;
      for(int k=0;k<3;k++)term[k]+=Wide(v)*v*single[i][k];
      if(!linked[i])term[basis[i].score>=0]+=mv*v*d[i]*d[i];
    }
    Wide self3=0;
    for(int i=0;i<n;i++)if(basis[i].score<0)self3+=Wide(mult[i])*u[i]*d[i]*u[i];
    for(auto e:edges){
      Wide z=Wide(u[e.r])*u[e.c]*e.w;
      self+=z;
      if(basis[e.r].score<0)self3+=z;
    }
    Path low=dest;low.replace_extension(".low");
    std::ofstream(low)<<decimal(self3)<<"\n";
    for(size_t j=0;j<data.size();){
      int len=data[j],m=data[j+1],k=data[j+2],t=data[j+3];j+=4;
      I v=t>=0?d[t]*u[t]:0;
      for(int a=0;a<len;a++,j+=2)v+=u[data[j]]*data[j+1];
      term[k]+=Wide(v)*v*m;
    }
    std::ofstream out(dest);
    out<<edges.size()<<"\n";
    for(Wide x:{norm,a,self,b3,b4,term[0],term[1],term[2]})out<<decimal(x)<<"\n";
    require(bool(out),"write moments");
  }
};
#ifndef GUWEN67_LIB
int main(int argc,char**argv){
  if(argc!=7)return 1;
  Path dir=argv[1];std::string name=argv[2];
  Gram g(dir,std::stoi(argv[3]));int cut=std::stoi(argv[4]);if(!cut)cut=g.n;
  require(cut<=g.n&&cut>0,"cut");
  std::vector<I> u(g.n);
  if(std::string(argv[6])=="check"){
    u=readbin<I>(dir/(name+".iw"));
  }else{
    double lambda=std::stod(argv[5]);std::ofstream log(dir/(name+".log"));
    std::vector<I> correction;
    if(std::string(argv[6])!="solve")correction=readbin<I>(dir/argv[6]);
    auto result=g.solve(cut,lambda,log,correction);
    for(int i=0;i<g.n;i++)u[i]=std::llround(result[i]);
    save(dir/(name+".iw"),u);
  }
  g.measure(u,dir/(name+".moments"));
}

#endif
