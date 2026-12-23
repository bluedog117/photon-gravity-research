// Matrix-free full variance and approximate inverse in the increment space.
// The fifth-shell contractions are streamed from row5_*.bin for every new
// Krylov direction. Only the preconditioner uses a diagonal approximation.
#define GUWEN67_LIB
#include "solve.cpp"
#include "pack.hpp"
struct Operator: Gram {
  Path path;
  std::vector<I> single5;
  Operator(Path dir,int p):Gram(dir,p),path(dir),single5(readbin<I>(dir/"single5.bin")){}
  void far(const Vec& x,Vec& y){
    std::vector<std::thread> jobs;
    int c[4]={-24,-6,-3,3};
    for(int id=0;id<nt;id++)jobs.emplace_back([&,id]{
      auto& out=sums[id];std::fill(out.begin(),out.end(),0.);
      for(int j=id;j<bins;j+=nt){
        auto a=readbin<uint32_t>(path/("row5_"+std::to_string(j)+".bin"));
        size_t p=0;
        for(size_t t=0;t<a.size();t++)if(a[t]>>24){
          double v=0;
          for(size_t k=p;k<=t;k++){
            int i=a[k]&0x3fffff;
            v+=mult[i]*c[(a[k]>>22)&3]*x[i];
          }
          v/=a[t]>>24;
          for(size_t k=p;k<=t;k++){
            int i=a[k]&0x3fffff;
            out[i]+=mult[i]*c[(a[k]>>22)&3]*v;
          }
          p=t+1;
        }
        require(p==a.size(),"row end");
      }
    });
    for(auto& t:jobs)t.join();
    for(int i=0;i<n;i++){
      y[i]+=(single5[i]-single[i][2])*x[i];
      for(auto& t:sums)y[i]+=t[i];
    }
  }
  void action(const double* x,double* h,double* hh,const I* precomputed){
    Vec a(n),b(n);
    for(int i=0;i<n;i++){a[i]=x[i];h[i]=mult[i]*d[i]*a[i];}
    for(auto e:edges)h[e.r]+=e.w*a[e.c];
    apply(a,b,0.,n);
    if(precomputed)for(int i=0;i<n;i++)b[i]+=precomputed[i];
    else far(a,b);
    std::copy(b.begin(),b.end(),hh);
  }
  int invert(const double* rhs,double* out,double lambda){
    Vec x(n),r(rhs,rhs+n),p(n),z(n),pre(n),q(n);
    for(int i=0;i<n;i++){
      double a=d[i]-lambda;
      pre[i]=1./(mult[i]*(a*a+94464.));
      p[i]=z[i]=pre[i]*r[i];
    }
    double rz=dot(r,z),start=rz;
    for(int step=1;step<=160;step++){
      apply(p,q,lambda,n);
      double alpha=rz/dot(p,q);
      for(int i=0;i<n;i++){
        x[i]+=alpha*p[i];r[i]-=alpha*q[i];z[i]=pre[i]*r[i];
      }
      double next=dot(r,z);
      if(next<start*1.e-11){
        std::copy(x.begin(),x.end(),out);return step;
      }
      for(int i=0;i<n;i++)p[i]=z[i]+next/rz*p[i];
      rz=next;
    }
    return -1;
  }
};
extern "C" Operator* setup(const char* dir,int nt){return new Operator(dir,nt);}
extern "C" void action(Operator* op,const double* x,double* h,double* hh,const I* pre){op->action(x,h,hh,pre);}
extern "C" int invert(Operator* op,const double* x,double* y,double lambda){return op->invert(x,y,lambda);}
extern "C" void release(Operator* op){delete op;}
