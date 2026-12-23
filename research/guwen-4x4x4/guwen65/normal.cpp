// Matrix-free core part of the full variance. The third-shell profile is
// fixed in relative coordinates. Its normalization is a free coordinate.
#include "../guwen64/common.hpp"
#include "full.hpp"
#include <thread>

template<int K> struct Row {
  uint16_t col[K];
  int8_t c[K];
  double weight;
};

struct Gram {
  std::vector<Row<3>> triples;
  std::vector<Row<7>> sevens;
  std::vector<double> inverse;
  std::vector<std::vector<double>> overlaps;
  std::vector<std::vector<double>> local;
  int n;

  template<int K>
  void append(const int* col, const Parent* edge, double weight, std::vector<Row<K>>& rows) {
    Row<K> r{};
    for (int j=0; j<K; ++j) {
      r.col[j]=col[j];
      r.c[j]=edge[j].c;
    }
    r.weight=weight;
    rows.push_back(r);
  }

  Gram(const Path& root, const Path& stage, int k, int threads, double center,
       double* coupling, double* mixed, double* stats) {
    Lattice lat(root/"model4.dat");
    Action act(lat,root/"s4");
    const auto tag=tags.at(k);
    auto core=readbin<int>(root/"s4"/(tag+".labels"));
    auto labels=readbin<int>(stage/(tag+".labels"));
    auto chosen=readbin<int>(stage/"chosen.bin");
    auto ptr=readbin<int>(stage/"sameptr.bin");
    auto links=readbin<Parent>(stage/"same.bin");
    auto diag=readbin<int>(stage/(tag+".diag"));
    auto w=readbin<I>(stage/(tag+".iw"));
    auto counts=readbin<int>(stage/(tag+".counts"));
    n=*std::max_element(core.begin(),core.end())+1;
    require(n<65536 && w.size()==n+diag.size() && counts.size()==diag.size(),"basis size");
    require(labels.size()==chosen.size()*64 && ptr.size()==act.ptr.size(),"third-shell layout");
    require(threads>0 && threads<=32,"threads");
    require(act.check_rows()==1382,"parent table");
    std::vector<int> mult(n), first(n,-1);
    for (int i=0;i<raw2;i++) {
      int a=core[i];
      mult[a]++;
      if (first[a]<0) first[a]=i;
    }
    for (auto m:mult) inverse.push_back(1/std::sqrt(double(m)));
    local.resize(threads,std::vector<double>(n));
    std::vector<int> pos(act.shifts.size(),-1);
    for (size_t i=0;i<chosen.size();i++) pos[chosen[i]]=i;
    Wide norm=0;
    for (size_t i=0;i<counts.size();i++)
      norm+=Wide(counts[i])*w[n+i]*w[n+i];
    double scale=std::sqrt(double(norm));
    std::vector<double> tail(labels.size());
    for (size_t i=0;i<labels.size();i++) if (labels[i]>=0) tail[i]=w[n+labels[i]]/scale;

    // A shell row y can have several incident parents of the same smallest
    // symmetry label a. Sum over those equal to the fixed representative
    // of a, weighted by orbit size divided by the number of ties. This
    // counts every row orbit with its physical multiplicity, including
    // configurations with a non-trivial stabilizer.
    triples.reserve(k==0?100000:26000000);
    long double mass=0, number=0, d1=0, d2=0;
    std::vector<long double> b(n), f(n);
    std::vector<int> padded;
    for (int i:act.image) padded.push_back(core[i]);
    for (size_t i=inner;i<act.shifts.size();i++) {
      int degree=act.ptr[i+1]-act.ptr[i];
      require((degree==3 || degree==7) && act.shifts[i]==~U(0),"third-shell parents");
      const Parent* edges=&act.edges[act.ptr[i]];
      const int* offsets[7];
      int start[7];
      for (int j=0;j<degree;j++) {
        start[j]=edges[j].pad/64*64;
        offsets[j]=lat.sum_t[edges[j].pad%64];
      }
      for (int t=0;t<64;t++) {
        int col[7];
        int smallest=n, ties=0, hits=0;
        for (int j=0;j<degree;j++) {
          int offset=start[j]+offsets[j][t];
          int a=col[j]=padded[offset];
          if (a<smallest) {
            smallest=a;
            hits=ties=0;
          }
          if (a==smallest) {
            ties++;
            hits+=(first[a]==act.image[offset]);
          }
        }
        if (!hits) continue;
        double weight=double(mult[smallest]*hits)/ties;
        number+=weight;
        if (degree==3) append(col,edges,weight,triples);
        else append(col,edges,weight,sevens);

        int index=pos[i]*64+t;
        double v=0, u=0;
        if (index>=0 && labels[index]>=0) {
          v=tail[index];
          u=(diag[labels[index]]/16.0-center)*v;
        }
        for (int j=ptr[i];j<ptr[i+1];j++) {
          auto e=links[j];
          int src=e.pad/64*64+lat.sum_t[e.pad%64][t];
          u+=e.c*tail[src]/16.0;
        }
        mass+=weight*v*v;
        d1+=weight*v*u;
        d2+=weight*u*u;
        for (int j=0;j<degree;j++) {
          double h=weight*edges[j].c/16.0;
          b[col[j]]+=h*v;
          f[col[j]]+=h*u;
        }
      }
    }
    require(std::abs(number-347072768)<0.1 && std::abs(mass-1)<1e-8,"row multiplicities");
    for (int j=0;j<n;j++) {
      coupling[j]=b[j]*inverse[j];
      mixed[j]=f[j]*inverse[j];
    }
    // In the antisymmetric pair only the two core images can overlap.
    if (k==2) {
      auto shared=act.midpoints((root/"records/distances8.txt.words").string());
      require(shared.size()==40,"shared midpoint count");
      for (auto& u:shared) for (auto& point:{u,add(lat.curves[3],neg(u))}) {
        std::vector<double> row(n);
        for (auto& h:lat.h) {
          auto it=act.ix.find(add(point,neg(h.s)));
          if (it==act.ix.end()) continue;
          int a=core[it->second];
          row[a]+=h.c*inverse[a]/16.0;
        }
        overlaps.push_back(std::move(row));
      }
    }
    stats[0]=scale;
    stats[1]=d1;
    stats[2]=d2;
    stats[3]=mass;
    stats[4]=number;
    stats[5]=triples.size();
    stats[6]=sevens.size();
  }

  template<int K>
  void add_rows(const std::vector<Row<K>>& rows,int block,const double* x,double* z) const {
    size_t lo=rows.size()*block/local.size(), hi=rows.size()*(block+1)/local.size();
    for (size_t i=lo;i<hi;i++) {
      auto& row=rows[i];
      double value=0;
      for (int j=0;j<K;j++) value+=row.c[j]*x[row.col[j]];
      value*=row.weight;
      for (int j=0;j<K;j++) z[row.col[j]]+=row.c[j]*value;
    }
  }

  void apply(const double* x,double* z) {
    std::vector<double> raw(n);
    for (int j=0;j<n;j++) raw[j]=x[j]*inverse[j];
    std::vector<std::thread> workers;
    for (int k=0;k<int(local.size());k++) workers.emplace_back([&,k]{
      auto& sums=local[k];
      std::fill(sums.begin(),sums.end(),0.);
      add_rows(triples,k,raw.data(),sums.data());
      add_rows(sevens,k,raw.data(),sums.data());
    });
    for (auto& thread:workers) thread.join();
    for (int j=0;j<n;j++) {
      double s=0;
      for (auto& sums:local) s+=sums[j];
      z[j]=s*inverse[j]/256.0;
    }
    for (size_t i=0;i<overlaps.size();i+=2) {
      const auto& a=overlaps[i];
      const auto& b=overlaps[i+1];
      double ax=std::inner_product(a.begin(),a.end(),x,0.);
      double bx=std::inner_product(b.begin(),b.end(),x,0.);
      for (int j=0;j<n;j++) z[j]-=0.5*(ax*b[j]+bx*a[j]);
    }
  }
};

extern "C" Gram* setup(const char* root,const char* stage,int k,int threads,
                       double center,double* b,double* mixed,double* stats) {
  try { return new Gram(root,stage,k,threads,center,b,mixed,stats); }
  catch (const std::exception& e) { std::cerr << e.what() << "\n"; return nullptr; }
}
extern "C" void apply(Gram* op,const double* x,double* z) { op->apply(x,z); }
extern "C" void release(Gram* op) { delete op; }
