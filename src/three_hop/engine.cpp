// Exact mod-3 states in two 48-bit planes. Model coefficients are multiples of 1/16.
// No amplitude thresholding. C++17, little-endian binary exchange with run.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using U=uint64_t;
constexpr U MASK=(1ULL<<48)-1;
struct State {
    U a=0,b=0;
    bool operator==(const State& y)const{return a==y.a&&b==y.b;}
    bool operator<(const State& y)const{return a<y.a||(a==y.a&&b<y.b);}
};
U mix(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
struct Hash{size_t operator()(State s)const{return mix(s.a)^mix(s.b+0x9e3779b97f4a7c15ULL);}};
State add(State x,State y){
    U x0=MASK^(x.a|x.b),y0=MASK^(y.a|y.b);
    return {(x0&y.a)|(x.a&y0)|(x.b&y.b),(x0&y.b)|(x.b&y0)|(x.a&y.a)};
}
U perm(U x,int a){
    if(a&1)x=((x&0x555555555555ULL)<<1)|((x&0xaaaaaaaaaaaaULL)>>1);
    if(a&2)x=((x&0x333333333333ULL)<<2)|((x&0xccccccccccccULL)>>2);
    if(a&4)x=((x&0x0f0f0f0f0f0fULL)<<4)|((x&0xf0f0f0f0f0f0ULL)>>4);
    return x;
}
State translate(State x,int a){return {perm(x.a,a),perm(x.b,a)};}
int chi(int a){return __builtin_popcount((unsigned)a)%2 ? -1:1;}
struct Canon{State r;int phase=1,size=1;bool good=true;};
Canon canon(State x){
    Canon c;c.r=x;int stab=0;
    for(int a=0;a<8;++a){
        State y=translate(x,a);
        if(y==x){++stab;if(chi(a)==-1)c.good=false;}
        if(y<c.r){c.r=y;c.phase=chi(a);}
    }
    c.size=8/stab;return c;
}
struct Term{State s;int c;};
vector<Term> terms;vector<State> qs;int const16;
void loadmodel(string f){
    ifstream in(f);if(!in)throw runtime_error("missing model");
    int nt,nq;in>>nt>>nq>>const16;
    for(int i=0;i<nt;++i){Term t;in>>t.s.a>>t.s.b>>t.c;terms.push_back(t);}
    for(int i=0;i<nq;++i){State q;in>>q.a>>q.b;qs.push_back(q);}
}
int charge(State x,State q){
    return (__builtin_popcountll(x.a&q.a)+2*__builtin_popcountll(x.b&q.a)
           +2*__builtin_popcountll(x.a&q.b)+__builtin_popcountll(x.b&q.b))%3;
}
double diag(State x){
    int qn=0,tr=0;
    for(auto q:qs)qn+=charge(x,q)!=0;
    for(int s=0;s<8;++s){
        int v=0;for(int c=0;c<3;++c)v+=((x.a>>(8*c+s))&1)+2*((x.b>>(8*c+s))&1);
        tr+=(v%3)!=0;
    }
    U nonzero=x.a|x.b;
    return (const16+72*(qn+__builtin_popcountll(nonzero&0xffffffULL))
            +144*__builtin_popcountll(nonzero>>24)-36*tr)/16.;
}
template<class T>void wr(ofstream& out,T x){out.write(reinterpret_cast<const char*>(&x),sizeof(T));}
void coo(ofstream& out,int32_t i,int32_t j,double v){wr(out,i);wr(out,j);wr(out,v);}
void savebasis(string name,const vector<State>& b){ofstream out(name,ios::binary);for(auto x:b){wr(out,x.a);wr(out,x.b);}}
vector<State> readbasis(string name){ifstream in(name,ios::binary);vector<State>b;State x;while(in.read((char*)&x,sizeof(x)))b.push_back(x);return b;}
void matrix_full(string prefix,const vector<State>& b){
    unordered_map<State,int,Hash>idx;idx.reserve(b.size()*2);
    for(int i=0;i<(int)b.size();++i)idx[b[i]]=i;
    ofstream out(prefix+".coo",ios::binary);long nnz=0;
    for(int j=0;j<(int)b.size();++j){
        coo(out,j,j,diag(b[j]));++nnz;
        for(auto t:terms){auto f=idx.find(add(b[j],t.s));if(f!=idx.end()){coo(out,f->second,j,t.c/16.);++nnz;}}
    }
    savebasis(prefix+".basis",b);
    cout<<prefix<<" size "<<b.size()<<" coo "<<nnz<<endl;
}
void matrix_K(string prefix,const vector<State>& all){
    vector<State>b;vector<int>sizes;array<long,8>fixed{};map<int,long>orbits,rejected;
    unordered_set<State,Hash>allset(all.begin(),all.end());long closure_errors=0;
    for(auto s:all){
        for(int a=0;a<8;++a){auto v=translate(s,a);fixed[a]+=v==s;if(!allset.count(v))++closure_errors;}
        auto c=canon(s);if(!(c.r==s))continue;
        orbits[c.size]++;
        if(!c.good){rejected[c.size]++;continue;}
        b.push_back(s);sizes.push_back(c.size);
    }
    if(closure_errors)throw runtime_error("A_p not translation closed");
    long charsum=0;for(int a=0;a<8;++a)charsum+=chi(a)*fixed[a];
    if(charsum!=8*(long)b.size())throw runtime_error("character dimension mismatch");
    unordered_map<State,int,Hash>idx;idx.reserve(b.size()*2);
    for(int i=0;i<(int)b.size();++i)idx[b[i]]=i;
    ofstream out(prefix+".coo",ios::binary);long nnz=0;
    for(int j=0;j<(int)b.size();++j){
        coo(out,j,j,diag(b[j]));++nnz;
        for(auto t:terms){
            auto c=canon(add(b[j],t.s));if(!c.good)continue;
            auto f=idx.find(c.r);if(f==idx.end())continue;
            coo(out,f->second,j,t.c/16.*c.phase*sqrt(double(sizes[j])/c.size));++nnz;
        }
    }
    savebasis(prefix+".basis",b);
    ofstream js(prefix+".json");
    js<<"{\n\"dimension\":"<<b.size()<<",\"raw_configurations\":"<<all.size()<<",\"fixed\":[";
    for(int a=0;a<8;++a)js<<(a?",":"")<<fixed[a];
    js<<"],\"translation_closure_errors\":"<<closure_errors<<",\"orbits_by_size\":{";
    bool first=true;for(auto [s,n]:orbits){js<<(first?"":",")<<"\""<<s<<"\":"<<n;first=false;}
    js<<"},\"rejected_orbits_by_size\":{";first=true;
    for(auto [s,n]:rejected){js<<(first?"":",")<<"\""<<s<<"\":"<<n;first=false;}
    js<<"}}\n";
    cout<<prefix<<" dimension "<<b.size()<<" coo "<<nnz<<" fixed";for(auto n:fixed)cout<<" "<<n;cout<<endl;
}
void build(string dir){
    unordered_set<State,Hash> seen;seen.reserve(900000);seen.insert({0,0});
    vector<State> frontier={{0,0}};
    for(int p=1;p<=3;++p){
        vector<State>next;
        for(auto s:frontier)for(auto t:terms){State v=add(s,t.s);if(seen.insert(v).second)next.push_back(v);}
        frontier=std::move(next);cout<<"A"<<p<<" "<<seen.size()<<" frontier "<<frontier.size()<<endl;
        if(p>=2){vector<State>all(seen.begin(),seen.end());sort(all.begin(),all.end());
            if(p==2)matrix_full(dir+"/A2",all);
            matrix_K(dir+"/A"+to_string(p)+"K",all);
            if(p==3)savebasis(dir+"/A3.basis",all);
        }
    }
}
void residual(string prefix,string mode){
    auto b=readbasis(prefix+".basis");
    ifstream vin(prefix+".vec",ios::binary);vector<double>v(b.size());vin.read((char*)v.data(),8*v.size());
    if(!vin)throw runtime_error("bad eigenvector file");
    ifstream ein(prefix+".energy");double energy;ein>>energy;if(!ein)throw runtime_error("no energy");
    unordered_map<State,long double,Hash>amp;amp.reserve(mode=="K"?5000000:900000);
    unordered_set<State,Hash>inside(b.begin(),b.end());
    for(size_t j=0;j<b.size();++j){
        amp[b[j]]+=(diag(b[j])-energy)*(long double)v[j];
        int m=mode=="K"?canon(b[j]).size:1;
        for(auto t:terms){
            State u=add(b[j],t.s);
            if(mode=="K"){
                auto c=canon(u);if(!c.good)continue;
                amp[c.r]+=(long double)(t.c/16.*c.phase)*sqrt((long double)m/c.size)*v[j];
            }else amp[u]+=(long double)(t.c/16.)*v[j];
        }
    }
    long double ni=0,no=0,ci=0,co=0;long oi=0,oo=0,actual=0;double maxamp=0;
    auto kahan=[](long double value,long double &sum,long double &correction){
        long double y=value-correction,t=sum+y;correction=(t-sum)-y;sum=t;
    };
    for(auto [s,x]:amp){
        if(x!=0)++actual;maxamp=max(maxamp,double(abs(x)));
        if(inside.count(s)){kahan(x*x,ni,ci);++oi;}else{kahan(x*x,no,co);++oo;}
    }
    ofstream js(prefix+".residual.json");js<<setprecision(18);
    js<<"{\"energy\":"<<energy<<",\"residual\":"<<sqrt(ni+no)
      <<",\"internal_residual\":"<<sqrt(ni)<<",\"external_residual\":"<<sqrt(no)
      <<",\"targets_inside\":"<<oi<<",\"targets_outside\":"<<oo<<",\"nonzero_targets\":"<<actual
      <<",\"max_residual_amplitude\":"<<maxamp<<",\"accumulator_bytes\":"<<sizeof(long double)<<"}\n";
    cout<<setprecision(16)<<prefix<<" full residual "<<sqrt(ni+no)<<" external "<<sqrt(no)<<" outside "<<oo<<endl;
}
void residual_gram(string prefix){
    auto b=readbasis(prefix+".basis");
    vector<array<double,3>>v(b.size());
    ifstream in(prefix+".multi",ios::binary);in.read((char*)v.data(),sizeof(v[0])*v.size());
    if(!in)throw runtime_error("bad multi-vector file");
    ifstream ein(prefix+".energy");double energy;ein>>energy;
    unordered_map<State,array<double,3>,Hash>amp;amp.reserve(5000000);
    for(size_t j=0;j<b.size();++j){
        auto &self=amp[b[j]];
        for(int k=0;k<3;++k)self[k]+=(diag(b[j])-energy)*v[j][k];
        int m=canon(b[j]).size;
        for(auto t:terms){
            auto c=canon(add(b[j],t.s));if(!c.good)continue;
            double factor=t.c/16.*c.phase*sqrt(double(m)/c.size);
            auto &a=amp[c.r];for(int k=0;k<3;++k)a[k]+=factor*v[j][k];
        }
    }
    // Compensated sums for the 3x3 Gram matrix over all exterior/interior targets.
    double gram[3][3]{},correction[3][3]{};
    for(auto &kv:amp)for(int i=0;i<3;++i)for(int j=0;j<3;++j){
        double y=kv.second[i]*kv.second[j]-correction[i][j];
        double t=gram[i][j]+y;correction[i][j]=(t-gram[i][j])-y;gram[i][j]=t;
    }
    ofstream out(prefix+".residual_gram.json");out<<setprecision(18)<<"{\"common_energy\":"<<energy<<",\"gram\":[";
    for(int i=0;i<3;++i){out<<(i?",":"")<<"[";for(int j=0;j<3;++j)out<<(j?",":"")<<gram[i][j];out<<"]";}
    out<<"],\"target_orbits\":"<<amp.size()<<"}\n";
    cout<<"computed full-space residual Gram matrix for three lowest states"<<endl;
}
int main(int argc,char**argv){try{
    if(argc<4)throw runtime_error("usage: engine model.dat build dir | residual prefix K/full");
    loadmodel(argv[1]);string cmd=argv[2];
    if(cmd=="build")build(argv[3]);
    else if(cmd=="residual")residual(argv[3],argc>4?argv[4]:"full");
    else if(cmd=="gram")residual_gram(argv[3]);
    else throw runtime_error("unknown command");
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}return 0;}
