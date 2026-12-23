#include "separation.hpp"
#include "distance.hpp"
#include <random>
int main(int argc,char** argv){
 if(argc!=2)return 1;
 Path root=argv[1];
 Lattice l(root/"model4.dat");CrossSeparation sep(l,root);
 std::mt19937 rng(4534);
 Decoder decoder(l);
 int got=0;
 for(int i=0;i<20000;i++){
    auto x=State{};
    int steps=i%7;
    for(int j=0;j<steps;j++)x=add(x,l.h[rng()%1280].s);
    auto q=sep.proj.project(x);
    int cost=0;
    for(auto p:q)cost+=sep.proj.cost(p);
    require(cost<=12*steps,"projected cost");
    int t=rng()%127;
    int site=(t+1)/2;
    auto other=l.translate(l.curves[3],site);
    if(!t||t%2==1)other=neg(other);
    auto y=add(add(other,x),neg(l.curves[3]));
    require(!sep.safe(y),"false positive");
    got++;
 }
 std::cout<<got<<" random near rejected"<<std::endl;
 int safe=0;
 for(int i=0;i<128;i++){
    auto x=State{};
    for(int j=0;j<4;j++)x=add(x,l.h[rng()%1280].s);
    if(i%4==0){
      x=State{};
      int j=0;
      for(int a:{376,378,1237,1250,1263,1276})if(++j<=2)x=add(x,l.h[a].s);
      x=add(x,add(l.h[rng()%1280].s,l.h[rng()%1280].s));
    }
    bool ok=true;
    for(int j=0;j<64&&ok;j++)for(int sign:{-1,1}){
       if(!j&&sign==1)continue;
       auto other=l.translate(l.curves[3],j);
       auto target=add(add(l.curves[3],x),sign==1?neg(other):other);
       if(decoder.reaches(target,6)){ok=false;break;}
    }
    require(ok==sep.safe(x),"decoder disagree");
    safe+=ok;
 }
 std::cout<<safe<<" of 128 safe, decoder matched all"<<std::endl;
}
