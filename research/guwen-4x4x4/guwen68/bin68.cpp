// Independent check on a full disk bucket. Ignore fingerprint, orientation
// and tie bits. Compute the lexicographically canonical 384-trit key for
// every target, then compare the two multisets of signed compressed rows.
#include "../guwen66/channel.hpp"
struct Key{State x;int mult;uint32_t edge;};
using Rows=std::vector<std::vector<uint32_t>>;
int main(int argc,char**argv){
 if(argc!=4)return 1;
 Path root=argv[1],j=argv[2];int nt=std::stoi(argv[3]);
 Lattice l(root/"model4.dat");Point point(l,root);
 auto b=readbin<Candidate>(j/"basis.bin");
 auto raw=readbin<U>(j/"fifth68.bin");
 std::vector<Key> v(raw.size());
 std::map<int,uint32_t> codes{{-24,0},{-6,1},{-3,2},{3,3}};
 std::vector<uint32_t> hop;
 for(auto& h:l.h)hop.push_back(codes.at(h.c));
 parallel(v.size(),nt,[&](size_t k,int){
    U z=raw[k]%(1ULL<<33);int i=z/1281,h=z%1281;
    if(h>=1280||i>=4116496)throw std::runtime_error("source");
    auto [x,m]=point.reduce(add(b.at(i).x,l.h[h].s));
    v[k]={x,m,uint32_t(i)+(hop[h]<<22)};
 });
 std::sort(v.begin(),v.end(),[](auto& a,auto& b){return a.x<b.x;});
 Rows exact,packed;
 U total=0,physical=0,single=0,nonfree=0,items=0;
 for(size_t p=0,q=0;p<v.size();p=q){
    q=p+1;while(q<v.size()&&v[q].x==v[p].x)q++;
    int m=v[p].mult;
    total++;physical+=m;
    if(q==p+1&&m==16){
      require(b[v[p].edge%4194304].mult==16,"singleton source");single++;continue;
    }
    if(m<16)nonfree++;
    auto& row=exact.emplace_back();row.reserve(1+q-p);row.push_back(m);
    for(size_t s=p;s<q;s++){require(v[s].mult==m,"multiplicity");row.push_back(v[s].edge);}
    items+=q-p;
    std::sort(row.begin()+1,row.end());
 }
 std::vector<Key>().swap(v);
 auto words=readbin<uint32_t>(j/"row5_68.bin");
 require(items==words.size()&&items+single==raw.size(),"coverage");
 size_t p=0;
 for(size_t k=0;k<words.size();k++)if(words[k]>>24){
    auto& row=packed.emplace_back();row.reserve(k+2-p);row.push_back(words[k]>>24);
    for(;p<=k;p++)row.push_back(words[p]&0xffffff);
    std::sort(row.begin()+1,row.end());
 }
 require(p==words.size()&&packed.size()==exact.size(),"rows");
 std::sort(packed.begin(),packed.end());std::sort(exact.begin(),exact.end());
 require(packed==exact,"raw orbit grouping vs packed");
 std::ofstream f(j/"sample.txt");
 f<<raw.size()<<" "<<total<<" "<<physical<<" "<<single<<" "<<nonfree<<" "<<items<<" "<<exact.size()<<"\n";
 std::cerr<<"verified all "<<raw.size()<<" edges in bucket 68 by full symmetry reduction\n";
}
