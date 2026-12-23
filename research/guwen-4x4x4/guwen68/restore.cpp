// Recover the updated part of the old third-shell profile from packaged
// increments, without regenerating the old 28 GB of external edges.
#define GUWEN_NO_SELECT_MAIN
#include "../guwen66/select.cpp"
int main(int argc,char**argv){
 if(argc!=6)return 1;
 Path root=argv[1],dst=argv[5];
 Lattice l(root/"model4.dat");
 Lookup prev(l,root,argv[2],argv[3],argv[4]);
 auto b=readbin<Candidate>(dst/"basis.bin");
 auto v=readbin<I>(dst/"joint.iw");
 require(v.size()==b.size(),"dimensions");
 std::set<int> used;
 for(size_t i=0;i<b.size();i++){
   auto& a=b[i];if(a.score>=0)continue;
   auto f=frame(l,a.x);
   int k=prev.index->find(f.key);require(k>=0,"inner state");
   int t=l.sum_t[prev.shifts[k]][l.minus_t[f.shift]];
   int ix=k<inner?prev.core.at(prev.images[64*k+t]):prev.n+prev.labels.at(64*prev.pos[k]+t);
   require(used.insert(ix).second&&prev.w.at(ix)==a.parent,"source identity");
   prev.w[ix]+=v[i];
 }
 require(used.size()==11690,"inner count");save(dst/"updated.iw",prev.w);
}
