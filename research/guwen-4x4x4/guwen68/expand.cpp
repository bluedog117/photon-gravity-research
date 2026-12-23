// Candidate pool from updated third-shell amplitudes, evaluated coherently
// before sorting. All final mixed moments refer to the round-65 parent.
#define GUWEN_NO_SELECT_MAIN
#include "../guwen66/select.cpp"
#include "../guwen66/separation.hpp"
int main(int argc,char**argv){
 if(argc!=9)return 1;
 Path root=argv[1],base=argv[5],dir=argv[6];int nt=std::stoi(argv[7]);
 I cutoff=std::stoll(argv[8]);
 Lattice l(root/"model4.dat");Point group(l,root);
 auto old=readbin<Candidate>(base/"basis.bin");auto upd=readbin<I>(base/"updated.iw");
 require(old.size()==2228186&&cutoff>0,"old");
 std::vector<State> prev4;
 for(auto& a:old)if(a.score>0)prev4.push_back(a.x);
 require(prev4.size()==2216496,"old fourth");
 OrbitTable before(prev4);
 ThreeStepFilter filter;filter.flags=readbin<U>(root/"s4/a3filter.bin");
 WordFinder finder(l,filter);
 CrossSeparation sep(l,root);
 Lookup prev(l,root,argv[2],argv[3],argv[4]);
 require(upd.size()==prev.w.size(),"old size");
 std::vector<int> first(upd.size()-prev.n,-1),seeds;
 for(int i=0;i<int(prev.labels.size());++i){
  int j=prev.labels[i];if(j>=0&&first[j]<0)first[j]=i;
 }
 std::vector<size_t> offset{0};
 for(int j=0;j<int(first.size());j++){
   I v=std::abs(upd[j+prev.n]);
   if(v*24<cutoff)continue;
   require(first[j]>=0,"parent");
   seeds.push_back(j);offset.push_back(offset.back()+128+384*(v*6>=cutoff)+768*(v*3>=cutoff));
 }
 std::cerr<<"candidate sources "<<seeds.size()<<" edges "<<offset.back()<<"\n";
 std::vector<State> pool(offset.back());
 parallel(seeds.size(),nt,[&](size_t i,int){
   int j=seeds[i];auto x=prev.state(first[j]);size_t pos=offset[i];
   for(auto& h:l.h)if(std::abs(upd[prev.n+j]*h.c)>=cutoff){
     auto y=add(x,h.s);
     if(filter.possible(l,y)&&prev.index->find(frame(l,y).key)>=0)continue;
     auto key=group.reduce(y).first;
     if(before.find(key)<0)pool[pos++]=key;
   }
   if(pos>offset[i+1])throw std::runtime_error("parent size");
 });
 pool.erase(std::remove(pool.begin(),pool.end(),State{}),pool.end());
 U proposed=pool.size();
 std::sort(pool.begin(),pool.end());
 pool.erase(std::unique(pool.begin(),pool.end()),pool.end());
 std::cerr<<"outside old "<<proposed<<" unique "<<pool.size()<<"\n";
 struct Score {I entry;int m,id;};
 std::vector<Score> score(pool.size());
 std::swap(prev.w,upd);
 parallel(pool.size(),nt,[&](size_t i,int){
   auto& x=pool[i];auto words=finder.find(x);
   std::vector<int> one;
   for(auto& w:words)if(w.size()==4)one.insert(one.end(),w.begin(),w.end());
   std::sort(one.begin(),one.end());one.erase(std::unique(one.begin(),one.end()),one.end());
   if(one.empty())throw std::runtime_error("not shell four");
   I a=0;
   for(int h:one)a+=prev.get(add(x,neg(l.h[h].s)))*l.h[h].c;
   score[i]={std::abs(a),group.reduce(x).second,int(i)};
 });
 std::swap(prev.w,upd);
 auto mass=[](const Score& a){return Wide(a.m)*a.entry*a.entry;};
 std::sort(score.begin(),score.end(),[&](auto a,auto b){return mass(a)==mass(b)?a.id<b.id:mass(a)>mass(b);});
 std::cerr<<"scored\n";
 std::vector<int> safe(score.size());
 const size_t quota=1900000;
 std::vector<Candidate> picked;
 picked.reserve(quota);Wide kept=0,skip=0,potential=0;
 for(auto& e:score)potential+=mass(e);
 size_t examined=0;
 for(size_t j=0;j<score.size()&&picked.size()<quota;j+=100000){
   size_t n=std::min<size_t>(100000,score.size()-j);
   parallel(n,nt,[&](size_t t,int){safe[j+t]=sep.safe(pool[score[j+t].id]);});
   for(size_t k=j;k<j+n&&picked.size()<quota;k++){
     auto e=score[k];examined++;
     if(!safe[k]){skip+=mass(e);continue;}
     require(e.entry>0,"score");
     picked.push_back({pool[e.id],e.m,0,0,0,e.entry,0,0});kept+=mass(e);
     if(picked.size()%500000==0)std::cerr<<picked.size()<<" mass "<<decimal(kept)<<"\n";
   }
 }
 require(picked.size()==quota,"quota");std::vector<State>().swap(pool);
 std::ofstream log(dir/"selection.txt");
 log<<cutoff<<" "<<seeds.size()<<" "<<offset.back()<<" "<<proposed<<" "<<score.size()<<" "<<examined<<" "<<picked.size()<<" "<<decimal(potential)<<" "<<decimal(kept)<<" "<<decimal(skip)<<"\n";log.close();
 std::cerr<<"selected "<<quota<<" mass "<<decimal(kept)<<" skipped "<<examined-quota<<"\n";
 parallel(picked.size(),nt,[&](size_t i,int){
   auto& a=picked[i];pull(l,prev,finder,a);
   a.diag-=7054;a.second-=14108*a.first;a.b3-=7054*a.first;
 });
 save(dir/"added.bin",picked);
 std::cerr<<"new contractions ready\n";
}
