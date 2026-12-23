// Only columns through shell 3 vary. For a fixed fourth-shell source any
// fifth-shell output is orthogonal to every correction, so skip it here.
#include "pack.hpp"
constexpr int NF=4116496;
struct Bucket{
 std::ofstream file;std::mutex lock;U size=0;
 void append(std::vector<U>& v){
   std::lock_guard<std::mutex> g(lock);
   file.write((char*)v.data(),8*v.size());size+=v.size();v.clear();
   require(bool(file),"write near bucket");
 }
};
int main(int argc,char**argv){
 if(argc!=8)return 1;
 Path root=argv[1],shared=argv[2],dir=argv[3],src=argv[4];
 int nt=std::stoi(argv[5]);U seed=std::stoull(argv[6]);int mode=std::stoi(argv[7]);bool fourth=mode==1;
 Lattice l(root/"model4.dat");Point group(l,root);Project proj(seed);
 auto b=readbin<Candidate>(src);if(fourth)b.resize(NF);
 require(b.size()+(fourth?0:NF)<mask/1281,"index limit");
 ThreeStepFilter filter;filter.flags=readbin<U>(root/"s4/a3filter.bin");
 WordFinder finder(l,filter);std::vector<State> small;
 if(!fourth){
   small=readbin<State>(shared/"representatives.bin");
   auto shift=readbin<uint8_t>(shared/"frames.bin");
   for(size_t i=0;i<small.size();i++)small[i]=l.translate(small[i],shift.at(i));
 }
 OrbitTable inside(small);
 std::map<State,int> lookup;
 std::vector<Orbit> hop(1281);
 std::vector<int> inv;
 for(int j=0;j<1280;j++){
    lookup[l.h[j].s]=j;
    for(int p=0;p<16;p++)hop[j][p]=proj(group.op[p](l.h[j].s));
 }
 for(auto& h:l.h)inv.push_back(lookup.at(neg(h.s)));
 std::array<Bucket,bins> out;
 std::string prefix=fourth?"f":mode==0?"u":"x";
 for(int j=0;j<bins;j++)out[j].file.open(dir/(prefix+std::to_string(j)+".bin"),std::ios::binary);
 std::vector<std::array<std::vector<U>,bins>> loc(nt);
 std::vector<std::array<U,2>> count(nt);
 parallel(b.size(),nt,[&](size_t a,int id){
    auto& x=b[a].x;
    require((b[a].score>0)==fourth,"block layout");
    require(group.reduce(x)==std::make_pair(x,int(b[a].mult)),"canonical input");
    U source=a+(fourth?0:NF)+(mode>1?mode:0);
    Orbit base;
    for(int p=0;p<16;p++)base[p]=proj(group.op[p](x));
    auto write=[&](int h,int hi){
       U best=0;int op=0;bool tie=false;
       for(int p=0;p<16;p++){
         U z=(base[p]+hop[h][p]).hash();
         if(z>best){best=z;op=p;tie=false;}
         else if(z==best&&p)tie=true;
       }
       U z=(best^(best>>30))*0x94d049bb133111ebULL;
       U code=(z&(~U(0)<<header))|(U(hi)<<38)|(U(tie)<<37)|(U(op)<<33)|(1281*source+h);
       int j=z&(bins-1);auto& v=loc[id][j];
       v.push_back(code);if(v.size()==4096)out[j].append(v);
       count[id][hi]++;
    };
    write(1280,fourth);
    if(!fourth){
       for(int h=0;h<1280;h++){
          auto y=add(x,l.h[h].s);
          write(h,!(filter.possible(l,y)&&inside.find(frame(l,y).key)>=0));
       }
    }else{
       std::array<int8_t,1280> shell{};std::vector<int> ids;
       for(auto& w:finder.find(x))for(int j:w){
           int h=inv[j];
           if(!shell[h])ids.push_back(h);
           if(!shell[h]||w.size()==4)shell[h]=int(w.size())-3;
       }
       for(int h:ids)write(h,shell[h]-1);
    }
 });
 U total=0,lo=0,hi=0;
 for(int j=0;j<bins;j++){
    for(auto& v:loc)out[j].append(v[j]);
    out[j].file.close();require(bool(out[j].file),"close");total+=out[j].size;
 }
 for(auto& v:count){lo+=v[0];hi+=v[1];}
 require(total==lo+hi,"total");
 if(fourth)require(total+5223036256ULL==1281ULL*NF,"fifth boundary");
 else require(total==1281*b.size(),"source count");
 std::ofstream(dir/(prefix+".txt"))<<b.size()<<" "<<total<<" "<<lo<<" "<<hi<<"\n";
 std::cerr<<prefix<<" sources "<<b.size()<<" near "<<total<<" low "<<lo<<" high "<<hi<<"\n";
}
