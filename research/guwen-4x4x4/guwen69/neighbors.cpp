// Coverage of the 1-hop and 2-hop neighborhoods of two core representatives.
// All counts refer to one representative before point-group reduction except
// where the field name explicitly mentions classes.
#include "../guwen66/channel.hpp"
#include "../guwen66/separation.hpp"
#include "distance.hpp"

int main(int argc,char**argv) {
  if(argc!=5)return 1;
  Path root=argv[1],shared=argv[2],j=argv[3];
  std::ofstream out(argv[4]);require(bool(out),"report");
  Lattice l(root/"model4.dat");Point group(l,root);
  auto raw=readbin<State>(root/"s4/raw.bin");
  auto labels=readbin<int>(root/"s4/cross.labels");
  auto basis=readbin<Candidate>(j/"basis.bin");
  std::vector<State> keys;keys.reserve(basis.size());
  for(auto& e:basis)keys.push_back(e.x);
  std::vector<Candidate>().swap(basis);
  OrbitTable selected(keys);
  CrossSeparation sep(l,root);
  Decoder decoder(l);
  auto a3=readbin<State>(shared/"representatives.bin");
  auto shifts=readbin<uint8_t>(shared/"frames.bin");
  for(size_t i=0;i<a3.size();i++)a3[i]=l.translate(a3[i],shifts[i]);
  OrbitTable ix(a3);
  auto check=[&](const State& x){
     if(!sep.filter.possible(l,x))return -1;
     return ix.find(frame(l,x).key);
  };
  std::unordered_set<State,Hash> forbidden;
  for(auto x:readbin<State>(shared/"cross.omit"))forbidden.insert(x);
  std::unordered_map<State,int,Hash> cix;
  for(int i=0;i<int(raw.size());i++)cix[raw[i]]=labels[i];
  require(raw.size()==818561&&cix.size()==raw.size()&&sep.delta.size()==127,"input layout");
  out<<"{\n";
  for(int tag:{3409,692}){
    int k=std::find(labels.begin(),labels.end(),tag)-labels.begin();
    State x=raw.at(k);
    require(k>=1281 && selected.find(group.reduce(x).first)>=0,"missing core");
    int inside=0,held=0,removed=0,third=0,core_active=0;
    std::map<int,int> neighbors;
    std::set<State> missing3,omitted3;
    std::map<int,int> histogram;
    out<<(tag==3409?"":",\n")<<" \""<<tag<<"\": {\n  \"raw_index\": "<<k<<",\n  \"excluded_third_neighbors\": [";
    for(int hi=0;hi<int(l.h.size());hi++){
      auto& h=l.h[hi];
      State y=add(x,h.s);int a=check(y);
      require(a>=0,"missing neighbor");
      auto key=group.reduce(y).first;
      bool active=selected.find(key)>=0;
      if(a<inner){
        inside++;core_active+=active;
        int lab=cix.at(y);
        neighbors[lab]+=h.c;
      }else{
        held+=active;third++;
        if(active){require(!forbidden.count(y),"active forbidden neighbor");continue;}
        if(!forbidden.count(y)){missing3.insert(key);continue;}
        omitted3.insert(key);
        // Decoder lacks any hash filter or projected metric here. Test all
        // nonidentity translated signed xy centers directly through depth 5.
        std::vector<std::array<int,3>> nearby;
        int best=6;
        for(int t=0;t<64;t++)for(int sign:{-1,1}){
          if(!t&&sign==1)continue;
          State alt=l.translate(l.curves[3],t);
          State diff=add(add(l.curves[3],y),sign==1?neg(alt):alt);
          int d=0;
          while(d<=5&&!decoder.reaches(diff,d))d++;
          if(d<=5){
            best=std::min(d,best);nearby.push_back({sign,t,d});
          }
        }
        histogram[best]++;
        out<<(removed?",":"")<<"\n   {\"hop\":"<<hi<<",\"c16\":"<<h.c
           <<",\"nearest_xy_distance_capped_at_six\":"<<best<<",\"xy_sign_translation_distance\":[";
        for(size_t i=0;i<nearby.size();i++){
           auto [s,t,d]=nearby[i];out<<(i?",":"")<<"["<<s<<","<<t<<","<<d<<"]";
        }
        out<<"]}";removed++;
      }
    }
    out<<"],\n  \"core_neighbor_sum_c16\": {";
    int n=0;
    for(auto [i,v]:neighbors)out<<(n++?",":"")<<"\""<<i<<"\":"<<v;
    out<<"},\n  \"core_neighbors\": "<<inside<<", \"active_core_neighbors\": "<<core_active
       <<",\n  \"third\": "<<third<<", \"active_third\": "<<held
       <<", \"excluded_third\": "<<removed<<", \"eligible_unselected_third\": "<<third-held-removed
       <<",\n  \"excluded_third_classes\": "<<omitted3.size()<<", \"eligible_unselected_third_classes\": "<<missing3.size()
       <<",\n  \"excluded_third_nearest_xy_histogram_capped_at_six\": {";
    int nd=0;
    for(auto [d,v]:histogram)out<<(nd++?",":"")<<"\""<<d<<"\":"<<v;
    out<<"},\n";
    std::map<State,int> omitted;
    U total=0,have=0,excluded=0,excluded_classes=0;
    for(auto& d:raw){
      State z=add(x,d);
      if(check(z)>=0)continue;
      total++;
      auto key=group.reduce(z).first;
      if(selected.find(key)>=0)have++;
      else omitted[key]++;
    }
    for(auto& [x,num]:omitted)if(!sep.safe(x)){excluded_classes++;excluded+=num;}
    out<<"  \"fourth\": "<<total<<", \"active_fourth\": "<<have
       <<", \"excluded_fourth\": "<<excluded<<", \"eligible_unselected_fourth\": "<<total-have-excluded
       <<",\n  \"excluded_fourth_classes\": "<<excluded_classes
       <<", \"eligible_unselected_fourth_classes\": "<<omitted.size()-excluded_classes<<"\n }";
  }
  out<<"\n}\n";out.close();require(bool(out),"write");
}
