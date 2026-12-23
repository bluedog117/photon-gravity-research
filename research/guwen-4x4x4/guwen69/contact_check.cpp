// Independent verification of both full contact Gram corrections.
// Uses the unshifted physical representatives and all 1280^2 ordered hops.
// No shortest-word, common-target or incoming-row data are used.
#include "../guwen66/channel.hpp"

int main(int argc,char** argv) {
  if(argc!=4)return 1;
  Path root=argv[1],shared=argv[2],out=argv[3];
  Lattice l(root/"model4.dat");
  Point group(l,root);
  auto anchor=l.curves[3];
  auto keys=readbin<State>(out/"contact.bin");
  auto pads=readbin<int>(out/"contactpads.bin");
  require(keys.size()==3514 && pads.size()==38448,"contact dimensions");
  std::vector<int> mult;
  std::vector<std::pair<State,int>> physical;
  {
    auto reps=readbin<State>(shared/"representatives.bin");
    auto omitted=readbin<State>(shared/"cross.omit");
    std::set<State> remaining(omitted.begin(),omitted.end());
    require(remaining.size()==38688,"omitted sources");
    for(size_t i=0;i<keys.size();i++) {
      require(!i||keys[i-1]<keys[i],"class order");
      std::set<State> orbit;
      for(auto& op:group.op)orbit.insert(op(keys[i]));
      require(*orbit.begin()==keys[i],"orbit key");
      int m=int(orbit.size());
      mult.push_back(m);
      int last=-1;
      for(int j=0;j<m;j++) {
        int pad=pads.at(physical.size());
        require(pad>last&&pad/64>=inner,"pad order or shell");
        last=pad;
        State x=l.translate(reps.at(pad/64),pad%64);
        require(orbit.erase(x)==1&&remaining.erase(x)==1,"physical reconstruction");
        physical.emplace_back(add(anchor,x),int(i));
      }
      require(orbit.empty(),"incomplete orbit");
    }
    require(physical.size()==pads.size()&&remaining.size()==240,"physical coverage");
  }

  // The center distance must not exceed 3+2+3=8. Check the complete
  // signed translation table and both phases before reducing source orbits.
  std::set<std::pair<int,int>> near,all;
  std::set<State> signed_centers;
  {
    std::ifstream f(root/"records/distances8.txt");
    int i,j,s,t,d;
    while(f>>i>>j>>s>>t>>d)if(i==3&&j==3) {
      require((s==-1||s==1)&&t>=0&&t<64&&all.emplace(s,t).second,"center table");
      if(s==1&&t==0){require(!d,"reference distance");continue;}
      if(d>8)continue;
      auto [x,y,z]=l.xyz(t);
      for(int kz:{2,1}) {
        int exponent=(2*x+2*y+kz*z+(s<0?2:0))%4;
        require(exponent==2,"both phases must be -1");
      }
      near.emplace(s,t);
      State c=l.translate(anchor,t);
      signed_centers.insert(s==1?c:neg(c));
    }
    require(f.eof()&&all.size()==128&&near.size()==5&&signed_centers.size()==5,"neighbor centers");
    for(auto& op:group.op)for(auto& c:signed_centers)
      require(signed_centers.count(op(c)),"noninvariant neighbors");
  }
  std::vector<std::pair<State,int>> others;
  for(auto [s,t]:near)for(auto& [x,j]:physical) {
    State v=l.translate(x,t);
    others.emplace_back(s==1?neg(v):v,j);
  }

  // Construct T^2 in the physical basis, where 16H=D+T. Mark the
  // zero and single-hop differences to rule out D terms explicitly.
  std::vector<State> sums;
  std::vector<I> weights;
  std::vector<int> table(1U<<22,-1);
  sums.reserve(820000);weights.reserve(820000);
  auto place=[&](const State& z){
    int j=Hash{}(z)&(table.size()-1);
    while(table[j]>=0&&!(sums[table[j]]==z))j=(j+1)&(table.size()-1);
    return j;
  };
  require(l.h.size()==1280,"hop count");
  for(auto& h:l.h)for(auto& g:l.h) {
    State z=add(h.s,g.s);
    int j=place(z);
    if(table[j]<0) {
      table[j]=int(sums.size());
      sums.push_back(z);
      weights.push_back(0);
    }
    weights[table[j]]+=I(h.c)*g.c;
  }
  require(sums.size()==818561,"two-step support");
  std::vector<uint8_t> short_step(sums.size());
  short_step.at(table[place(State{})])=1;
  for(auto& h:l.h)short_step.at(table[place(h.s)])=1;
  std::vector<std::vector<I>> computed(keys.size(),std::vector<I>(keys.size()));
  parallel(keys.size(),2,[&](size_t i,int) {
    auto& row=computed[i];
    State x=add(anchor,keys[i]);
    // Orbit invariance makes each physical source in i contribute equally.
    for(auto& [v,j]:others) {
      int k=table[place(add(x,v))];
      if(k>=0) {
        require(!short_step[k],"cross-center norm or first-moment term");
        row[j]-=weights[k]*mult[i];
      }
    }
  });
  size_t nz=0;
  for(size_t i=0;i<keys.size();i++)for(size_t j=0;j<keys.size();j++) {
    require(computed[i][j]==computed[j][i],"non-Hermitian result");
    nz+=computed[i][j]!=0;
  }
  require(nz==18854,"correction count");
  for(int r=0;r<2;r++) {
    std::ifstream f(out/("correction"+std::to_string(r)+".txt"));
    int i,j;I v;
    std::set<std::pair<int,int>> seen;
    while(f>>i>>j>>v) {
      require(v&&computed.at(i).at(j)==v,"coefficient mismatch");
      require(seen.emplace(i,j).second,"duplicate element");
    }
    require(f.eof()&&seen.size()==nz,"correction coverage");
  }
  std::ostringstream msg;
  msg<<"classes "<<keys.size()<<" physical "<<physical.size()<<" neighbors "<<near.size()
     <<" ordered_hops "<<l.h.size()*l.h.size()<<" distinct_differences "<<sums.size()
     <<" ordered_pairs "<<keys.size()*others.size()<<" nnz "<<nz
     <<" Hermitian 1 correction0_equal 1 correction1_equal 1\n";
  std::ofstream log(out/"contact_check.txt");
  log<<msg.str();log.close();require(bool(log),"verification output");
  std::cout<<msg.str();
}
