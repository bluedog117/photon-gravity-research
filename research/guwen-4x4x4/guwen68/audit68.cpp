// Round 68. Direct physical action through shell 3, independent of the
// compressed near / far rows and of the short-word classifier.
// Inputs and outputs use the original relative-coordinate conventions.
#include "../guwen66/channel.hpp"
#include "full.hpp"

namespace {
struct Extra {
  int pad;
  int source; // index in the full increment vector
  bool operator<(const Extra& b) const { return pad < b.pad; }
};
struct Moments {
  Wide n=0, a=0, b=0;
  void add_row(I w,I h) {
    n+=Wide(w)*w; a+=Wide(w)*h; b+=Wide(h)*h;
  }
  void write(std::ostream& f) const {
    for (Wide v:{n,a,b}) f<<decimal(v)<<"\n";
  }
};
struct Count { U back=0, same=0, fourth=0; };
}

int main(int argc,char** argv) {
  if (argc!=7) return 1;
  Path root=argv[1], shared=argv[2], stage=argv[3], final=argv[4], out=argv[5];
  int nt=std::stoi(argv[6]);
  require(nt>0 && nt<=32,"thread count");
  Lattice l(root/"model4.dat");
  Point group(l,root);
  auto chosen=readbin<int>(stage/"chosen.bin");
  auto labels=readbin<int>(stage/"cross.labels");
  auto old=readbin<int>(root/"s4/cross.labels");
  auto iw=readbin<I>(final/"cross.iw");
  auto data=readbin<Candidate>(out/"basis.bin");
  auto u=readbin<I>(out/"joint.iw");
  auto add3=readbin<Candidate>(out/"add3.bin");
  auto pads=readbin<int>(out/"pads.bin");
  auto map=readbin<int>(out/"add3map.bin");
  constexpr int classes=61932;
  std::vector<int> pos(5435873,-1);
  require(data.size()==u.size() && data.size()>=add3.size() &&
          pads.size()==map.size() && labels.size()==64*chosen.size() &&
          old.size()==raw2 && iw.size()==12749573, "input dimensions");
  size_t base=data.size()-add3.size();
  for (size_t i=0;i<chosen.size();i++) {
    int k=chosen[i];
    require(k>=inner && pos.at(k)==-1,"third orbit index");
    pos[k]=int(i);
  }
  auto small=[](I x) { return x>-(I(1)<<46) && x<(I(1)<<46); };
  require(std::all_of(iw.begin(),iw.end(),small) &&
          std::all_of(u.begin(),u.end(),small),"amplitude range");

  std::vector<Extra> added;
  added.reserve(pads.size());
  for (size_t i=0;i<pads.size();i++) {
    require(pads[i]>=inner*64 && pads[i]<int(pos.size()*64) &&
            pos[pads[i]/64]<0 && map[i]>=0 && size_t(map[i])<add3.size(),
            "extra third-shell pad or group index");
    added.push_back({pads[i],int(base)+map[i]});
  }
  std::sort(added.begin(),added.end());
  for (size_t i=1;i<added.size();i++)
    require(added[i-1].pad!=added[i].pad,"duplicate extra pad");

  Action act(l,root/"s4");
  require(act.shifts.size()==pos.size() && act.check_rows()==1382,"original rows");
  // Distinct raw indices in the core, then ordinary translation pads in
  // shell 3. The two index ranges are disjoint, including shorter core orbits.
  std::vector<I> updates(pos.size()*64);
  std::vector<bool> forbidden(pos.size()*64);
  static_assert(raw2<=64*inner);
  Count totals;
  auto mid=act.midpoints((root/"records/distances8.txt.words").string());
  require(mid.size()==40,"signed centers");
  std::vector<std::pair<int,State>> shared_rows;
  {
    auto basis=readbin<State>(shared/"representatives.bin");
    auto shift=readbin<uint8_t>(shared/"frames.bin");
    require(basis.size()==pos.size() && basis.size()==shift.size(),"orbit layout");
    ThreeStepFilter filter;
    for (size_t i=0;i<basis.size();i++) {
      filter.insert(l,basis[i]);
      basis[i]=l.translate(basis[i],shift[i]);
      if (i>=inner && act.shifts[i]!=~U(0))
        throw std::runtime_error("short third orbit");
    }
    OrbitTable index(basis);
    auto locate=[&](const State& y) {
      auto f=frame(l,y);
      int j=index.find(f.key);
      if (j<0) return -1;
      return 64*j+l.sum_t[shift[j]][l.minus_t[f.shift]];
    };
    std::unordered_set<int> omitted;
    for (const auto& x:readbin<State>(shared/"cross.omit")) {
      int p=locate(x);
      require(p>=64*inner && omitted.insert(p).second,"center exclusions");
      forbidden[p]=true;
    }
    for (const auto& x:mid) {
      int p=locate(x);
      require(omitted.count(p)==1,"shared row outside exclusions");
      shared_rows.emplace_back(p,x);
    }
    std::sort(shared_rows.begin(),shared_rows.end());

    std::set<int> changed;
    for (size_t i=0;i<base;i++) if (data[i].score<0) {
      int p=locate(data[i].x);
      require(p>=0,"old inner state");
      int a;
      if (p/64<inner) {
        require(data[i].score==-2,"core label");
        a=old.at(act.image.at(p));
      } else {
        int j=pos.at(p/64);
        require(data[i].score==-3 && j>=0 && labels.at(64*j+p%64)>=0,
                "existing third label");
        a=classes+labels.at(64*j+p%64);
      }
      require(changed.insert(a).second && iw.at(a)==data[i].parent &&
              l.diag16(add(l.curves[3],data[i].x))==data[i].diag+7054,
              "old inner identity");
      iw[a]+=u[i];
      require(small(iw[a]),"updated inner range");
    }
    save(out/"updated.iw",iw);
    for (size_t k=0;k<add3.size();k++) {
      const auto &a=add3[k], &b=data[base+k];
      require(a.x==b.x && a.mult==b.mult && a.diag==b.diag &&
              b.score==-3 && b.parent==0 && group.reduce(b.x).first==b.x,
              "new third representative");
    }
    // Recreate the entire group expansion, including each diagonal and
    // orientation. Matching (pad,source) pairs verifies the supplied map.
    std::vector<Extra> expanded;
    expanded.reserve(added.size());
    for (size_t i=base;i<data.size();i++) {
      std::array<int,16> images;
      int n=0;
      for (const auto& op:group.op) {
        State x=op(data[i].x);
        int p=locate(x);
        if (std::find(images.begin(),images.begin()+n,p)!=images.begin()+n) continue;
        images[n++]=p;
        if (p<64*inner || pos[p/64]>=0 || omitted.count(p) ||
            !(l.translate(basis[p/64],l.sum_t[p%64][l.minus_t[shift[p/64]]])==x) ||
            l.diag16(add(l.curves[3],x))!=data[i].diag+7054)
          throw std::runtime_error("physical new third row");
        expanded.push_back({p,int(i)});
      }
      require(n==data[i].mult,"new third multiplicity");
    }
    std::sort(expanded.begin(),expanded.end());
    require(expanded.size()==added.size(),"new third count");
    for (size_t i=0;i<added.size();i++)
      if (expanded[i].pad!=added[i].pad || expanded[i].source!=added[i].source)
        throw std::runtime_error("new third map");
    std::cerr<<"checked "<<added.size()<<" new physical third rows and diagonals\n";

    // Full one-hop enumeration on new shell-3 and all shell-4 sources.
    // The group acts on an entire directed edge. One group element for
    // each distinct source image suffices since each hop is enumerated.
    std::vector<Count> counts(nt);
    parallel(data.size(),nt,[&](size_t i,int id) {
      bool new3=i>=base;
      if (!new3 && data[i].score<0) return;
      const State& x=data[i].x;
      std::array<State,16> orbit;
      std::array<int,16> ops;
      int n=0;
      for (int j=0;j<16;j++) {
        auto y=group.op[j](x);
        if (std::find(orbit.begin(),orbit.begin()+n,y)==orbit.begin()+n) {
          orbit[n]=y; ops[n++]=j;
        }
      }
      if (n!=data[i].mult || (!new3 && (data[i].score<=0 || locate(x)>=0)))
        throw std::runtime_error("unexpected source shell");
      Count local;
      for (const auto& h:l.h) {
        auto y=add(x,h.s);
        if (!filter.possible(l,y)) continue;
        int found=locate(y);
        if (found<0) continue;
        for (int k=0;k<n;k++) {
          int p=k==0 ? found : locate(group.op[ops[k]](y));
          if (p<0) throw std::runtime_error("lost target under point group");
          if (p<inner*64) {
            if (!new3) throw std::runtime_error("fourth to core");
            p=act.image.at(p);
            local.back++;
          } else if (new3) local.same++;
          else local.fourth++;
          __atomic_fetch_add(&updates[p],h.c*u[i],__ATOMIC_RELAXED);
        }
      }
      counts[id].back+=local.back;
      counts[id].same+=local.same;
      counts[id].fourth+=local.fourth;
    });
    for (auto c:counts) {
      totals.back+=c.back;
      totals.same+=c.same;
      totals.fourth+=c.fourth;
    }
  }
  U reverse=0;
  for (auto x:added) reverse+=act.ptr[x.pad/64+1]-act.ptr[x.pad/64];
  require(reverse==totals.back,"new third to core count");
  std::cerr<<"physical edges 4->3 "<<totals.fourth<<", added 3->2 "<<totals.back
           <<", added 3->3 "<<totals.same<<"\n";

  auto ptr=readbin<int>(stage/"sameptr.bin");
  auto same=readbin<Parent>(stage/"same.bin");
  auto diag=readbin<int>(stage/"cross.diag");
  require(ptr.size()==pos.size()+1 && ptr.back()==int(same.size()) &&
          classes+diag.size()==iw.size(),"existing graph sizes");
  std::vector<I> core,pad,tail(labels.size()),h2(raw2);
  for (int i:old) core.push_back(iw.at(i));
  for (int j:act.image) pad.push_back(core.at(j));
  for (size_t i=0;i<labels.size();i++) if (labels[i]>=0) tail[i]=iw.at(classes+labels[i]);
  for (int i=0;i<inner;i++) for (U m=act.shifts[i];m;m&=m-1) {
    int g=__builtin_ctzll(m), r=act.image[64*i+g];
    I h=core[r]*act.diag[r][2]+updates[r];
    for (int j=act.ptr[i];j<act.ptr[i+1];j++) h+=act.edges[j].c*core[act.source(act.edges[j],g)];
    h2[r]=h;
  }
  for (size_t a=0;a<chosen.size();a++) {
    int i=chosen[a];
    for (int j=act.ptr[i];j<act.ptr[i+1];j++) for (int t=0;t<64;t++) {
      auto e=act.edges[j];
      h2[act.source(e,t)]+=e.c*tail[64*a+t];
    }
  }
  Moments measured;
  for (int j=0;j<raw2;j++) measured.add_row(core[j],h2[j]);
  Moments core_moments=measured;

  // Existing same-shell table has only old selected sources. All new
  // shell-3 input edges are included once, via updates.
  size_t next=0,center=0;
  Wide miss=0,cross=0;
  constexpr size_t cap=4000000;
  Wide blocked=0;
  std::vector<std::pair<I,int>> ranks;
  ranks.reserve(2*cap);
  I threshold=0;
  size_t eligible=0,excluded=0;
  for (size_t i=inner;i<act.shifts.size();i++) {
    I block[64]={};
    for (int j=act.ptr[i];j<act.ptr[i+1];j++) {
      auto e=act.edges[j];
      for (int t=0;t<64;t++) block[t]+=e.c*pad[e.pad/64*64+l.sum_t[t][e.pad%64]];
    }
    for (int j=ptr[i];j<ptr[i+1];j++) {
      auto e=same[j];
      for (int t=0;t<64;t++) block[t]+=e.c*tail[e.pad/64*64+l.sum_t[t][e.pad%64]];
    }
    for (int t=0;t<64;t++) block[t]+=updates[i*64+t];
    for (int t=0;t<64;t++) {
      int j=pos[i]*64+t, p=int(64*i+t);
      if (j>=0 && labels[j]>=0) {
        measured.add_row(tail[j],block[t]+tail[j]*diag[labels[j]]);
      } else if (next<added.size() && p==added[next].pad) {
        int k=added[next++].source;
        measured.add_row(u[k],block[t]+u[k]*(data[k].diag+7054));
      } else {
        miss+=Wide(block[t])*block[t];
        if(forbidden[p]){
          blocked+=Wide(block[t])*block[t];excluded++;
        }else{
          require(j<0,"unexpected missing slot");eligible++;
          I value=std::abs(block[t]);
          if(value>threshold){
            ranks.emplace_back(value,p);
            if(ranks.size()==2*cap){
              std::nth_element(ranks.begin(),ranks.begin()+cap,ranks.end(),std::greater<>());
              threshold=ranks[cap].first;
              ranks.resize(cap);
            }
          }
        }
        if (center<shared_rows.size() && p==shared_rows[center].first) {
          const auto& x=shared_rows[center++].second;
          require(block[t]==act.hopping(x,core),"unexpected signed overlap");
          cross+=Wide(block[t])*act.hopping(add(l.curves[3],neg(x)),core);
        }
      }
    }
  }
  require(next==added.size() && center==40 && cross<=miss,"complete third scan");
  require(excluded==38688&&eligible==154057792&&blocked>=cross,"third-shell counts");
  std::sort(ranks.begin(),ranks.end(),std::greater<>());
  if(ranks.size()>cap)threshold=ranks[cap].first;
  while(!ranks.empty()&&ranks.back().first<=threshold)ranks.pop_back();
  std::vector<int> ids;
  std::vector<I> weights;
  for(auto [v,p]:ranks){ids.push_back(p);weights.push_back(v);}
  save(out/"nextpad.bin",ids);
  save(out/"nextmag.bin",weights);
  std::ofstream meta(out/"rank.txt");
  meta<<eligible<<" "<<excluded<<" "<<decimal(miss-blocked)<<" "<<decimal(blocked-cross)<<" "<<threshold<<"\n";
  meta.close();require(bool(meta),"ranking");
  std::ofstream c(out/"core.txt"), f(out/"through3.txt");
  core_moments.write(c);
  measured.write(f);
  for (Wide v:{miss,cross,Wide(totals.fourth)}) f<<decimal(v)<<"\n";
  c.close(); f.close();
  require(bool(c)&&bool(f),"moment output");
  std::cerr<<"checked core and all through-third physical moments\n";
}
