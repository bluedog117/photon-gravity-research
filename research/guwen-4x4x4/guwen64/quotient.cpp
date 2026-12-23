#include "common.hpp"
struct Entry{int row,col,c;};
struct Selection{
  const Lattice& l;
  Path root,shared,out;
  std::vector<State> b,keys;
  std::vector<int> ids,shift;
  std::vector<int> ptr,images,sameptr;
  std::vector<Parent> edges,same;
  Selection(const Lattice& l,Path root,Path shared,Path out):
    l(l),root(root),shared(shared),out(out),b(readbin<State>(out/"third.bin")),
    ids(readbin<int>(out/"chosen.bin")),ptr(readbin<int>(root/"s4/ptr.bin")),
    images(readbin<int>(root/"s4/images.bin")),sameptr(readbin<int>(out/"sameptr.bin")),
    edges(readbin<Parent>(root/"s4/parents.bin")),same(readbin<Parent>(out/"same.bin")){
    keys.reserve(b.size());
    for(auto& x:b){auto f=frame(l,x);keys.push_back(f.key);shift.push_back(f.shift);}
  }
  std::pair<int,int> locate(const OrbitTable& table,const State& x){
    auto f=frame(l,x);int j=table.find(f.key);
    if(j<0)return {-1,0};
    int a=l.sum_t[shift[j]][l.minus_t[f.shift]];
    require(l.translate(b[j],a)==x,"bad frame shift");return {j,a};
  }
  void run(const OrbitTable& table,int k){
    auto tag=tags[k];
    std::vector<int> labels(64*b.size(),-2);
    auto forbidden=readbin<State>(shared/(tag+".omit"));
    int removed=0;
    for(auto& x:forbidden){
      auto [i,t]=locate(table,x);if(i<0)continue;
      labels[64*i+t]=-1;removed++;
    }
    auto class_ids=readbin<int>(out/"classes.bin");
    std::vector<int> reps,counts;
    if(k==0){
      std::map<int,int> compress;
      for(int i=0;i<int(b.size());i++){
        auto slot=compress.emplace(class_ids[i],int(reps.size()));
        if(slot.second){reps.push_back(64*i);counts.push_back(0);}
        int j=slot.first->second;
        std::fill_n(labels.begin()+64*i,64,j);counts[j]+=64;
      }
    }else{
      Union components(labels.size());
      for(auto& p:group(l,root/(tag+".perms"))){
        for(int i=0;i<int(b.size());i++){
          auto [j,a]=locate(table,p(b[i]));require(j>=0,"selected orbit closure");
          for(int t=0;t<64;t++){
            int x=i*64+t,y=j*64+l.sum_t[a][p.moves[t]];
            require(labels[x]==labels[y],"exclusion closure");
            components.merge(x,y);
          }
        }
      }
      // Use the root slot for a provisional class number, then count members.
      for(int i=0;i<int(labels.size());i++)if(labels[i]!=-1){
        int j=components.root(i);
        if(labels[j]<0){labels[j]=int(reps.size());reps.push_back(i);counts.push_back(0);}
        labels[i]=labels[j];counts[labels[i]]++;
      }
    }
    auto old=readbin<int>(root/"s4"/(tag+".labels"));
    int n0=*std::max_element(old.begin(),old.end())+1;
    std::vector<int> diag;std::vector<Entry> rows;
    rows.reserve(reps.size()*7);
    State seed=k==0?State{}:l.curves[k==1?0:3];
    for(int r=0;r<int(reps.size());r++){
      int a=reps[r];int i=ids[a/64],t=a%64;
      diag.push_back(l.diag16(add(seed,l.translate(b[a/64],t))));
      auto address=[&](int p){return p/64*64+l.sum_t[t][p%64];};
      for(int z=ptr[i];z<ptr[i+1];z++){
        auto e=edges[z];rows.push_back({r,old[images[address(e.pad)]],e.c});
      }
      for(int z=sameptr[i];z<sameptr[i+1];z++){
        auto e=same[z];int j=labels[address(e.pad)];
        if(j>=0)rows.push_back({r,n0+j,e.c});
      }
    }
    save(out/(tag+".labels"),labels);save(out/(tag+".counts"),counts);
    save(out/(tag+".diag"),diag);save(out/(tag+".coo"),rows);
    std::cerr<<tag<<" inner "<<n0<<" new "<<counts.size()<<" excluded "<<removed<<" entries "<<rows.size()<<std::endl;
  }
};
int main(int argc,char**argv){
  if(argc!=4)return 1;
  Lattice l(Path(argv[1])/"model4.dat");Selection s(l,argv[1],argv[2],argv[3]);
  OrbitTable table(s.keys);
  for(int k=0;k<3;k++)s.run(table,k);
}
