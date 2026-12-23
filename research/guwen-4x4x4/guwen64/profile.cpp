#include "../guwen62/lattice.hpp"
using namespace lattice;
struct Parent {int32_t pad,c;};
int main(int argc,char** argv){
    if(argc!=3)return 1;
    Lattice l(argv[1]);std::filesystem::path d(argv[2]);
    auto images=readbin<int32_t>(d/"images.bin"),ptr=readbin<int32_t>(d/"ptr.bin");
    auto shifts=readbin<U>(d/"shifts.bin");auto edges=readbin<Parent>(d/"parents.bin");
    for(std::string tag:{"ground","plus","cross"}){
        auto wave=readbin<double>(d/(tag+"2.selected.vec"));
        std::vector<double> padded;for(int i:images)padded.push_back(wave[i]);
        std::vector<double> sq(120),avg(120);std::vector<size_t> count(120),orbits(120);
        for(size_t i=images.size()/64;i<shifts.size();i++){
            double acc[64]={};
            for(int j=ptr[i];j<ptr[i+1];j++){
                auto e=edges[j];auto *v=&padded[e.pad/64*64];auto *p=l.sum_t[e.pad%64];
                for(int t=0;t<64;t++)acc[t]+=e.c*v[p[t]]/16.;
            }
            double sum=0,maxv=0;
            for(U m=shifts[i];m;m&=m-1){
                double a=std::abs(acc[__builtin_ctzll(m)]);int n=std::min(119,std::max(0,int(-4*std::log10(std::max(a,1.e-28)))));
                sq[n]+=a*a;count[n]++;sum+=a*a;maxv=std::max(a,maxv);
            }
            int k=std::min(119,std::max(0,int(-4*std::log10(std::max(maxv,1.e-28)))));
            avg[k]+=sum;orbits[k]++;
        }
        double total=0;for(auto s:sq)total+=s;
        std::cout<<tag<<" squared "<<std::setprecision(10)<<total<<"\n";
        size_t n=0,m=0;double s=0,a=0;
        for(int i=0;i<34;i++){
            n+=count[i];m+=orbits[i];s+=sq[i];a+=avg[i];
            if(count[i]||orbits[i])std::cout<<(i+1)/4.<<" "<<n<<" "<<s/total<<" | "<<m<<" "<<a/total<<"\n";
        }
        std::cout.flush();
    }
}
