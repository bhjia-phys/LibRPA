#include "RI/ri/LRI.h"
#include <cmath>
#include <complex>
#include <fstream>
#include <type_traits>

template<typename Scalar>
void check(const char *output)
{
    using RI::Label::ab;
    using Pair = std::pair<int, std::array<int,1>>;
    using Blocks = std::map<int, std::map<Pair, RI::Tensor<Scalar>>>;
    const auto &all = RI::Label::array_ab_ab;
    const std::vector<RI::Label::ab_ab> labels(all.begin(), all.end());
    RI::LRI<int,int,1,Scalar> lri;
    lri.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
    lri.set_parallel(MPI_COMM_WORLD, {{0,{0.}}, {1,{0.4}}, {2,{0.8}}}, {{{1.}}}, {5}, labels);
    for(const auto label: RI::Label::array_ab)
    {
        Blocks blocks;
        for(int i=0; i<3; ++i)
            for(int j=0; j<3; ++j)
                for(int r=-2; r<=2; ++r)
                {
                    const int seed=15*i+5*j+r+2+47*int(label);
                    if (seed%13 == 7) continue;
                    RI::Tensor<Scalar> t(label==ab::a || label==ab::b ?
                        RI::Shape_Vector{3,3,3} : RI::Shape_Vector{3,3});
                    for(size_t c=0; c<t.data->size(); ++c)
                    {
                        const double x=(1+seed)*0.31+(1+c)*0.13;
                        if constexpr(std::is_same_v<Scalar,double>)
                            (*t.data)[c]=std::sin(x);
                        else
                            (*t.data)[c]={std::sin(x),std::cos(x*0.71)};
                    }
                    blocks[i][{j,{r}}] = std::move(t);
                }
        lri.set_tensors_map2(blocks, {label});
    }
    std::ofstream os(output, std::ios::binary);
    os.exceptions(std::ios::failbit | std::ios::badbit);
    const auto save=[&](const Blocks &blocks) {
        if(blocks.size()!=3) throw std::runtime_error("missing output atoms");
        for(const auto &[i, row]:blocks) {
            if(row.empty() || row.size()>15) throw std::runtime_error("invalid output row");
            for(const auto &[key,t]:row) {
                if(t.data->size()!=9 || !std::isfinite(t.norm(2))) throw std::runtime_error("invalid tensor");
                const int address[]={i,key.first,key.second[0]};
                os.write(reinterpret_cast<const char*>(address),sizeof(address));
                os.write(reinterpret_cast<const char*>(t.ptr()),t.data->size()*sizeof(Scalar));
            }
        }
        const int end_of_case=-1;
        os.write(reinterpret_cast<const char*>(&end_of_case),sizeof(end_of_case));
    };
    for(const auto label:labels) {
        Blocks blocks;
        lri.cal_loop3({label}, blocks);
        save(blocks);
    }
    Blocks accumulated;
    lri.cal_loop3(labels, accumulated, Scalar(-1));
    lri.cal_loop3(labels, accumulated, Scalar(0.37));
    save(accumulated);
}

int main(int argc, char **argv)
{
    if(argc!=3) return 2;
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&provided);
    check<double>(argv[1]);
    check<std::complex<double>>(argv[2]);
    MPI_Finalize();
}
