// Inputs are the first eight GGUF experts of layer zero, down/gate/up.
#include <cstdio>
#include "../src/q4e_kern.cuh"
#include <fstream>
#include <vector>
#include <cmath>
#include <stdexcept>
namespace q4e {
constexpr int FFH=256, TOPK=8;
#include "../src/layer_q8.cuh"
}
using namespace q4e;
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<typename T> T* device(const std::vector<T>& data) {
    T* p;
    check(cudaMalloc(&p,data.size()*sizeof(T)));
    check(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}
double dot(const uint8_t* row, int n, const float* x) {
    double sum=0;
    for (int j=0;j<n;++j) {
        auto block=row+(j/32)*34;
        __half d;
        memcpy(&d,block,2);
        sum+=double(__half2float(d))*int8_t(block[2+j%32])*x[j];
    }
    return sum;
}
int main(int argc,char** argv) {
    if (argc!=4) return 2;
    constexpr int rb=N/32*34, dr=FFH/32*34;
    std::vector<uint8_t> matrices[3];
    for (int i=0;i<3;++i) {
        auto& m=matrices[i];
        m.resize(TOPK*FFH*rb*2);
        if (!std::ifstream(argv[i+1],std::ios::binary).read((char*)m.data(),m.size())) return 3;
    }
    for (int c=0;c<2;++c) {
        std::vector<uint8_t> parts[3];
        for (int i=0;i<3;++i) {
            int len=i?FFH*rb:dr;
            for (int r=0;r<(i?TOPK:TOPK*N);++r) {
                auto p=matrices[i].begin()+(2*r+c)*len;
                parts[i].insert(parts[i].end(),p,p+len);
            }
        }
        std::vector<int> ids{7,2,4,0,1,6,5,3};
        std::vector<float> x(N),h(N),y(N),w(TOPK);
        for (int i=0;i<N;++i) x[i]=sin(i*0.17);
        for (int i=0;i<TOPK;++i) w[i]=(i+1)/36.f;
        auto dh=device(h),dy=device(y);
        layer_q8_gu<<<dim3(N/8,1),256>>>(device(parts[1]),device(parts[2]),device(ids),device(x),dh);
        layer_q8_down<<<dim3(N/8,1),256>>>(device(parts[0]),device(ids),device(w),dh,dy);
        check(cudaMemcpy(h.data(),dh,N*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),dy,N*4,cudaMemcpyDeviceToHost));
        double err=0;
        for (int i=0;i<N;++i) {
            auto offset=(ids[i/FFH]*FFH+i%FFH)*rb;
            double a=dot(parts[1].data()+offset,N,x.data());
            double b=dot(parts[2].data()+offset,N,x.data());
            double v=0;
            for (int j=0;j<TOPK;++j)
                v+=w[j]*dot(parts[0].data()+(ids[j]*N+i)*dr,FFH,h.data()+j*FFH);
            if (!std::isfinite(h[i]) || !std::isfinite(y[i])) return 4;
            err=std::max(err,std::max(fabs(h[i]-a*b/(1+exp(-a))),fabs(y[i]-v)));
        }
        printf("half %d max abs error %.9g\n",c,err);
        if (!(err<1e-4)) return 5;
        check(cudaDeviceReset());
    }
}
