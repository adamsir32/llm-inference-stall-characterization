// CUDA 12.8 header ABI. Compile with nvcc -O3 -arch=sm_90 dma.cu -lcuda -o dma
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <time.h>

#define CK(expr) do { auto err=(expr); if (err!=cudaSuccess) throw std::runtime_error(std::string(#expr)+" "+cudaGetErrorString(err)); } while(0)
using Clock=std::chrono::steady_clock;
double micros(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
double thread_us(){timespec ts;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);return ts.tv_sec*1e6+ts.tv_nsec/1e3;}
__global__ void scatter(uint4* dst,const uint4* src,const unsigned* order,int chunks,int words){
    size_t work=size_t(chunks)*words;
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<work;i+=size_t(gridDim.x)*blockDim.x)
        dst[size_t(order[i/words])*words+i%words]=src[i];
}
struct Job {int kib,dir,layout,mode;};
struct Lane {
    unsigned char *host,*device,*mapped;
    cudaStream_t stream;
    cudaEvent_t start,end;
    void init(size_t total){
        CK(cudaHostAlloc(&host,total,cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&mapped,host,0));CK(cudaMalloc(&device,total));
        CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CK(cudaEventCreate(&start));CK(cudaEventCreate(&end));
    }
};
int main(int argc,char** argv){
    const int rep=argc>1?std::atoi(argv[1]):0;
    const size_t budget=32u<<20;
    Lane lanes[2];for(auto& lane:lanes)lane.init(budget);
    std::vector<unsigned char> reference(budget),actual(budget);
    std::mt19937 rng(8411+rep);
    for(auto& x:reference)x=static_cast<unsigned char>(rng());
    unsigned* gpu_order; CK(cudaMalloc(&gpu_order,(budget/4096)*sizeof(unsigned)));
    std::vector<Job> jobs;
    for(int k=4;k<=4096;k*=2)for(int dir=0;dir<3;dir++)
        for(int layout=0;layout<2;layout++)for(int mode=0;mode<5;mode++)jobs.push_back({k,dir,layout,mode});
    std::shuffle(jobs.begin(),jobs.end(),rng);
    puts("rep,kib,direction,layout,mode,trial,bytes,entries,host_calls,prep_us,prep_thread_us,submit_us,submit_thread_us,wall_us,event0_ms,event1_ms,verified,status");
    for(const auto job:jobs){
        const bool focused=argc>2 && std::string(argv[2])=="focus";
        if(focused && (job.layout!=1 || job.dir!=0 || (job.kib!=4 && job.kib!=32 && job.kib!=128 && job.kib!=2048)))continue;
        const int count=job.dir==2?2:1;
        const size_t total=budget/count, frag=job.kib*1024, n=total/frag;
        auto p0=Clock::now();double pt=thread_us();
        std::vector<unsigned> order(n);std::iota(order.begin(),order.end(),0u);
        if(job.layout)std::shuffle(order.begin(),order.end(),rng);
        std::vector<size_t> lengths(n,frag);
        std::vector<CUdeviceptr> src[2],dst[2];
        for(int i=0;i<count;i++){
            bool d2h=job.dir==1||i==1;
            auto& l=lanes[i];
            for(unsigned j=0;j<n;j++){
                src[i].push_back((CUdeviceptr)((d2h?l.device:l.host)+j*frag));
                dst[i].push_back((CUdeviceptr)((d2h?l.host:l.device)+order[j]*frag));
            }
        }
        double prep_thread=thread_us()-pt,prep=micros(p0,Clock::now());
        CK(cudaMemcpy(gpu_order,order.data(),n*sizeof(unsigned),cudaMemcpyHostToDevice));
        auto individual=[&](int i){
            for(size_t j=0;j<n;j++)
                CK(cudaMemcpyAsync((void*)dst[i][j],(void*)src[i][j],frag,(job.dir==1||i==1)?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,lanes[i].stream));
        };
        cudaGraph_t graphs[2]{};cudaGraphExec_t execs[2]{};
        if(job.mode==2)for(int i=0;i<count;i++){
            CK(cudaStreamBeginCapture(lanes[i].stream,cudaStreamCaptureModeThreadLocal));
            individual(i);CK(cudaStreamEndCapture(lanes[i].stream,&graphs[i]));
            CK(cudaGraphInstantiate(&execs[i],graphs[i],0));
        }
        for(int trial=-1;trial<3;trial++){
            for(int i=0;i<count;i++){
                bool d2h=job.dir==1||i==1;auto& l=lanes[i];
                if(d2h){CK(cudaMemcpy(l.device,reference.data(),total,cudaMemcpyHostToDevice));std::memset(l.host,0,total);}
                else{std::memcpy(l.host,reference.data(),total);CK(cudaMemset(l.device,0,total));}
            }
            CK(cudaDeviceSynchronize());
            std::string marker="kv-dma/"+std::to_string(job.kib)+"/"+std::to_string(job.mode)+"/"+std::to_string(trial);
            if(focused)nvtxRangePushA(marker.c_str());
            auto start=Clock::now();double st=thread_us();
            int status=0;
            for(int i=0;i<count;i++){
                bool d2h=job.dir==1||i==1;auto& l=lanes[i];CK(cudaEventRecord(l.start,l.stream));
                if(job.mode==0)individual(i);
                if(job.mode==1){
                    CUmemcpyAttributes attr{};attr.srcAccessOrder=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
                    size_t first=0,failed=0;
                    auto err=cuMemcpyBatchAsync(dst[i].data(),src[i].data(),lengths.data(),n,&attr,&first,1,&failed,l.stream);
                    if(err!=CUDA_SUCCESS)status=err;
                }
                if(job.mode==2)CK(cudaGraphLaunch(execs[i],l.stream));
                if(job.mode>=3){
                    scatter<<<job.mode==3?8:114,256,0,l.stream>>>((uint4*)(d2h?l.mapped:l.device),(uint4*)(d2h?l.device:l.mapped),gpu_order,n,frag/16);
                    CK(cudaGetLastError());
                }
                CK(cudaEventRecord(l.end,l.stream));
            }
            const double sub_thread=thread_us()-st,submit=micros(start,Clock::now());
            float ms[2]={0,0};
            for(int i=0;i<count;i++)CK(cudaEventSynchronize(lanes[i].end));
            const double wall=micros(start,Clock::now());
            if(focused)nvtxRangePop();
            bool verified=!status;
            for(int i=0;i<count;i++){
                bool d2h=job.dir==1||i==1;auto& l=lanes[i];CK(cudaEventElapsedTime(&ms[i],l.start,l.end));
                if(d2h)std::memcpy(actual.data(),l.host,total);
                else CK(cudaMemcpy(actual.data(),l.device,total,cudaMemcpyDeviceToHost));
                for(size_t j=0;j<n;j++)if(std::memcmp(&actual[order[j]*frag],&reference[j*frag],frag)){verified=false;break;}
            }
            if(trial>=0||status)
                printf("%d,%d,%d,%d,%d,%d,%zu,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.6f,%.6f,%d,%d\n",rep,job.kib,job.dir,job.layout,job.mode,trial,total*count,n*count,(job.mode==0?n:1)*count,prep,prep_thread,submit,sub_thread,wall,ms[0],ms[1],verified,status);
            if(status)break;
            if(!verified)return 17;
        }
        for(int i=0;i<count;i++)if(job.mode==2){CK(cudaGraphExecDestroy(execs[i]));CK(cudaGraphDestroy(graphs[i]));}
        fflush(stdout);
    }
    return 0;
}
