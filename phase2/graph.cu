#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cupti.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
#define CUDA(f) do {auto rc=(f); if(rc!=cudaSuccess) throw runtime_error(string(#f)+" "+cudaGetErrorString(rc));}while(0)
static long long now(){return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();}
__host__ __device__ unsigned work(unsigned v,int rounds){for(int i=0;i<rounds;++i)v=(v^(v>>13))*1664525u+1013904223u;return v;}
__device__ unsigned long long gt(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
template<bool stamps> __global__ void task(unsigned *x,int stride,int node,int p,int q,int rounds,unsigned long long *trace){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    bool mark=stamps && threadIdx.x==0;
    if(mark)trace[2*(node*gridDim.x+blockIdx.x)]=gt();
    unsigned v=x[p*stride+k];if(q>=0)v^=x[q*stride+k];
    x[node*stride+k]=work(v+node,rounds);
    if(mark)trace[2*(node*gridDim.x+blockIdx.x)+1]=gt();
}
struct Shape{string name; int nodes,grid,rounds;};
int main(int argc,char**argv){
 if(argc!=5)return 2;
 string dest=argv[1],mode=argv[2];int block=stoi(argv[3]),stamps=stoi(argv[4]);
 ofstream times(dest+"/timing.csv"),edges(dest+"/topology.csv"),trace(dest+"/marks.csv"),sub(dest+"/submissions.csv");
 times<<"case_id,shape,nodes,grid,rounds,stamps,rep,device_us,submit_us,checksum\n";
 edges<<"case_id,graph,exec,ordinal,node,type,p,q\n";trace<<"case_id,rep,ordinal,first_ns,last_ns\n";
 sub<<"case_id,rep,host_start_ns,host_end_ns\n";
 vector<Shape> shapes={{"chain",8,1,8},{"chain",64,1,8},{"chain",256,1,8},{"chain",64,114,8},{"chain",64,114,256},{"fork",64,1,8},{"fork",64,114,256},{"copies",64,114,8}};
 shuffle(shapes.begin(),shapes.end(),mt19937(618+block));
 cudaStream_t s;CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); cudaEvent_t a,b;CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
 if(mode!="normal")CUDA(cudaProfilerStart());
 for(int cas=0;cas<(int)shapes.size();++cas){
    auto opt=shapes[cas];int N=opt.nodes,S=opt.grid*32;size_t bytes=S*sizeof(unsigned);
    unsigned *x,*pin;unsigned long long *ticks;CUDA(cudaMalloc(&x,(N+1)*bytes));CUDA(cudaMallocHost(&pin,bytes));
    CUDA(cudaMalloc(&ticks,2*(N+1)*opt.grid*sizeof(*ticks)));vector<unsigned long long> ts(2*(N+1)*opt.grid);
    for(int i=0;i<S;++i)pin[i]=7+i;CUDA(cudaMemcpy(x,pin,bytes,cudaMemcpyHostToDevice));
    cudaGraph_t g;CUDA(cudaGraphCreate(&g,0));vector<cudaGraphNode_t> nodes(N+1);vector<int> pa(N+1),pb(N+1,-1),cp(N+1);vector<unsigned> expected(N+1,7);
    for(int i=1;i<=N;++i){
        int p=i-1,q=-1;
        if(opt.name=="fork" && i>1){if(i%3==2)p=i-2;else if(i%3==0)q=i-2;}
        vector<cudaGraphNode_t> dep;if(p)dep.push_back(nodes[p]);if(q>0)dep.push_back(nodes[q]);
        pa[i]=p;pb[i]=q;
        if(opt.name=="copies" && i%8==1){cp[i]=1;CUDA(cudaGraphAddMemcpyNode1D(&nodes[i],g,dep.data(),dep.size(),x+i*S,pin,bytes,cudaMemcpyHostToDevice));expected[i]=7;}
        else{int r=opt.rounds;void *args[]={&x,&S,&i,&p,&q,&r,&ticks};cudaKernelNodeParams prm{};prm.func=stamps?(void*)task<true>:(void*)task<false>;prm.gridDim=dim3(opt.grid);prm.blockDim=dim3(32);prm.kernelParams=args;CUDA(cudaGraphAddKernelNode(&nodes[i],g,dep.data(),dep.size(),&prm));expected[i]=work((expected[p]^(q>=0?expected[q]:0))+i,r);}
    }
    cudaGraphExec_t exec;CUDA(cudaGraphInstantiate(&exec,g,0));uint32_t gid=0,eid=0;
    if(mode=="normal" && (cuptiGetGraphId((CUgraph)g,&gid)!=CUPTI_SUCCESS || cuptiGetGraphExecId((CUgraphExec)exec,&eid)!=CUPTI_SUCCESS))throw runtime_error("graph ids");
    for(int i=1;i<=N;++i){uint64_t id=0;if(mode=="normal" && cuptiGetGraphNodeId((CUgraphNode)nodes[i],&id)!=CUPTI_SUCCESS)throw runtime_error("node id");
        edges<<cas<<','<<gid<<','<<eid<<','<<i<<','<<id<<','<<(cp[i]?"copy":"kernel")<<','<<pa[i]<<','<<pb[i]<<'\n';}
    for(int r=0;r<5;r++)CUDA(cudaGraphLaunch(exec,s));CUDA(cudaStreamSynchronize(s));
    for(int rep=0;rep<(mode=="normal"?31:6);++rep){
        string tag="P2_"+to_string(cas)+"_"+to_string(rep);nvtxRangePushA(tag.c_str());CUDA(cudaEventRecord(a,s));
        long long t=now();CUDA(cudaGraphLaunch(exec,s));long long u=now();CUDA(cudaEventRecord(b,s));CUDA(cudaEventSynchronize(b));nvtxRangePop();
        float ms;CUDA(cudaEventElapsedTime(&ms,a,b));times<<cas<<','<<opt.name<<','<<N<<','<<opt.grid<<','<<opt.rounds<<','<<stamps<<','<<rep<<','<<ms*1000<<','<<(u-t)/1000.<<','<<expected.back()<<'\n';
        sub<<cas<<','<<rep<<','<<t<<','<<u<<'\n';
        if(stamps){CUDA(cudaMemcpy(ts.data(),ticks,ts.size()*sizeof(*ticks),cudaMemcpyDeviceToHost));
          for(int i=1;i<=N;++i)if(!cp[i]){unsigned long long lo=~0ull,hi=0;for(int j=0;j<opt.grid;++j){lo=min(lo,ts[2*(i*opt.grid+j)]);hi=max(hi,ts[2*(i*opt.grid+j)+1]);}trace<<cas<<','<<rep<<','<<i<<','<<lo<<','<<hi<<'\n';}}
    }
    vector<unsigned> host((N+1)*S);CUDA(cudaMemcpy(host.data(),x,host.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for(int k=0;k<S;k++){expected[0]=7+k;for(int i=1;i<=N;i++){expected[i]=cp[i]?7+k:work((expected[pa[i]]^(pb[i]>=0?expected[pb[i]]:0))+i,opt.rounds);if(expected[i]!=host[i*S+k])throw runtime_error("incorrect output");}}
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(g));CUDA(cudaFreeHost(pin));CUDA(cudaFree(x));CUDA(cudaFree(ticks));
 }
 if(mode!="normal")CUDA(cudaProfilerStop());
 ofstream(dest+"/done.json")<<"{\"checked\":true}\n";return 0;
}
