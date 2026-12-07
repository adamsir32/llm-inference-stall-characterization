// Standalone CUPTI consumer. Run without Nsight or Kineto.
#include <cupti.h>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
static std::ofstream records, calibration;
static std::mutex lock_;
static size_t drops=0;
static void check_(CUptiResult r,const char* op){if(r!=CUPTI_SUCCESS){const char* s="";cuptiGetResultString(r,&s);fprintf(stderr,"CUPTI %s: %s\n",op,s);std::abort();}}
#define checked(expr) check_((expr),#expr)
#ifdef LEGACY_CUPTI
using KernelRecord=CUpti_ActivityKernel9;
#else
using KernelRecord=CUpti_ActivityKernel10;
#endif
static std::ofstream cloned;
static CUpti_SubscriberHandle subscriber;
static void CUPTIAPI resource(void*,CUpti_CallbackDomain,CUpti_CallbackId id,const void* cb){
 if(id!=CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED)return;
 const auto* data=static_cast<const CUpti_ResourceData*>(cb);
 auto* graph=static_cast<const CUpti_GraphData*>(data->resourceDescriptor);
 if(!graph || !graph->originalNode || !graph->node)return;
 uint64_t orig=0,node=0;
 if(cuptiGetGraphNodeId(graph->originalNode,&orig)==CUPTI_SUCCESS && cuptiGetGraphNodeId(graph->node,&node)==CUPTI_SUCCESS){
   std::lock_guard<std::mutex> guard(lock_);cloned<<node<<','<<orig<<'\n';
 }
}
extern "C" void track_clones(const char*path){
 cloned.open(std::string(path)+"/clone_map.csv");cloned<<"node,original\n";
 checked(cuptiSubscribe(&subscriber,resource,nullptr));
 checked(cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED));
}
static void CUPTIAPI allocbuf(uint8_t**p,size_t*s,size_t*n){*s=4<<20;*n=0;void*v=nullptr;if(posix_memalign(&v,64,*s))std::abort();*p=(uint8_t*)v;}
static void row(const char*k,uint64_t a,uint64_t b,uint32_t corr,uint32_t gid,uint64_t node,uint32_t stream,uint32_t tid,const char*name,uint64_t bytes=0){
 records<<k<<','<<a<<','<<b<<','<<corr<<','<<gid<<','<<node<<','<<stream<<','<<tid<<','<<std::quoted(name?name:"")<<','<<bytes<<'\n';
}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t*p,size_t len,size_t valid){
 std::lock_guard<std::mutex> guard(lock_);CUpti_Activity*x=nullptr;
 while(true){auto rc=cuptiActivityGetNextRecord(p,valid,&x);if(rc==CUPTI_ERROR_MAX_LIMIT_REACHED)break;checked(rc);
 switch(x->kind){
 case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:{auto*v=(KernelRecord*)x;row("kernel",v->start,v->end,v->correlationId,v->graphId,v->graphNodeId,v->streamId,0,v->name);break;}
 case CUPTI_ACTIVITY_KIND_MEMCPY:{auto*v=(CUpti_ActivityMemcpy6*)x;row("copy",v->start,v->end,v->correlationId,v->graphId,v->graphNodeId,v->streamId,0,std::to_string(v->copyKind).c_str(),v->bytes);break;}
 case CUPTI_ACTIVITY_KIND_MEMSET:{auto*v=(CUpti_ActivityMemset4*)x;row("set",v->start,v->end,v->correlationId,v->graphId,v->graphNodeId,v->streamId,0,"memset");break;}
 case CUPTI_ACTIVITY_KIND_RUNTIME:case CUPTI_ACTIVITY_KIND_DRIVER:{auto*v=(CUpti_ActivityAPI*)x;const char *name=nullptr;auto dom=x->kind==CUPTI_ACTIVITY_KIND_RUNTIME?CUPTI_CB_DOMAIN_RUNTIME_API:CUPTI_CB_DOMAIN_DRIVER_API;cuptiGetCallbackName(dom,v->cbid,&name);row(dom==CUPTI_CB_DOMAIN_RUNTIME_API?"runtime":"driver",v->start,v->end,v->correlationId,0,0,0,v->threadId,name);break;}
 default:break;
 }}
 size_t lost=0;checked(cuptiActivityGetNumDroppedRecords(ctx,stream,&lost));drops+=lost;free(p);
}
static long long mono(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void anchor(){for(int i=0;i<11;i++){uint64_t t;auto a=mono();checked(cuptiGetTimestamp(&t));auto b=mono();calibration<<a<<','<<b<<','<<t<<'\n';}}
static CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_RUNTIME,CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET,CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL};
extern "C" void begin(const char*d){
 records.open(std::string(d)+"/activities.csv");records<<"kind,start,end,corr,graph,node,stream,thread,name,bytes\n";
 if(cloned.is_open())cloned.flush();calibration.open(std::string(d)+"/anchors.csv");calibration<<"lo,hi,cupti\n";anchor();
 checked(cuptiActivityRegisterCallbacks(allocbuf,complete));for(auto k:kinds){fprintf(stderr,"CUPTI enable %d\n",(int)k);checked(cuptiActivityEnable(k));}
}
extern "C" void finish(){
 for(auto k:kinds)checked(cuptiActivityDisable(k));checked(cuptiActivityFlushAll(0));anchor();records.close();calibration.close();
 fprintf(stderr,"CUPTI dropped records: %zu\n",drops);if(drops)std::abort();
}
