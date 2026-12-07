"""Single-layer DeepSeek V3.2 operator replay. Inputs are seeded activations, not model outputs."""
import csv,os,math,random,hashlib,json
from pathlib import Path
import torch
import deep_gemm as dg
from vllm.attention.ops.flashmla import get_mla_metadata,flash_mla_with_kvcache,flash_mla_sparse_prefill
from vllm.v1.attention.backends.mla.flashmla_sparse import triton_convert_req_index_to_global_index as map_pages
D='cuda';fp=torch.float8_e4m3fn;bf=torch.bfloat16
MODEL_SCALE=(1+.1*math.log(40))**2/math.sqrt(192)
INDEX_SCALE=1/math.sqrt(64*128)
torch.ops.load_library(str(Path('local/sgbuild/dsa_sg.so').resolve()))
def write(name,rows):
    if not rows:return
    path=Path(os.environ.get('OUT','results'))/(name+'.csv');path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not f.tell():w.writeheader()
        w.writerows(rows)
def quant(x,index=False):
    s=x.float().abs().amax(-1,keepdim=True).clamp_min(1e-5)/448
    if index:s=torch.exp2(torch.ceil(torch.log2(s)))
    return (x.float()/s).to(fp),s
def integers(x):return torch.as_tensor(x,device=D,dtype=torch.int32)
class Case:
    def __init__(self,mode,B,L,N,K,seed=271):
        self.mode,self.B,self.L,self.N,self.K=mode,B,L,N,K
        self.rows=B*N;self.pages=L//64;self.P=B*self.pages
        assert L%64==0 and N<=L and K<=L
        torch.manual_seed(seed+B+L+N)
        self.table=torch.randperm(self.P,device=D).int().view(B,-1)
        self.itable=self.table
        self.rows_b=torch.arange(B,device=D,dtype=torch.int32).repeat_interleave(N)
        self.ke=(torch.arange(N,device=D,dtype=torch.int32)+L-N+1).repeat(B)
        self.ks=torch.zeros_like(self.ke)
        self.k=torch.empty((B*L,128),device=D,dtype=fp);self.sf=torch.empty(B*L,device=D)
        self.pkey=torch.empty((self.P,64,1,132),device=D,dtype=torch.uint8)
        self.kv=torch.empty((self.P,64,1,656),device=D,dtype=torch.uint8)
        for p in range(0,self.P,256):
            count=min(256,self.P-p);a=p*64;b=(p+count)*64
            k,s=quant(torch.randn(b-a,128,device=D,dtype=bf),index=True)
            self.k[a:b]=k;self.sf[a:b]=s[:,0]
            pack=torch.cat([k.view(torch.uint8).reshape(count,-1),s.view(torch.uint8).reshape(count,-1)],1).reshape(count,64,1,132)
            self.pkey[self.table.flatten()[p:p+count].long()]=pack
            v=torch.randn(b-a,576,device=D,dtype=bf);val,ss=quant(v[:,:512].reshape(-1,4,128))
            self.kv[p:p+count]=torch.cat([val.view(torch.uint8).reshape(-1,512),ss.view(torch.uint8).reshape(-1,16),v[:,512:].contiguous().view(torch.uint8)],dim=1).reshape(count,64,1,656)
        self.q,qs=quant(torch.randn(self.rows,64,128,device=D,dtype=bf),index=True);self.w=(torch.randn(self.rows,64,device=D)*qs.squeeze(-1)*INDEX_SCALE).contiguous()
        self.mq=torch.randn(self.rows,128,576,device=D,dtype=bf)
        self.ds=[]
        if mode=='decode':
            for start in range(0,N,2):
                n=min(2,N-start);lens=integers([L-N+start+n]*B)
                md=dg.get_paged_mqa_logits_metadata(lens,64,dg.get_num_sms())
                self.ds.append((n,self.q.view(B,N,64,128)[:,start:start+n].contiguous(),self.w.view(B,N,64)[:,start:start+n].reshape(-1,64).contiguous(),lens,md))
        self.lens=integers([K]*B);self.block=torch.zeros((B,1),device=D,dtype=torch.int32)
        self.meta=get_mla_metadata(self.lens,N*128,1,128,True,K)
        self.local=torch.empty((self.rows,K),device=D,dtype=torch.int32)
        self.contig=(self.rows_b[:,None]*L+torch.arange(K,device=D,dtype=torch.int32)).contiguous()
        self.saved=None;self.saved_phys=None;self.packed=None
    def score(self):
        if self.mode=='decode':
            out=[dg.fp8_paged_mqa_logits(q,self.pkey,w,lens,self.itable,md,self.L,clean_logits=True).view(self.B,n,self.L) for n,q,w,lens,md in self.ds]
            return (out[0] if len(out)==1 else torch.cat(out,dim=1)).reshape(self.rows,self.L)
        out=[]
        for b in range(self.B):
            a=b*self.N;c=(b+1)*self.N;j=b*self.L;k=(b+1)*self.L
            out.append(dg.fp8_mqa_logits(self.q[a:c],(self.k[j:k],self.sf[j:k]),self.w[a:c],self.ks[a:c],self.ke[a:c]))
        return out[0] if len(out)==1 else torch.cat(out)
    def select(self,logits,method='auto'):
        if self.K==2048 and method!='torch':
            torch.ops.dsa_probe.select_rows(logits,self.local,self.ke);return self.local
        ids=logits.topk(self.K,dim=-1,sorted=False).indices.int()
        return torch.where(ids<self.ke[:,None],ids,-1)
    def mapping(self,idx):
        return map_pages(self.rows_b,self.table,idx,BLOCK_SIZE=64,NUM_TOPK_TOKENS=self.K)
    def mla(self,phys,kv=None):
        return flash_mla_with_kvcache(self.mq.view(self.B,self.N,128,576),self.kv if kv is None else kv,self.block,self.lens,512,*self.meta,softmax_scale=MODEL_SCALE,is_fp8_kvcache=True,indices=phys.view(self.B,self.N,self.K))[0]
    def unpack(self,rows):
        return torch.cat([(rows[:,:512].contiguous().view(fp).float().reshape(-1,4,128)*rows[:,512:528].contiguous().view(torch.float32).reshape(-1,4,1)).reshape(-1,512),rows[:,528:].contiguous().view(bf).float()],1).to(bf).float()
    def prepare_oracle(self):
        lg=self.score();self.saved=self.select(lg).clone();self.saved_phys=self.mapping(self.saved)
    def packed_oracle(self):
        # Every query keeps exactly its selected, ordered, quantized KV bytes. Offline repack excluded.
        assert self.N==1
        self.packed=self.kv.view(-1,656)[self.saved_phys.long()].reshape(-1,64,1,656).contiguous()
        self.compact=torch.arange(self.rows*self.K,device=D,dtype=torch.int32).view(self.rows,-1)
        a=self.mla(self.saved_phys);b=self.mla(self.compact,self.packed)
        assert torch.equal(a,b)
    def compare(self,logits,a,b,ya,yb):
        # Native exact selectors may choose different IDs when scores tie at rank K.
        # Test equivalence on actual inputs and check any materially different output against its own reference.
        rows=self.rows
        sa=a.sort().values;sb=b.sort().values
        cut=logits.topk(self.K,sorted=False).values.min(1).values
        for ids in (sa,sb):
            assert (ids>=0).all() and (ids<self.ke[:,None]).all() and (ids.diff(dim=1)>0).all()
            assert (logits.gather(1,ids.long()).min(1).values>=cut).all()
        different=(sa!=sb).any(1)
        yy=ya.reshape(rows,128,512).float();zz=yb.reshape_as(yy).float()
        err=(yy-zz).flatten(1).norm(dim=1)/yy.flatten(1).norm(dim=1)
        assert not ((err>.025)&~different).any()
        for row in (err>.025).nonzero().flatten().tolist():
            for ids,actual in [(a,yy),(b,zz)]:
                i=ids[row].long();phys=self.table[row//self.N,i//64]*64+i%64
                kv=self.unpack(self.kv.view(-1,656)[phys.long()]);qq=self.mq[row].float()
                gold=torch.softmax((qq@kv.T)*MODEL_SCALE,-1)@kv[:,:512]
                assert (actual[row]-gold).norm()/gold.norm()<.025
        return float(err.max()),int(different.sum()),int((err>.025).sum())
    def validate(self):
        lg=self.score();ii=self.select(lg).clone();phys=self.mapping(ii);y=self.mla(phys).view(self.rows,128,512)
        assert torch.isfinite(y).all()
        for row in sorted({0,self.rows//2,self.rows-1}):
            b=row//self.N;limit=int(self.ke[row]);s=[]
            q=self.q[row].float();w=self.w[row]
            for start in range(0,limit,2048):
                en=min(start+2048,limit);k=self.k[b*self.L+start:b*self.L+en].float()
                s.append(((k@q.T).relu()*w).sum(-1)*self.sf[b*self.L+start:b*self.L+en])
            ref=torch.cat(s);err=(ref-lg[row,:limit]).abs().max().item()
            normerr=float((ref-lg[row,:limit]).norm()/ref.norm().clamp_min(1e-9))
            # The very first causal row has one signed weighted score and may nearly cancel.
            ok=(normerr<.001 and err<.001*ref.abs().max()) or (limit<16 and err<.005)
            assert ok,(self.mode,err,normerr,limit)
            idx=ii[row];valid=idx[idx>=0].long();assert len(valid)==min(self.K,limit) and valid.unique().numel()==len(valid)
            threshold=ref.topk(len(valid)).values.min()
            cut=lg[row,:limit].topk(len(valid)).values.min()
            assert valid.max()<limit and lg[row,valid].min()>=cut and ref[valid].min()>=threshold-2*err-1e-6
            refids=ref.topk(len(valid)).indices;recall=float(torch.isin(valid,refids).float().mean())
            expected=self.table[b,valid//64]*64+valid%64
            assert torch.equal(phys[row,idx>=0].long(),expected)
            kv=self.unpack(self.kv.view(-1,656)[expected.long()]);heads=[0,17,65,127];qq=self.mq[row,heads].float()
            refout=torch.softmax((qq@kv.T)*MODEL_SCALE,-1)@kv[:,:512]
            actual=y[row,heads].float();rel=float((actual-refout).norm()/refout.norm())
            assert rel<.025,(self.mode,rel)
            write('checks',[dict(mode=self.mode,B=self.B,L=self.L,Q=self.N,K=self.K,row=row,max_score_abs=err,score_rel=normerr,fp32_set_recall=recall,attention_rel=rel,topk_threshold_slack=float(threshold-ref[valid].min()),valid=len(valid),logical_unique=valid.unique().numel())])
