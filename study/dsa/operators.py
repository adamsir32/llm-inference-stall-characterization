"""Exact sparse-indexer decomposition on production Hopper operators. Run from repo root."""
import sys, site
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
site.addsitedir(str(Path('local/deps').resolve()))
from dsa import *
import triton
import triton.language as tl
from flashinfer.topk import top_k_page_table_transform

@triton.jit
def _gather_pages(cache, table, key, scale, NP:tl.constexpr):
    page=tl.program_id(0)
    src=tl.load(table+page)
    lane=tl.arange(0,1024)
    for j in tl.static_range(8):
        pos=j*1024+lane
        tl.store(key+page*8192+pos,tl.load(cache+src*8448+pos))
    i=tl.arange(0,64)
    tl.store(scale+page*64+i,tl.load((cache+src*8448+8192).to(tl.pointer_type(tl.float32))+i))

class SharedCase(Case):
    def __init__(self,B,L,pct,G,seed=271,prefix=None):
        super().__init__('decode',B,L,1,2048,seed)
        assert B%G==0 and G%2==0
        self.G=G;self.PF=(L*pct//100)//64*64 if prefix is None else prefix;self.S=L-self.PF
        assert 0<=self.PF<=L and self.PF%64==0
        np=self.PF//64;self.Atable=self.table
        owners=torch.arange(B,device=D)//G*G
        self.table=self.Atable.clone()
        if np:
            self.table[:,:np]=self.Atable[owners,:np]
        used,inverse=self.table.unique(sorted=True,return_inverse=True)
        self.bt=inverse.reshape_as(self.table).int()
        self.bp=self.pkey[used.long()].contiguous()
        if np:
            self.pkey[self.Atable[:,:np].long()]=self.bp[self.bt[:,:np].long()]
        assert torch.equal(self.pkey[self.Atable.long()],self.bp[self.bt.long()])
        assert used.numel()==(B//G)*np+B*(L//64-np)
        self.nphys=used.numel()
        self.pre=self.bt[::G,:np].contiguous();self.suf=self.bt[:,np:].contiguous()
        self.pair=self.bt[::2,:np].contiguous()
        self.ab={};self.seg={}
        for length,rows in {(L,B),(self.PF,B//2),(self.S,B)}:
            if length:
                lens=integers([length]*rows)
                self.ab[length,rows]=(lens,dg.get_paged_mqa_logits_metadata(lens,64,dg.get_num_sms()))
        for width in {self.PF,self.S,L,2*self.K,self.K}:
            if width:self.seg[width]=integers([width]*B)
        merged=min(self.PF,self.K)+min(self.S,self.K)
        self.seg[merged]=integers([merged]*B)
        self.ksg=integers([0]*G);self.keg=integers([self.PF]*G)
        self.physK=torch.empty((B//G,self.PF,128),device=D,dtype=fp)
        self.physS=torch.empty((B//G,self.PF),device=D)
        if self.PF:self.gather()
        self.savedK=self.physK.clone();self.savedS=self.physS.clone()
        self.shadow=self.bp.flip([0]);self.qshadow=self.q.flip([0])
        self.k=None;self.sf=None
    def gather(self):
        n=self.pre.numel()
        if n:_gather_pages[(n,)](self.bp,self.pre,self.physK.view(torch.uint8),self.physS,self.PF//64,num_warps=8)
    def paged(self,cache,table,width,n=1,q=None):
        q=self.q if q is None else q
        lens,meta=self.ab[width,self.B//n]
        return dg.fp8_paged_mqa_logits(q.view(-1,n,64,128),cache,self.w,lens,table,meta,width,clean_logits=False).reshape(self.B,width)
    def disturb(self):return self.paged(self.shadow,self.bt,self.L,q=self.qshadow)
    def prepare(self,method):
        if method=='C' and self.PF:self.gather()
    def pieces(self,method):
        if method=='A':return [self.paged(self.pkey,self.Atable,self.L)]
        if method=='B' or self.PF==0:return [self.paged(self.bp,self.bt,self.L)]
        if method=='D':
            pre=self.paged(self.bp,self.pair,self.PF,n=2)
        else:
            k,s=(self.savedK,self.savedS) if method=='O' else (self.physK,self.physS)
            out=[]
            for g in range(self.B//self.G):
                a=g*self.G;b=a+self.G
                out.append(dg.fp8_mqa_logits(self.q[a:b],(k[g],s[g]),self.w[a:b],self.ksg,self.keg,clean_logits=False))
            pre=out[0] if len(out)==1 else torch.cat(out,dim=0)
        return [pre,self.paged(self.bp,self.suf,self.S)] if self.S else [pre]
    def select_seg(self,s):
        n=s.shape[1]
        if n<=self.K:return torch.arange(n,device=D,dtype=torch.int32).expand(self.B,-1)
        out=torch.empty((self.B,self.K),device=D,dtype=torch.int32)
        lens=self.seg[n] if n in self.seg else self.ke
        torch.ops.dsa_probe.select_rows(s,out,lens)
        return out
    def local_cands(self,parts):
        if len(parts)==1:return self.select_seg(parts[0]),None
        pp=[];vv=[];offset=0
        for s in parts:
            i=self.select_seg(s);pp.append(i+offset);vv.append(s.gather(1,i.long()));offset+=s.shape[1]
        return torch.cat(pp,1),torch.cat(vv,1)
    def merge(self,ids,s):
        if s is None:return ids
        if s.shape[1] not in self.seg:raise ValueError('candidate width must have length metadata')
        return ids.gather(1,self.select_seg(s).long())
    def select_map(self,s):
        return top_k_page_table_transform(s,self.table,self.ke,self.K,row_to_batch=self.rows_b,page_size=64)
    def chain(self,method,selection='full',events=None):
        def mark(i):
            if events:events[i].record()
        mark(0);self.prepare(method);mark(1);parts=self.pieces(method);mark(2)
        if selection=='local':
            ids,s=self.local_cands(parts);mark(3);ids=self.merge(ids,s);mark(4);phys=self.mapping(ids)
        else:
            score=parts[0] if len(parts)==1 else torch.cat(parts,1);mark(3)
            if selection=='fi':
                phys=self.select_map(score);mark(4)
            else:
                ids=self.select_seg(score);mark(4);phys=self.mapping(ids)
        mark(5);y=self.mla(phys);mark(6);return y
