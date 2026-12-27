"""Single-T4 Qwen2.5 experiments. Only the test harness sees fixture data."""
import torch, time, math, statistics as st
from types import SimpleNamespace
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers import DynamicCache

import triton
import triton.language as tl
@triton.jit
def _scale18(X,W,R,Y):
    j=tl.program_id(0)
    i=tl.arange(0,2048)
    a=j*1536+i
    x=tl.load(X+a,i<1536,0.).to(tl.float32)
    r=tl.load(R+j)
    y=(x*r).to(tl.float16)
    tl.store(Y+a,y*tl.load(W+i,i<1536,0.),i<1536)
def scale18(x,layer):
    # Keep the reference FP32 reduction order and reciprocal square root.
    r=torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+layer.variance_epsilon)
    y=torch.empty_like(x)
    _scale18[(x.numel()//1536,)](x,layer.weight,r,y,num_warps=4)
    return y

class Decode:
    def __init__(self,target,b,mode):
        self.target,self.b,self.mode=target,b,mode
        self.dev=target.device
        self.pos=torch.zeros(b,dtype=torch.long,device=self.dev)
        self.ids=torch.zeros_like(self.pos)
        self.idx=torch.arange(b,device=self.dev)
        self.axis=torch.arange(832,device=self.dev)
        self.k=torch.zeros((28,b,2,832,128),device=self.dev,dtype=target.dtype)
        self.v=torch.zeros_like(self.k)
        self.pack=mode in ('pack','combo','dual','half16','fusion16','scale18')
        self.fp=mode in ('fp','combo','dual','half16','fusion16','scale18')
        if self.fp and mode!='half16':
            self.k=self.k.float()
            self.v=self.v.float()
        if self.pack and (target,'packed16') in _banks:
            self.weights=_banks[target,'packed16']
        elif self.pack:
            self.weights=[]
            _banks[target,'packed16']=self.weights
            for l in target.model.layers:
                a=l.self_attn
                pp=(a.q_proj,a.k_proj,a.v_proj)
                self.weights.append((torch.cat([p.weight for p in pp]),torch.cat([p.bias for p in pp]),torch.cat([l.mlp.gate_proj.weight,l.mlp.up_proj.weight])))
        self.pin=torch.empty((2,b),dtype=torch.long,pin_memory=True) if mode in ('fast','pin','compact','norm') else None
        self.style=''
        self.pinned=torch.empty((2,b),dtype=torch.long,pin_memory=True)
        self.stage=torch.empty_like(self.pinned,device=self.dev)
        self.host16=torch.empty(b,dtype=torch.long,pin_memory=True)
        self.previous16=None
        self.graph=None
        self.width=832
    def clear(self):
        self.previous16=None
        for x in [self.k,self.v,self.ids,self.pos]:x.zero_()
    def load(self,i,kv,n):
        for j,l in enumerate(kv.layers):
            self.k[j,i,:,:n].copy_(l.keys[0])
            self.v[j,i,:,:n].copy_(l.values[0])
    def compute(self):
        net=self.target.model
        b=self.rows if hasattr(self,"rows") else self.b
        x=net.embed_tokens(self.ids[:b,None])
        c,s=net.rotary_emb(x,self.pos[:b,None])
        valid=self.axis[None,:self.width]<=self.pos[:b,None]
        mask=torch.zeros_like(valid,dtype=x.dtype).masked_fill_(~valid,float('-inf'))[:,None,None,:]
        for j,l in enumerate(net.layers):
            a=l.self_attn
            u=scale18(x,l.input_layernorm) if self.mode=="scale18" else rms12(x,l.input_layernorm) if self.mode in ("norm","fusion16") else l.input_layernorm(x)
            if self.pack:
                wq,bq,wm=self.weights[j]
                Q,K,V=torch.nn.functional.linear(u,wq,bq).split((1536,256,256),dim=-1)
                q,k,v=Q.view(b,12,1,128),K.view(b,2,1,128),V.view(b,2,128)
            else:
                q=a.q_proj(u).view(b,12,1,128)
                k=a.k_proj(u).view(b,2,1,128)
                v=a.v_proj(u).view(b,2,128)
            q,k=apply_rotary_pos_emb(q,k,c,s)
            self.k[j,self.idx[:b],:,self.pos[:b]]=k[:,:,0].to(self.k.dtype)
            self.v[j,self.idx[:b],:,self.pos[:b]]=v.to(self.v.dtype)
            K,V=self.k[j,:b,:,:self.width],self.v[j,:b,:,:self.width]
            if self.mode=='fast':y=attention11(q,K,V,self.pos,self.width)
            elif self.mode in ('math','pin','compact','norm','fp','pack','combo','dual','half16','fusion16','scale18'):
                q=q.view(b,2,6,128)
                w=(q.float() @ K.float().transpose(-1,-2))*0.08838834764831845
                y=((w+mask).softmax(-1)@V.float()).to(x.dtype)
                if self.mode=='dual':
                    for width in (576,320,192):
                        if self.width>width:
                            kk=K[:,:,:width].contiguous()
                            vv=V[:,:,:width].contiguous()
                            a1=(q.float()@kk.float().transpose(-1,-2))*0.08838834764831845
                            alt=((a1+mask[:,:,:,:width]).softmax(-1)@vv.float()).to(x.dtype)
                            y=torch.where((self.pos[:b]<width)[:,None,None,None],alt,y)
            else:
                y=torch.nn.functional.scaled_dot_product_attention(q,K.repeat_interleave(6,1),V.repeat_interleave(6,1),attn_mask=mask)
            x=x+a.o_proj(y.reshape(b,1,1536))
            if self.pack:
                gate,up=torch.nn.functional.linear(scale18(x,l.post_attention_layernorm) if self.mode=="scale18" else rms12(x,l.post_attention_layernorm) if self.mode=="fusion16" else l.post_attention_layernorm(x),wm).chunk(2,dim=-1)
                x=x+l.mlp.down_proj(l.mlp.act_fn(gate)*up)
            else:x=x+l.mlp(rms12(x,l.post_attention_layernorm) if self.mode=="norm" else l.post_attention_layernorm(x))
        x=net.norm(x)
        if self.mode=='head':
            z=torch.cat([self.target.lm_head(x[i:i+1]) for i in range(b)],0)[:,0]
        else:z=self.target.lm_head(x)[:,0]
        self.logits=z
        return z.argmax(-1)
    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.compute()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph={}
        self.results={}
        for width,rows in ([(w,self.b) for w in (192,320,576,832)]+([(192,4),(192,2),(192,1)] if self.mode in ('compact','norm','combo','dual','half16','fusion16','scale18') else [])):
            self.rows=rows
            self.width=width
            with torch.cuda.stream(stream):
                self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                answer=self.compute()
            self.results[width if rows==self.b else -rows]=self.logits
            self.graph[width if rows==self.b else -rows]=(g,answer)
        self.clear()
    def run(self,rs,forced=None):
        ids=[0]*self.b
        pos=[0]*self.b
        for r in rs:
            ids[r.slot]=r.last
            pos[r.slot]=len(r.prompt_ids)+r.out-1
        if 'pinned' in self.style:
            self.pinned[0].copy_(torch.as_tensor(ids))
            self.pinned[1].copy_(torch.as_tensor(pos))
            d=self.stage.copy_(self.pinned,non_blocking=True)
        elif self.pin is not None:
            for i in range(self.b):
                self.pin[0,i]=ids[i]
                self.pin[1,i]=pos[i]
            d=self.pin.to(self.dev,non_blocking=True)
        else:d=torch.tensor([ids,pos],device=self.dev)
        if 'grouped' in self.style:
            # Last physical entry is scratch. Prompt + 63 prior outputs uses positions 0..830.
            d[1].masked_fill_(d[1]==0,831)
        if 'link16' in self.style and self.previous16 is not None and self.previous16[0]==[(r.slot,len(r.prompt_ids)+r.out-1) for r in rs] and (all(r.out>1 for r in rs) or (self.tick16 and all(r.out==1 for r in rs))):
            self.ids[:len(self.previous16[1])].copy_(self.previous16[1])
        else:self.ids.copy_(d[0])
        self.pos.copy_(d[1])
        if self.graph is None:z=self.compute()
        else:
            width=next(w for w in self.graph if w>0 and max(pos)<w)
            if width==192 and -4 in self.graph and (self.mode in ('compact','norm') or 'small' in self.style):
                m=max(r.slot for r in rs)+1
                if m<=4 and ('hybrid18' not in self.style or all(len(r.prompt_ids)%128==0 for r in rs)):width=-4 if 'small' in self.style else -next(i for i in (1,2,4) if m<=i)
            if 'fixed' in self.style:width=832
            if forced is not None:width=forced
            self.last_width=width
            g,z=self.graph[width]
            g.replay()
        if 'link16' in self.style:
            self.previous16=([(r.slot,len(r.prompt_ids)+r.out) for r in rs],z)
            h=self.host16[:len(z)]
            h.copy_(z,non_blocking=True)
            torch.cuda.current_stream().synchronize()
            return h.tolist()
        return z.tolist()

_banks={}
def bank(context,mode,b):
    key=(context.target,mode,b)
    if key not in _banks:
        d=Decode(context.target,b,mode)
        d.capture()
        _banks[key]=d
    return _banks[key]

class Stage10:
    def __init__(self,context,policy):
        self.ctx=context
        self.policy=policy
        self.active=[]
        self.wait=[]
        self.events=[]
        self.hits=0
        self.ema=None
        self.chunk=256
        self.hist={}
        self.tick=0
        self.pg=None
        self.g=None
        self.dev=context.device
        self.net=context.target
        self.size=context.max_active
        if policy.startswith('g/'):
            _,mode,self.rule,self.order=policy.split('/')
            self.g=bank(context,mode,self.size)
            self.g.style=""
            self.g.clear()
            if self.rule=='tile':
                if (self.net,'prefill') not in _banks:_banks[self.net,'prefill']=PrefillGraph(self.net)
                self.pg=_banks[self.net,'prefill']
                self.pg.clear()
    def advance(self,r,ids):
        o=self.net(input_ids=torch.tensor([ids],device=self.dev),past_key_values=r.kv,use_cache=True,logits_to_keep=1)
        r.kv=o.past_key_values
        return int(o.logits[0,-1].argmax())
    def dynamic(self,rs):
        if len(rs)==1:return [self.advance(rs[0],[rs[0].last])]
        ns=[len(r.prompt_ids)+r.out-1 for r in rs]
        n=max(ns)
        pos=torch.tensor(ns,device=self.dev)
        mask=torch.arange(n+1,device=self.dev)[None,:]>=n-pos[:,None]
        kv=DynamicCache(config=self.net.config)
        def pad(x,m):return torch.nn.functional.pad(x,(0,0,n-m,0)) if n>m else x
        for j in range(28):
            pair=[torch.cat([pad(getattr(r.kv.layers[j],name),m) for r,m in zip(rs,ns)]) for name in ('keys','values')]
            kv.update(*pair,j)
        o=self.net(input_ids=torch.tensor([[r.last] for r in rs],device=self.dev),attention_mask=mask,position_ids=pos[:,None],past_key_values=kv,use_cache=True,logits_to_keep=1)
        tokens=o.logits[:,0].argmax(-1).tolist()
        return tokens,o.past_key_values,ns
    def choose(self,r,b):
        if self.policy=='v1':return self.chunk
        if self.g is None or self.pg:return 128
        if self.rule.isdigit():return int(self.rule)
        if not b:return 128
        budget=int(self.rule[1:])
        left=budget-1000*(time.perf_counter()-min(a.sent for a in self.active if a.out))
        for n in (256,128,64):
            if n==256 and len(r.prompt_ids)-r.pos<256:continue
            prior={256:101,128:78,64:70}[n]
            h=self.hist.get(n,[])
            estimate=prior if len(h)<3 else sorted(h)[math.ceil(.9*len(h))-1]+4
            if estimate<=left:return n
        return 64 if self.tick%2==0 else 0
    def rank(self,r):
        age=self.tick-r.join
        if not self.g or self.order=='fifo':return 0
        if age>=16:return -10000-age
        return len(r.prompt_ids)+r.output_tokens*10-age*48
    @torch.inference_mode()
    def step(self,arrivals,emit):
        self.tick+=1
        for a in arrivals:self.wait.append(SimpleNamespace(**a,out=0,kv=None,pos=0,join=self.tick))
        while self.wait and len(self.active)<self.size:
            r=min(self.wait,key=self.rank)
            self.wait.remove(r)
            r.slot=min(set(range(self.size))-{a.slot for a in self.active})
            self.active.append(r)
            self.events.append((r.request_id,'admit',time.perf_counter()))
        def commit(r,t):
            emit(r.request_id,t)
            r.sent=time.perf_counter()
            r.last=t
            r.out+=1
            if r.out==r.output_tokens:self.active.remove(r)
        rs=[a for a in self.active if a.out]
        start=time.perf_counter()
        if rs:
            if self.policy=='baseline':
                for a in rs:commit(a,self.advance(a,[a.last]))
            elif self.g:
                y=self.g.run(rs)
                for a in rs:commit(a,y[a.slot])
            elif len(rs)==1:commit(rs[0],self.advance(rs[0],[rs[0].last]))
            else:
                y,cache,ns=self.dynamic(rs)
                for a,t in zip(rs,y):commit(a,t)
                for j,l in enumerate(cache.layers):
                    for i,(a,n) in enumerate(zip(rs,ns)):
                        a.kv.layers[j].keys=l.keys[i:i+1,:,-n-1:]
                        a.kv.layers[j].values=l.values[i:i+1,:,-n-1:]
        pending=next((a for a in self.active if not a.out),None)
        if pending is not None:
            r=pending
            n=self.choose(r,any(a.out for a in self.active))
            if n:
                if r.pos==0:self.events.append((r.request_id,'prefill',time.perf_counter()))
                ids=r.prompt_ids[r.pos:r.pos+n]
                tiled=self.pg is not None and len(r.prompt_ids)%128==0
                if tiled:
                    token=self.pg.run(r.pos,ids)
                    if r.pos+len(ids)==len(r.prompt_ids):t=int(token)
                else:t=self.advance(r,ids)
                r.pos+=len(ids)
                if r.pos==len(r.prompt_ids):
                    commit(r,t)
                    if self.g and r.out<r.output_tokens:
                        if tiled:
                            for dst,src in [(self.g.k,self.pg.k),(self.g.v,self.pg.v)]:
                                dst[:,r.slot,:,:r.pos].copy_(src[:,0,:,:r.pos])
                        else:self.g.load(r.slot,r.kv,r.pos)
                        r.kv=None
                dt=1000*(time.perf_counter()-start)
                if rs:
                    self.hist.setdefault(n,[]).append(dt)
                    self.hist[n]=self.hist[n][-40:]
                    self.ema=dt if self.ema is None else .6*self.ema+.4*dt
                    if self.ema>100:self.chunk=64
                    elif self.ema<85:self.chunk=256
class PrefillGraph:
    """A single 128-token tile with separate real-length attention for each prefix."""
    def __init__(self,target):
        self.target=target
        self.ids=torch.zeros((1,128),device=target.device,dtype=torch.long)
        self.k=torch.zeros((28,1,2,768,128),device=target.device,dtype=target.dtype)
        self.v=torch.zeros_like(self.k)
        self.gs={}
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for p in range(0,768,128):
            with torch.cuda.stream(stream):
                self.block(p)
            torch.cuda.current_stream().wait_stream(stream)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                y=self.block(p)
            self.gs[p]=(g,y)
        self.clear()
    def clear(self):
        self.ids.zero_()
        self.k.zero_()
        self.v.zero_()
    def block(self,p,body=False):
        net=self.target.model
        x=net.embed_tokens(self.ids)
        pos=torch.arange(p,p+128,device=x.device)
        c,s=net.rotary_emb(x,pos[None])
        mask=None
        if p:
            invalid=torch.arange(p+128,device=x.device)[None,:]>pos[:,None]
            mask=torch.zeros((128,p+128),device=x.device,dtype=x.dtype).masked_fill_(invalid,float('-inf'))[None,None]
        for j,l in enumerate(net.layers):
            a=l.self_attn
            u=l.input_layernorm(x)
            if body and hasattr(self,'packed16'):
                qw,qb,mw=self.packed16[j]
                parts=torch.nn.functional.linear(u,qw,qb).split([1536,256,256],-1)
                proj=lambda f:parts[(a.q_proj,a.k_proj,a.v_proj).index(f)].view(1,128,-1,128).transpose(1,2)
            else:proj=lambda f:f(u).view(1,128,-1,128).transpose(1,2)
            q,k=apply_rotary_pos_emb(proj(a.q_proj),proj(a.k_proj),c,s)
            self.k[j,:,:,p:p+128].copy_(k)
            self.v[j,:,:,p:p+128].copy_(proj(a.v_proj))
            K,V=[pool[j,:,:,:p+128].repeat_interleave(6,1) for pool in (self.k,self.v)]
            y=torch.nn.functional.scaled_dot_product_attention(q,K,V,attn_mask=mask,is_causal=p==0)
            x=x+a.o_proj(y.transpose(1,2).reshape(1,128,-1))
            if body and hasattr(self,'packed16'):
                gate,up=torch.nn.functional.linear(l.post_attention_layernorm(x),mw).chunk(2,-1)
                x=x+l.mlp.down_proj(l.mlp.act_fn(gate)*up)
            else:x=x+l.mlp(l.post_attention_layernorm(x))
        if body:return net.norm(x[:,-1:])
        return self.target.lm_head(net.norm(x[:,-1:]))[0,0].argmax()
    def run(self,p,ids):
        self.ids.copy_(torch.tensor([ids],device=self.ids.device))
        g,y=self.gs[p]
        g.replay()
        return y

def make_engine(context,variant):
    return Engine(context,SELECTED[variant])

import triton
import triton.language as tl

@triton.jit
def _attn11(Q,K,V,L,O,W:tl.constexpr):
    h=tl.program_id(0)
    row=h//12
    d=tl.arange(0,128)
    q=tl.load(Q+h*128+d).to(tl.float32)
    l=tl.load(L+row)
    m=tl.full((),-float("inf"),tl.float32)
    z=tl.full((),0.,tl.float32)
    acc=tl.zeros([128],tl.float32)
    for i in range(0,W,32):
        t=i+tl.arange(0,32)
        idx=((h//6)*832+t[:,None])*128+d[None,:]
        k=tl.load(K+idx).to(tl.float32)
        a=tl.sum(q[None,:]*k,1)*0.08838834764831845
        a=tl.where(t<=l,a,-float("inf"))
        n=tl.maximum(m,tl.max(a,0))
        f=tl.exp(m-n)
        p=tl.exp(a-n)
        z=z*f+tl.sum(p,0)
        acc=acc*f+tl.sum(p[:,None]*tl.load(V+idx).to(tl.float32),0)
        m=n
    tl.store(O+h*128+d,acc/z)

def attention11(q,k,v,pos,w):
    q=q.contiguous()
    y=torch.empty_like(q)
    _attn11[(q.shape[0]*12,)](q,k,v,pos,y,w,num_warps=4)
    return y

class Stage11(Stage10):
    def __init__(self,context,policy):
        _,mode,rule,order=policy.split('/')
        super().__init__(context,'g/'+mode+'/tile/'+order)
        self.rule=rule
        self.policy=policy
        self.bound=0
        self.handoff=[]
        self.history=[]
        self.maxdefer=0
    def rank(self,r):
        if self.order=='urgency':
            n=len(r.prompt_ids)
            k=n-n%128
            while k and tuple(r.prompt_ids[:k]) not in self.cache:k-=128
            return r.arrival_ms + 26*math.ceil((n-k)/128) + 2*r.output_tokens
        if self.order in ('soon16','due16'):
            if self.order=='due16':return r.arrival_ms
            age=self.tick-r.join
            if age>=16:return -1e6-age
            def pre(a):
                n=len(a.prompt_ids)
                p=n if n%128==0 else 0
                while p and tuple(a.prompt_ids[:p]) not in self.cache:p-=128
                return 3+26*math.ceil((n-p)/128)
            now=max([a.arrival_ms for a in self.wait+self.active]+[r.arrival_ms])
            left=[a.output_tokens-a.out for a in self.active]
            def score(a):
                delay=pre(a)
                rounds=min(left+[a.output_tokens])
                nxt=delay+rounds*20
                late=max([now+delay-a.arrival_ms-900]+[now+nxt+pre(b)-b.arrival_ms-900 for b in self.wait if b is not a])
                return late+delay*.25+2*a.output_tokens-30*age
            return score(r)
        if self.order=='cost':
            age=self.tick-r.join
            if age>=12:return -10000-age
            pos=len(r.prompt_ids)
            if pos%128==0:
                while pos and tuple(r.prompt_ids[:pos]) not in self.cache:pos-=128
            else:pos=0
            return 30*math.ceil((len(r.prompt_ids)-pos)/128)+r.output_tokens*2-18*age
        if self.order=='fair':
            age=self.tick-r.join
            if age>=8:return -10000-age
            return (0 if tuple(r.prompt_ids) in self.cache else len(r.prompt_ids))+r.output_tokens*12-age*96
        if self.order!='release':return super().rank(r)
        age=self.tick-r.join
        return len(r.prompt_ids)+r.output_tokens*18-age*70 if age<20 else -20000-age
    @torch.inference_mode()
    def step(self,arrivals,emit):
        self.tick+=1
        if not hasattr(self,'varied'):
            self.varied=set()
        self.varied.update(a['output_tokens'] for a in arrivals)
        if 'hybrid18' in self.style and any(len(a['prompt_ids'])%128 for a in arrivals):
            self.style=self.style.replace('small','').replace('block18','').replace('batch18','')
            self.g.style=self.style
            self.rule=self.rule.replace('small','').replace('block18','').replace('batch18','')
        for a in arrivals:self.wait.append(SimpleNamespace(**a,out=0,kv=None,pos=0,join=self.tick))
        while self.wait and len(self.active)<self.size:
            r=min(self.wait,key=self.rank)
            self.wait.remove(r)
            r.slot=min(set(range(self.size))-{a.slot for a in self.active})
            self.active.append(r)
            self.events.append((r.request_id,'admit',time.perf_counter()))
        def commit(r,t):
            if not hasattr(r,'history18'):r.history18=[]
            r.history18.append(t)
            emit(r.request_id,t)
            r.sent=time.perf_counter()
            r.last=t
            r.out+=1
            if r.out==r.output_tokens:self.active.remove(r)
        todo=[r for r in self.active if not r.out]
        live=[r for r in self.active if r.out]
        exp=self.rule.startswith('joint13')
        test=exp or self.rule.startswith('joint12')
        if test:
            _,capstr,style,_,_=self.rule.split('_')
            if exp:
                if 'fifo' not in style:
                    todo.sort(key=lambda a:(len(a.prompt_ids)-a.pos-80*(self.tick-a.join)))
                if 'hit' in style:
                    todo.sort(key=lambda a:0 if tuple(a.prompt_ids) in self.cache else 1)
            if style in ('age','guard','drive','reuse','waveage'):
                todo.sort(key=lambda a:len(a.prompt_ids)-a.pos-80*(self.tick-a.join))
        if exp and ('smart' in style or self.order=='cost'):
            todo.sort(key=lambda r: self.rank(r))
        if exp and 'front17' in style and todo:
            if not live and len({a.output_tokens for a in todo})>1:
                todo.sort(key=lambda a:(-a.output_tokens,-len(a.prompt_ids)))
            elif live:
                todo.sort(key=lambda a:(a.join,-a.output_tokens))
        group=self.rule.startswith('joint')
        first=todo[0] if todo else None
        if first and 'batch18' in self.style and not live and len(todo)>1 and all(0<len(a.prompt_ids)<=256 and not a.pos for a in todo) and max(len(a.prompt_ids) for a in todo)<=4*min(len(a.prompt_ids) for a in todo) and all(a.slot==i for i,a in enumerate(todo)) and len({len(a.prompt_ids) for a in todo})>1:
            for a in todo:self.events.append((a.request_id,'prefill',time.perf_counter()))
            answers=self.group_direct(todo)
            for a,y in zip(todo,answers):
                a.pos=len(a.prompt_ids)
                commit(a,y)
            return
        if first and (not self.isolate or len(first.prompt_ids)%128==0) and group and (not test or style!="solo") and not live and first.pos==0 and len(first.prompt_ids)<=128:
            batch=[r for r in todo if not r.pos and len(r.prompt_ids)==len(first.prompt_ids)]
            if len(batch)>1:
                for r in batch:self.events.append((r.request_id,'prefill',time.perf_counter()))
                if exp and 'direct' in style and all(r.slot==i for i,r in enumerate(batch)):
                    ans=self.group_direct(batch)
                    for r,t in zip(batch,ans):
                        commit(r,t)
                        r.pos=len(r.prompt_ids)
                    return
                o=self.net(input_ids=torch.tensor([r.prompt_ids for r in batch],device=self.dev),use_cache=True,logits_to_keep=1)
                y=o.logits[:,0].argmax(-1).tolist()
                for r,t in zip(batch,y):commit(r,t)
                if test and (style.startswith('wave') or (exp and 'stack' in style)) and all(r.slot==i for i,r in enumerate(batch)):
                    for dst,attr in ((self.g.k,'keys'),(self.g.v,'values')):
                        srcs=[getattr(layer,attr) for layer in o.past_key_values.layers]
                        n=srcs[0].shape[2]
                        if 'buf' in style:
                            if not hasattr(self,'scratch') or self.scratch.shape!=(28,len(batch),2,n,128):
                                self.scratch=torch.empty((28,len(batch),2,n,128),device=self.dev,dtype=srcs[0].dtype)
                            torch.stack(srcs,out=self.scratch)
                            dst[:,:len(batch),:,:n].copy_(self.scratch)
                        else:dst[:,:len(batch),:,:n].copy_(torch.stack(srcs))
                    for r in batch:r.pos=len(r.prompt_ids)
                    return
                if test:
                    for j,l in enumerate(o.past_key_values.layers):
                        for dst,src in ((self.g.k,l.keys),(self.g.v,l.values)):
                            if all(r.slot==i for i,r in enumerate(batch)):
                                dst[j,:len(batch),:,:src.shape[2]].copy_(src)
                            else:
                                for i,r in enumerate(batch):dst[j,r.slot,:,:src.shape[2]].copy_(src[i])
                    for r in batch:r.pos=len(r.prompt_ids)
                    return
                for i,r in enumerate(batch):
                    r.pos=len(r.prompt_ids)
                    if r.out<r.output_tokens:
                        for j,l in enumerate(o.past_key_values.layers):
                            self.g.k[j,r.slot,:,:r.pos].copy_(l.keys[i])
                            self.g.v[j,r.slot,:,:r.pos].copy_(l.values[i])
                return
        if test and style in ('drive','reuse') and todo and live and min(a.output_tokens for a in live)>=max(a.output_tokens for a in todo) and all(a.output_tokens==live[0].output_tokens for a in todo+live) and min(a.output_tokens-a.out for a in live)>1 and len(live)>=4:
            live=[]
        if exp and 'hit' in style and todo and not todo[0].pos and tuple(todo[0].prompt_ids) in self.cache:
            live=[]
        if exp and 'wave14' in style and todo and live and not first.pos and min(a.output_tokens-a.out for a in live)>2 and all(a.output_tokens==first.output_tokens for a in live) and self.tick-first.join<10:
            live=[]
        if live:
            start=time.perf_counter()
            groups={}
            for rr in live:
                if self.isolate and len(rr.prompt_ids)%128 and len(rr.prompt_ids)>self.limit17:
                    commit(rr,self.advance(rr,[rr.last]))
                    continue
                w=next(v for v in (192,320,576,832) if len(rr.prompt_ids)+rr.out-1<v) if 'grouped' in self.style else 0
                groups.setdefault(w,[]).append(rr)
            for batch in groups.values():
                self.g.tick16=self.tick==2
                y=self.g.run(batch)
                def risk(r):
                    n=len(r.prompt_ids)
                    return n%128!=0 or (n>=384 and (r.out==1 or len(self.varied)>1))
                if any(risk(r) for r in batch):
                    top=self.g.results[self.g.last_width].topk(2,dim=-1).values
                    margins=(top[:,0]-top[:,1]).tolist()
                    for r in batch:
                        if risk(r) and margins[r.slot]<=0.03125:
                            r.kv=None
                            for j in range(0,len(r.prompt_ids),128):
                                self.advance(r,r.prompt_ids[j:j+128])
                            for token18 in r.history18:
                                y[r.slot]=self.advance(r,[token18])
                            self.g.load(r.slot,r.kv,len(r.prompt_ids)+r.out)
                            self.g.previous16=None
                            self.events.append((r.request_id,'verify-decode',time.perf_counter()))
                for r in batch:commit(r,y[r.slot])
                self.keys15.append([self.tick,self.g.last_width,[a.slot for a in batch]])
            self.history.append(1000*(time.perf_counter()-start))
            self.history=self.history[-24:]
        if 'refill18' in self.style:
            while self.wait and len(self.active)<self.size:
                a=min(self.wait,key=self.rank)
                self.wait.remove(a)
                a.slot=min(set(range(self.size))-{k.slot for k in self.active})
                self.active.append(a)
                self.events.append((a.request_id,'admit',time.perf_counter()))
                todo.append(a)
            if todo and 'urgent18' in self.style:
                todo.sort(key=lambda q:(q.arrival_ms+min(300,26*math.ceil((len(q.prompt_ids)-q.pos)/128))*(tuple(q.prompt_ids) not in self.cache)))
        if 'release15' in self.style and self.wait and len(self.active)<self.size:return
        if not todo:return
        r=todo[0]
        survivors=[a for a in live if a.out<a.output_tokens]
        if survivors and self.rule!='eager':
            budget=float(self.rule.split('_')[-1])
            cost=max(self.history)+max(20,self.bound)
            left=budget-1000*(time.perf_counter()-min(a.sent for a in survivors))
            remain=min(a.output_tokens-a.out for a in survivors)
            # Limit deferrals using arrived prompt work and estimated completion.
            backlog=sum(len(a.prompt_ids)-a.pos for a in todo+self.wait)
            long_work=len(r.prompt_ids)-r.pos>max(256,8*remain) and max(a.output_tokens for a in survivors)*max(self.history)>500
            if 'bulk' in self.rule:
                long_work=any(a.output_tokens>r.output_tokens and len(r.prompt_ids)>len(a.prompt_ids) for a in survivors)
            cap=64 if long_work else (0 if backlog>=256 else 3)
            if test:
                protective=long_work and len(survivors)>=2 and all(len(a.prompt_ids)<len(r.prompt_ids) and a.output_tokens>r.output_tokens for a in survivors)
                cap=64 if style in ('guard','drive','reuse','solo') and protective else (int(capstr) if long_work else 0)
            if test and style.startswith('wave'):
                aligned12=len({(a.output_tokens-a.out,len(a.prompt_ids)) for a in survivors})==1
                cap=64 if protective and aligned12 else 0
            if exp:
                together=len({(a.output_tokens-a.out,len(a.prompt_ids)) for a in survivors})==1
                cap=64 if protective and (together or 'loose' in style) else int(capstr)
                if self.tick-r.join>max(cap,1) and cap!=64:cap=0
            if exp and 'smart' in style:
                recent=self.history[-16:]
                d=sorted(recent)[math.ceil(.90*len(recent))-1]
                reserve=max(1.,max(recent)-d)
                elapsed=1000*(time.perf_counter()-min(a.sent for a in survivors))
                left=22-elapsed
                cost=d+reserve+max(self.bound,26.)
                cap=64 if protective and together else min(int(capstr),max(0,8-(self.tick-r.join)))
                if self.wait and not (protective and together):cap=0
            if exp and 'tail16' in style:
                recent=sorted(self.history[-16:])
                cost=recent[math.ceil(.95*len(recent))-1]+1+(3 if tuple(r.prompt_ids) in self.cache else 26*math.ceil(len(r.prompt_ids)/128))
                left=22-1000*(time.perf_counter()-min(a.sent for a in survivors))
                cap=64 if protective and together else min(2,max(0,4-(self.tick-r.join)))
            if exp and 'adapt' in style:
                recent=self.history[-12:]
                left=22-1000*(time.perf_counter()-min(a.sent for a in survivors))
                d=st.median(recent)
                reserve=max(0.25,max(recent)-d)
                cost=d+reserve+(0.3 if tuple(r.prompt_ids) in self.cache else max(self.bound,26))
                cap=64 if protective and together else (1 if not self.wait and self.tick-r.join<4 else 0)
            if exp and 'shield17' in style:
                left=18-1000*(time.perf_counter()-min(a.sent for a in survivors))
                cost=max(self.history[-8:])+1+(2 if tuple(r.prompt_ids) in self.cache else max(26,self.bound)*math.ceil((len(r.prompt_ids)-r.pos)/128))
                protect=max(a.output_tokens for a in survivors)>r.output_tokens
                if protect and len(survivors)>=2 and ('front17' not in style or all(a.join<r.join for a in survivors)):
                    cap=max(cap,min(64,max(a.output_tokens-a.out for a in survivors)+self.maxdefer))
            defer18=protect and (all(a.join<r.join for a in survivors) or 'cohort18' not in style)
            if 'last18' in style and (defer18 or (min(a.output_tokens-a.out for a in survivors)<=3 and len(survivors)<=2)):
                cap=64
                left=25-1000*(time.perf_counter()-min(a.sent for a in survivors))
                if 'strict18' in style:cost=1e6
            if cost>=left and self.maxdefer<cap:
                self.maxdefer+=1
                return
        self.maxdefer=0
        if not r.pos:self.events.append((r.request_id,'prefill',time.perf_counter()))
        start=time.perf_counter()
        tiled=len(r.prompt_ids)%128==0
        ids=r.prompt_ids[r.pos:r.pos+128]
        if exp and 'split' in style and not tiled:
            ids=r.prompt_ids[r.pos:r.pos+128]
        if exp and tiled and 'pause18' in style and len(r.prompt_ids)>128 and (r.pos or tuple(r.prompt_ids) not in self.cache):
            tiled=False
        elif exp and 'block18' in style and len(r.prompt_ids) in ((512,768) if 'hybrid18' in style else (256,512,768)) and not r.pos and not any(tuple(r.prompt_ids[:q]) in self.cache for q in range(128,len(r.prompt_ids)+1,128)):
            t=self.block18(r)
            ids=r.prompt_ids
        elif exp and tiled and 'wide' in style and len(r.prompt_ids)>128 and tuple(r.prompt_ids) not in self.cache:
            t=self.full(r)
            ids=r.prompt_ids
        elif tiled and 'reuse' in self.rule:
            t=self.tiles(r)
            ids=r.prompt_ids
        elif tiled and 'bulk' in self.rule and not r.pos and len(r.prompt_ids)>128:
            tiled=False
            ids=r.prompt_ids
        if tiled:
            if 'reuse' not in self.rule:
                token=self.pg.run(r.pos,ids)
                if r.pos+len(ids)==len(r.prompt_ids):t=int(token)
        elif exp and 'bulkodd' in style and not r.pos:
            t=None
            for i in range(0,len(r.prompt_ids),128):
                t=self.advance(r,r.prompt_ids[i:i+128])
            ids=r.prompt_ids
        else:t=self.advance(r,ids)
        r.pos+=len(ids)
        if r.pos==len(r.prompt_ids):
            commit(r,t)
            if r.out<r.output_tokens:
                if tiled:
                    for dst,src in [(self.g.k,self.pg.k),(self.g.v,self.pg.v)]:
                        dst[:,r.slot,:,:r.pos].copy_(src[:,0,:,:r.pos])
                elif not self.isolate or len(r.prompt_ids)<=self.limit17:self.g.load(r.slot,r.kv,r.pos)
                if tiled or not self.isolate:r.kv=None
            self.bound=max(self.bound*.95,1000*(time.perf_counter()-start))
def Engine(ctx,policy):
    return (Stage11 if policy.startswith('x/') else Stage10)(ctx,policy)


class Prefix11(Stage11):
    def __init__(self,context,policy):
        super().__init__(context,policy)
        self.cache={}
        self.style=self.rule.split('_')[2] if self.rule.startswith('joint13') else ''
        self.g.style=self.style
        self.isolate='safe15' in self.style
        self.limit17=384 if 'hybrid18' in self.style else 127 if 'short17' in self.style else (768 if 'all17' in self.style else 0)
        self.keys15=[]
        self.counts15=[0,0,0]
        if 'pack16' in self.style:
            if (self.net,'prefill16') not in _banks:
                pg=PrefillGraph(self.net)
                pg.packed16=self.g.weights
                _banks[self.net,'prefill16']=pg
            self.pg=_banks[self.net,'prefill16']
            self.pg.clear()
        self.split15='lazy' in self.style or 'segment' in self.style
        if self.split15 and not hasattr(self.pg,'bodies'):
            self.pg.bodies={}
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            for p in range(0,768,128):
                with torch.cuda.stream(stream):self.pg.block(p,True)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    hidden=self.pg.block(p,True)
                self.pg.bodies[p]=graph,hidden
            self.pg.clear()
        if 'graph18' in self.style and not hasattr(self.pg,'long18'):
            self.pg.long18={}
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            for w in [256,512,768]:
                with torch.cuda.stream(stream):
                    ids=torch.zeros((1,w),device=self.dev,dtype=torch.long)
                    self.body18(ids)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):hidden=self.body18(ids)
                self.pg.long18[w]=ids,graph,hidden
            self.pg.clear()
    def body18(self,ids):
        # One projection per layer. Keep independently causal attention on each reference tile.
        n=ids.shape[1]
        net=self.net.model
        device=self.dev
        x=net.embed_tokens(ids)
        pos=torch.arange(n,device=device)
        c,s=net.rotary_emb(x,pos[None])
        masks=[None]+[torch.zeros(128,q+128,device=device,dtype=x.dtype).masked_fill(pos[None,:q+128]>pos[q:q+128,None],float('-inf'))[None,None] for q in range(128,n,128)]
        for j,l in enumerate(net.layers):
            a=l.self_attn
            u=l.input_layernorm(x)
            def proj(f):return f(u).view(1,n,-1,128).transpose(1,2)
            q,k=apply_rotary_pos_emb(proj(a.q_proj),proj(a.k_proj),c,s)
            v=proj(a.v_proj)
            self.pg.k[j,:,:,:n].copy_(k)
            self.pg.v[j,:,:,:n].copy_(v)
            K,V=[t.repeat_interleave(6,1) for t in [k,v]]
            y=torch.cat([torch.nn.functional.scaled_dot_product_attention(q[:,:,p:p+128],K[:,:,:p+128],V[:,:,:p+128],attn_mask=masks[p//128],is_causal=p==0) for p in range(0,n,128)],2)
            x=x+a.o_proj(y.transpose(1,2).reshape(1,n,1536))
            x=x+l.mlp(l.post_attention_layernorm(x))
        return net.norm(x[:,127::128])
    def first18(self,r,h):
        z=self.net.lm_head(h)[0,0]
        top=z.topk(2).values
        # A small measured margin triggers the canonical reference before emitting.
        if float(top[0]-top[1])<=0.03125:
            cache=None
            for j in range(0,len(r.prompt_ids),128):
                out=self.net(input_ids=torch.tensor([r.prompt_ids[j:j+128]],device=self.dev),past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=out.past_key_values
            for j,l in enumerate(cache.layers):
                self.pg.k[j,:,:,:len(r.prompt_ids)].copy_(l.keys)
                self.pg.v[j,:,:,:len(r.prompt_ids)].copy_(l.values)
            self.events.append((r.request_id,'verify-first',time.perf_counter()))
            return int(out.logits[0,-1].argmax())
        return int(z.argmax())
    def block18(self,r):
        n=len(r.prompt_ids)
        ids=torch.tensor([r.prompt_ids],device=self.dev)
        if 'graph18' in self.style:
            buf,graph,out=self.pg.long18[n]
            buf.copy_(ids)
            graph.replay()
        else:out=self.body18(ids)
        chunks=[]
        for p in range(0,n,128):
            end=p+128
            chunks=chunks+[(p,end,self.pg.k[:,:,:,p:end].clone(),self.pg.v[:,:,:,p:end].clone())]
            h=out[:,p//128:p//128+1].clone()
            if len(self.cache)>=48:self.cache.pop(next(iter(self.cache)))
            self.cache[tuple(r.prompt_ids[:end])]=(chunks,h)
        return self.first18(r,h)
    def full(self,r):
        ids=r.prompt_ids
        y=self.net.model(input_ids=torch.tensor([ids],device=self.dev),use_cache=True)
        n=len(ids)
        for j,l in enumerate(y.past_key_values.layers):
            self.pg.k[j,:,:,:n].copy_(l.keys)
            self.pg.v[j,:,:,:n].copy_(l.values)
        for p in range(128,n+1,128):
            token=self.net.lm_head(y.last_hidden_state[:,p-1:p])[0,0].argmax()
            if len(self.cache)>=48:self.cache.pop(next(iter(self.cache)))
            self.cache[tuple(ids[:p])]=(self.pg.k[:,:,:,:p].clone(),self.pg.v[:,:,:,:p].clone(),token)
        return int(token)
    def group_direct(self,rs):
        lengths=[len(r.prompt_ids) for r in rs]
        n,b=max(lengths),len(rs)
        net=self.net.model
        x=net.embed_tokens(torch.tensor([r.prompt_ids+[0]*(n-len(r.prompt_ids)) for r in rs],device=self.dev))
        pos=torch.arange(n,device=self.dev)[None]
        c,s=net.rotary_emb(x,pos)
        for j,l in enumerate(net.layers):
            a=l.self_attn
            u=l.input_layernorm(x)
            def proj(f):return f(u).view(b,n,-1,128).transpose(1,2)
            q,k=apply_rotary_pos_emb(proj(a.q_proj),proj(a.k_proj),c,s)
            v=proj(a.v_proj)
            self.g.k[j,:b,:,:n].copy_(k)
            self.g.v[j,:b,:,:n].copy_(v)
            h=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(6,1),v.repeat_interleave(6,1),is_causal=n>1)
            x=x+a.o_proj(h.transpose(1,2).reshape(b,n,1536))
            x=x+l.mlp(l.post_attention_layernorm(x))
        if min(lengths)!=n:
            ids=torch.tensor(lengths,device=self.dev)-1
            h=x[torch.arange(b,device=self.dev),ids]
            return self.net.lm_head(net.norm(h)).argmax(-1).tolist()
        ans=self.net.lm_head(net.norm(x[:,-1:]))[:,0].argmax(-1)
        if 'link16' in self.style:
            self.g.previous16=([(r.slot,n) for r in rs],torch.nn.functional.pad(ans,(0,self.size-b)))
        return ans.tolist()
    def lazy15(self,r):
        ids=r.prompt_ids
        seg='segment' in self.style
        n=len(ids)
        p=n
        while p and tuple(ids[:p]) not in self.cache:p-=128
        if p:
            chunks,h=self.cache[tuple(ids[:p])]
            self.hits+=p//128
            for a,b,k,v in chunks:
                self.pg.k[:,:,:,a:b].copy_(k)
                self.pg.v[:,:,:,a:b].copy_(v)
        else:chunks=[]
        while p<n:
            self.pg.ids.copy_(torch.tensor([ids[p:p+128]],device=self.dev))
            graph,hidden=self.pg.bodies[p]
            graph.replay()
            a=p if seg else 0
            p+=128
            k=self.pg.k[:,:,:,a:p].clone()
            v=self.pg.v[:,:,:,a:p].clone()
            self.counts15[0]+=1
            self.counts15[2]+=k.numel()*4
            chunks=(chunks if seg else [])+[(a,p,k,v)]
            h=hidden.clone()
            if len(self.cache)>=48:self.cache.pop(next(iter(self.cache)))
            self.cache[tuple(ids[:p])]=(chunks,h)
        self.counts15[1]+=1
        return self.first18(r,h)
    def tiles(self,r):
        if self.split15:return self.lazy15(r)
        ids=r.prompt_ids
        prefix=tuple(ids)
        p=len(ids)
        while p and prefix[:p] not in self.cache:p-=128
        if p:
            k,v,token=self.cache[prefix[:p]]
            self.hits+=p//128
            self.pg.k[:,:,:,:p].copy_(k)
            self.pg.v[:,:,:,:p].copy_(v)
        while p<len(ids):
            self.counts15[0]+=1
            self.counts15[1]+=1
            self.counts15[2]+=(p+128)*28672
            token=self.pg.run(p,ids[p:p+128])
            p+=128
            if len(self.cache)>=48:self.cache.pop(next(iter(self.cache)))
            self.cache[prefix[:p]]=(self.pg.k[:,:,:,:p].clone(),self.pg.v[:,:,:,:p].clone(),token.clone())
        return int(token)

OriginalEngine=Engine
def Engine(ctx,policy):
    return Prefix11(ctx,policy) if 'reuse' in policy else OriginalEngine(ctx,policy)


@triton.jit
def _rms12(X,W,Y,EPS:tl.constexpr):
    i=tl.arange(0,2048)
    a=tl.program_id(0)*1536+i
    x=tl.load(X+a,i<1536,0.).to(tl.float32)
    v=tl.sum(x*x,0)/1536.
    y=(x*tl.rsqrt(v+EPS)).to(tl.float16)
    tl.store(Y+a,y*tl.load(W+i,i<1536,0.),i<1536)
def rms12(x,layer):
    y=torch.empty_like(x)
    _rms12[(x.numel()//1536,)](x,layer.weight,y,layer.variance_epsilon,num_warps=4)
    return y


SELECTED={'optimized': 'x/scale18/joint13bulk_0_directhitsafe15segmentpinnedlink16all17shield17front17last18hybrid18cohort18smallrefill18block18graph18_reuse_16/age', 'ablation': 'x/scale18/joint13bulk_0_directsafe15segmentpinnedlink16all17shield17front17last18hybrid18cohort18smallrefill18block18graph18_reuse_16/age'}
