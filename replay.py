"""Regenerate the three-way public replay on a single hosted T4."""
from pathlib import Path
import json, torch, transformers, torchvision, triton, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from submission import Engine, SELECTED, make_engine, SimpleNamespace, time
import statistics as st



root=Path('results')
root.mkdir(exist_ok=True)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('T4')
assert torch.version.cuda=="12.6" and torchvision.__version__=="0.27.0+cu126" and triton.__version__=="3.7.0"
assert torch.__version__=='2.12.0+cu126' and transformers.__version__=='5.15.1'
device='cuda'
rev="8faed761d45a263340a0528343f099c05c9a4323"
target="Qwen/Qwen2.5-1.5B"
tokenizer=AutoTokenizer.from_pretrained(target,revision=rev)
spec=json.loads(Path("public-workloads.json").read_text())
def prepare(row):
    i=row["topic"]
    records=spec["records"]
    prompt=spec["common"]+"\n".join(records[i:]+records[:i])+"\nNext entry:"
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    length=row["prompt_tokens"]
    return dict(request_id=row["request_id"],arrival_ms=row["arrival_ms"],
                prompt_ids=(ids*((length+len(ids)-1)//len(ids)))[:length],
                steady=row.get("steady",False),output_tokens=row["output_tokens"])
public_inputs={name:list(map(prepare,spec[name])) for name in ("burst","pressure")}
model=AutoModelForCausalLM.from_pretrained(target,revision=rev,dtype=torch.float16,attn_implementation='sdpa').to(device).eval()
environment=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,target_revision=rev,triton=triton.__version__,torchvision=torchvision.__version__)
torch.set_grad_enabled(False)
@torch.inference_mode()
def forward(ids,cache=None,use=True):
    out=model(input_ids=torch.tensor([ids],device=device),past_key_values=cache,use_cache=use,logits_to_keep=1)
    return out.logits[0,-1].float().cpu(),out.past_key_values
@torch.inference_mode()
def generate(ids,chunk=128,n=48):
    cache=None
    for j in range(0,len(ids),chunk):
        logits,cache=forward(ids[j:j+chunk],cache)
    tokens,margins=[],[]
    for j in range(n):
        token=logits.argmax().item()
        tokens.append(token)
        top=logits.topk(2).values
        margins.append(float(top[0]-top[1]))
        if j+1<n: logits,cache=forward([token],cache)
    return tokens,margins
def record(key,x):
    (root/(key+'.json')).write_text(json.dumps(x,indent=1))
    print(key,str(x)[:400],flush=True)
ctx=SimpleNamespace(target=model,device=device,max_active=8,eos_id=tokenizer.eos_token_id)
def replay(rows,policy,oracle=None):
    e=Engine(ctx,'baseline') if policy=='baseline' else (make_engine(ctx,policy) if policy in SELECTED else Engine(ctx,policy))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    arr={r['request_id']:r['arrival_ms'] for r in rows}
    steady={r['request_id'] for r in rows if r.get('steady')}
    held=set(arr)-steady if steady else set()
    pending=list(rows)
    tokens={k:[] for k in arr}
    times={k:[] for k in arr}
    start=time.perf_counter()
    now=lambda:(time.perf_counter()-start)*1000
    def emit(k,t):
        ms=now()
        counts[k]=counts.get(k,0)+1
        assert counts[k]<=8 and ms>=arr[k]
        times[k].append(ms)
        tokens[k].append(t)
        if k in steady and len(tokens[k])==4 and held:
            for i in held:arr[i]+=ms
            held.clear()
    steps=[]
    while pending or e.active or e.wait:
        ms=now()
        if ms>90000:raise TimeoutError(policy)
        due=sorted([r for r in pending if r['request_id'] not in held and arr[r['request_id']]<=ms],key=lambda r:arr[r['request_id']])
        for r in due:pending.remove(r)
        if not (due or e.active or e.wait):
            time.sleep(max(0,min(arr[r['request_id']] for r in pending if r['request_id'] not in held)-ms)/1000)
            continue
        counts={}
        before=now()
        e.step([dict(request_id=r['request_id'],arrival_ms=arr[r['request_id']],prompt_ids=r['prompt_ids'],output_tokens=r['output_tokens']) for r in due],emit)
        steps.append([before,now(),[r['request_id'] for r in due],[(r.request_id,r.pos,r.out,r.slot if hasattr(r,'slot') else -1) for r in e.active],len(e.wait),e.hits])
        assert len(e.active)<=8
    assert all(len(tokens[r['request_id']])==r['output_tokens'] for r in rows)
    p95=lambda x:sorted(x)[math.ceil(.95*len(x))-1]
    return dict(widths=getattr(e,"keys15",[]),profile=getattr(e,"counts15",[]),steps=steps,token_ids=tokens,scheduled_arrival_ms=arr,commit_ms=times,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,exact=tokens==oracle if oracle else None,ttft=p95([times[k][0]-arr[k] for k in arr]),itg=p95([max(y-x for x,y in zip(times[k],times[k][1:])) for k in steady]) if steady else None,makespan=max(t[-1] for t in times.values())-min(arr.values()),events=[(k,s,1000*(t-start)) for k,s,t in e.events],hits=e.hits)
def oracle9(rows):return {r['request_id']:generate(r['prompt_ids'],128,r['output_tokens'])[0] for r in rows}
def brief(x):return {k:x[k] for k in ['ttft','itg','makespan','exact','hits']}
burst,pressure=public_inputs['burst'],public_inputs['pressure']
bo=None
po=None
warm=[dict(request_id=str(t),arrival_ms=0,prompt_ids=[t]*n,output_tokens=3) for t,n in [(17,32),(21,160)]]

def main():
    from audit9 import audit
    bo,po=oracle9(burst),oracle9(pressure)
    practice=dict(environment=environment,policies=SELECTED,workloads={})
    for name,rows,ref in [('burst',burst,bo),('pressure',pressure,po)]:
        modes=['baseline','optimized','ablation']
        for mode in modes:replay(warm,mode)
        runs=practice['workloads'][name]={mode:dict(trials=[]) for mode in modes}
        for j in range(3):
            for mode in modes[j:]+modes[:j]:
                t=replay(rows,mode,ref)
                runs[mode]['trials'].append(t)
                print(name,j,mode,brief(t),flush=True)
                (root/'practice.json').write_text(json.dumps(practice))
    result=audit(practice)
    print(json.dumps(result,indent=2))
    assert all(t['exact'] for w in practice['workloads'].values() for d in w.values() for t in d['trials'])
    assert all(w['optimized']['passes'] for w in result.values())
if __name__=='__main__':main()
