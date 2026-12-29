"""Audit raw Stage 9 practice results and independently compute competition metrics."""
from pathlib import Path
from statistics import median
import json,math,sys,zipfile

def audit(data):
    env=data['environment']
    assert env['gpu'].endswith('T4') and env['torch']=='2.12.0+cu126'
    assert env['transformers']=='5.15.1' and env['target_revision']=='8faed761d45a263340a0528343f099c05c9a4323'
    summaries={}
    for w in ('burst','pressure'):
        output=({f'b{i}':24 for i in range(12)} if w=='burst' else
            {**{f's{i}':48 for i in range(4)},**{f'p{i}':16 for i in range(8)}})
        runs=data['workloads'][w]
        ref=runs['baseline']['trials'][0]['token_ids']
        summary=summaries[w]={}
        for v in ('baseline','optimized','ablation'):
            trials=runs[v]['trials']
            assert len(trials)==3
            row=[]
            for trial in trials:
                r,t,c=(trial[x] for x in ['scheduled_arrival_ms','token_ids','commit_ms'])
                assert set(output)==set(r)==set(t)==set(c)
                for i,n in output.items():
                    assert len(t[i])==len(c[i])==n and c[i]==sorted(c[i])
                    assert all(isinstance(u,int) and 0<=u<151936 for u in t[i])
                    assert all(math.isfinite(u) and u>=r[i] for u in c[i])
                if w=='pressure':
                    trigger=min(c[f's{i}'][3] for i in range(4))
                    assert all(r[f's{i}']==0 for i in range(4))
                    assert all(abs(r[f'p{i}']-trigger-d)<1e-6 for i,d in enumerate([0,0,40,40,100,100,160,160]))
                else:
                    assert [r[f'b{i}'] for i in range(12)]==[0]*4+[80]*3+[160]*3+[240]*2
                # Nearest rank p95 selects the max at n=12 and n=4.
                m=dict(ttft=max(c[i][0]-r[i] for i in output),makespan=max(a[-1] for a in c.values())-min(r.values()))
                if w=='pressure':m['itg']=max(b-a for i in range(4) for a,b in zip(c[f's{i}'],c[f's{i}'][1:]))
                for k,val in m.items():assert abs(val-trial[k])<1e-5
                assert trial['peak_allocated_mib']>0
                row.append(m)
            s=summary[v]={k:round(median(r[k] for r in row),3) for k in row[0]}
            s['exact_requests']=sum(t['token_ids'][i]==ref[i] for t in trials for i in output)
            s['median_peak_MiB']=round(median(t['peak_allocated_mib'] for t in trials),2)
            s['passes']=s['exact_requests']==36 and all(r['makespan']<=90000 for r in row) and all(s[k]<=1.25*summary['baseline'][k] for k in (['makespan','ttft'] if w=='pressure' else ['makespan']))
    return summaries

if __name__=='__main__':
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'results/practice.json')
    data=json.loads(zipfile.ZipFile(path).read('practice.json') if path.suffix=='.zip' else path.read_bytes())
    report=json.dumps(audit(data),indent=2)
    print(report)
    path.with_suffix('.audit.json').write_text(report)
