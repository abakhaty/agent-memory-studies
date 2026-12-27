def stats(label,rs):
   b=sum(r['base_exact'] for r in rs);t=sum(r['tuned_exact'] for r in rs)
   w=sum(r['tuned_exact'] and not r['base_exact'] for r in rs);l=b+w-t
   return dict(group=label,n=len(rs),base=b,tuned=t,wins=w,losses=l,change_pp=round(100*(t-b)/len(rs),2))
import numpy as np,json,re,csv,collections
from pathlib import Path
from decimal import Decimal,InvalidOperation
def read(name):
 return [json.loads(x) for x in open(name+'.jsonl')]
def table(rows,name):
 with open(name+'.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(s):
 s=s.strip().lower().strip(' `*_').removesuffix('.').strip().replace('−','-').replace('percentage points','pp').replace('percentage point','pp').replace('grams','g')
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 s=re.sub(r'\s+','',s).removeprefix('$')
 # Preserve required count fractions and time strings, allow equivalent currency formats.
 try:
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',s):return str(Decimal(s).normalize())
 except InvalidOperation:pass
 return s
def evaluate():
 rows=read('paired');assert len(rows)==500
 summaries=[stats('overall',rows),stats('closed',[r for r in rows if r['task']<40]),stats('other',[r for r in rows if r['task']>=40])]
 for name in sorted(set(r['domain'] for r in rows)):summaries.append(stats(name,[r for r in rows if r['domain']==name]))
 tasks=[stats(j,[r for r in rows if r['task']==j]) for j in range(50)]
 delta=np.array([r['change_pp'] for r in tasks])
 draws=np.random.default_rng(279).choice(delta,(20000,len(delta))).mean(1)
 table(summaries,'by_domain');table(tasks,'by_task')
 free=read('free');assert len(free)==90
 for r in free:
    assert rows[r['index']]['prompt']==r['prompt']
    for k in ('base','tuned'):
        ans=r[k];r[k+'_exact']=norm(r['answer'])==norm(ans['answer']) and not ans['at_cap']
 closed=[r for r in free if r['task']<40];assert len(closed)==80
 controls=read('controls');assert len(controls)==22
 scored=[r for r in controls if r['pattern']]
 for r in scored:
    for k in ['base','tuned']:r[k+'_exact']=bool(re.fullmatch(r['pattern'],r[k]['answer'].strip())) and not r[k]['at_cap']
 table([dict(task=r.get('task','control'),prompt=r['prompt'],reference=r.get('answer',r.get('pattern')),base=r['base']['answer'],adapted=r['tuned']['answer'],base_hit=r.get('base_exact') if r in closed+scored else '',adapted_hit=r.get('tuned_exact') if r in closed+scored else '',base_cut=r['base']['at_cap'],adapted_cut=r['tuned']['at_cap']) for r in free+controls],'responses')
 summary=dict(sequence=summaries[:3],cluster_resample_percentiles_pp=np.percentile(draws,[2.5,97.5]).tolist(),normalized_free=stats('closed_free',closed),control=stats('outside',scored))
 for name,rs in [('closed',closed),('other',[r for r in free if r['task']>=40]),('control',controls)]:
    summary[name+'_generation']={k:dict(total_tokens=sum(r[k]['tokens'] for r in rs),truncated=sum(r[k]['at_cap'] for r in rs),empty=sum(not r[k]['answer'].strip() for r in rs)) for k in ['base','tuned']}
 Path('summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':evaluate()
