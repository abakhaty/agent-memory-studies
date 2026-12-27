from report import read,norm,table,Decimal,stats,Path,json,re,np
def content(s,j):
    # Secondary answer-only rubric. Never extract a number embedded inside a longer explanation.
    m=re.fullmatch(r'\$?\\frac\{(\d+)\}\{(\d+)\}\$?',s.strip())
    if j in (4,5,7) and m:return m[1]+'/'+m[2]
    s=norm(s)
    if j in (0,8,36,37,38,39):
        s=re.sub({0:'pp$',8:'pp$',36:'g$',37:'(tsp|teaspoons?)$',38:'(floz|fluidounces?)$',39:'g$'}[j],'',s)
    if j in (6,11,24,25,26,27):s=re.sub('^(model|fund|queue|route)(?=[ab]$)','',s)
    if j in (4,5,7,18,34,35):return s
    return norm(s)
def main():
    test=read('test')
    rs=sorted([r for r in read('free')+read('additional') if r['task']<40],key=lambda r:r['index'])
    assert len(rs)==len({r['index'] for r in rs})==400
    assert all(r['prompt']==test[r['index']]['prompt'] and r['answer']==test[r['index']]['answer'] for r in rs)
    out=[]
    for r in rs:
        out.append(dict(index=r['index'],domain=r['domain'],task=r['task'],prompt=r['prompt'],reference=r['answer']))
        for k in ['base','tuned']:
            s=r[k]['answer'];cut=r[k]['at_cap']
            r[k+'_exact']=not cut and norm(s)==norm(r['answer'])
            out[-1].update({k:s,k+'_norm':r[k+'_exact'],k+'_exact':not cut and content(s,r['task'])==content(r['answer'],r['task']),k+'_tokens':r[k]['tokens'],k+'_cut':cut})
    table(out,'all_closed')
    results=[stats('normalized',rs),stats('content',out)]
    for d in sorted({r['domain'] for r in rs}):results.append(stats(d,[r for r in out if r['domain']==d]))
    table(results,'closed_by_domain')
    items=[stats(j,[r for r in out if r['task']==j]) for j in range(40)]
    table(items,'closed_by_task')
    delta=np.array([r['change_pp'] for r in items])
    draws=np.random.default_rng(297).choice(delta,(20000,len(delta))).mean(1)
    meta=dict(content_interval_pp=np.percentile(draws,[2.5,97.5]).tolist(),same=sum(x['base']==x['tuned'] for x in out),**{k:dict(tokens=sum(x[k+'_tokens'] for x in out),truncated=sum(x[k+'_cut'] for x in out)) for k in ['base','tuned']})
    Path('extended_summary.json').write_text(json.dumps(meta,indent=2));print(results,meta)
if __name__=='__main__':main()
