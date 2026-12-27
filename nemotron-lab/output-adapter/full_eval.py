from generate_eval import *
if __name__=='__main__':
    # Extend the paired free check without scoring any prompt twice.
    pre=list(map(json.loads,open('free.jsonl')))
    assert len(pre)==90
    seen={r['index'] for r in pre}
    rows=[dict(index=i,**r) for i,r in enumerate(map(json.loads,open('test.jsonl'))) if r['task']<40 and i not in seen]
    assert len(rows)==320
    run(Engine(),rows,48,'additional.jsonl')
