"""C and G share all inputs and one confirmation test. No outcome labels."""
from admission import compare_banks,policy
from shared import c,op4
def screen(p):
    valid=[k for k,g in p.items()if g['J']['delta']+g['J']['se']>=0]
    return max(valid,key=lambda k:p[k]['repr']['delta']-p[k]['repr']['se'],default=None)

def decide(d,tx,u,hold,cal):
    assert u==tx.t+100 and len({a.steps for a in tx.arms.values()})==1
    r=tx.record
    rank,_,a=compare_banks(d,tx.arms,u,hold,True)
    first,shadow,_=policy(rank,None,cal,r)
    noms={'C':first,'G':screen(rank),'D':shadow}
    r['nominees']=noms
    r['seal']=c.digest([rank,noms])
    final,losses,b=compare_banks(d,tx.arms,u,hold,False)
    ids=tx.warm_ids+a+b
    assert len(set(ids))==len(ids)==1280
    prev=policy(rank,final,cal,r)
    assert r['seal']==c.digest([rank,noms])
    pred={k:op if op and r['candidates'][op]['legacy']['passes']else 'null'
          for k,op in noms.items()if k!='D'}
    assert prev['legacy']==pred['C']
    r.update(confirmed_at=u,bank_ids=c.digest(ids),losses=losses,updates=len(tx.arms)*120,
             decision=pred,shadow_D=prev['revised'],preview_J={k:v['J']['delta']+v['J']['se']for k,v in rank.items()})
    for k,tr in tx.arms.items():
        m,o=tr.snapshot();op4.registry(m,o)
        if k!='null':assert op4.length(m)['L']==r['candidates'][k]['after']['L']
    return r
