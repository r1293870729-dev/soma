from admission import compare_banks
from shared import c, op4, six, math
from acceptance import assess, choose
def decide(d,tx,u,hold,cal):
    assert u==tx.t+100 and len({a.steps for a in tx.arms.values()})==1
    rec=tx.record
    rank,_,a=compare_banks(d,tx.arms,u,hold,True)
    pick=choose(rank)
    rec['nominees']={'C':pick,'Cplus':pick}
    rec['seal']=c.digest([rank,rec['nominees']])
    final,losses,b=compare_banks(d,tx.arms,u,hold,False)
    assert rec['seal']==c.digest([rank,rec['nominees']])
    ids=tx.warm_ids+a+b
    assert len(set(ids))==len(ids)==1280
    assert set(rank)==set(final)==set(rec['candidates'])
    cfg=c.C
    dim=math.prod(cfg['datasets'][d.ds]['shape'])
    for k,x in rec['candidates'].items():
        y=final[k]
        z=six.rule(y['repr'],dict(gain=y['J']['delta'],se=y['J']['se']),x['cost'])
        h=assess(rank[k],y,x['cost'],losses['null'],losses[k],dim,cfg['model']['sigma'])
        assert h['C']==z['passes']
        x.update(nomination=rank[k],confirm=y,legacy=z,assessment=h)
    rec.update(confirmed_at=u,bank_ids=c.digest(ids),losses=losses,updates=len(tx.arms)*120,
               decision={g:pick if pick and rec['candidates'][pick]['assessment'][g]else 'null'
                         for g in ('C','Cplus')})
    for k,tr in tx.arms.items():
        m,o=tr.snapshot();op4.registry(m,o)
        if k!='null':assert op4.length(m)['L']==rec['candidates'][k]['after']['L']
    return rec
