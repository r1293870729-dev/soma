"""Replay the locked policies, sharing only an exact common prefix of identical updates."""
from runtime import *
import copy,traceback

def run(c,lock,tmp):
 import engine as e
 from streams import init,step,make_obs
 from run9 import duel
 from design import DEVICE,Train,torch
 from common import digest,checkpoint
 from model import SOMA
 f=group_id(c);out=ROOT/'raw'/f;out.mkdir(exist_ok=True,parents=True)
 assert DEVICE==('cpu'if c['dataset']=='controlled'else'mps')
 if DEVICE=='mps':assert torch.backends.mps.is_available()
 d=prepare(c,tmp);refs={};events={};jobs={};checks={};start=time.monotonic()
 for a in arms:
  meta=c['arms'][a];path=PARENT/meta['path'];x=read(path)
  assert sha(path)==meta['trajectory_sha256']and x['model']==meta['model'] and x['sha']==sha(path.with_suffix('.pt'))
  assert x['device']==DEVICE and x['seed']==c['seed']and x['family']==c['source']and len(x['rows'])==3000
  assert len(x['edits'])==int(meta['N']) and int(meta['accepted'])==sum(t['grow']for t in x['edits'])
  refs[a]=x;events[a]={z['t']:z for z in x['edits']}
  assert len(events[a])==int(meta['N'])
  for j,b in enumerate(c['edges']):
   for k in grid:
    assert 0<b-1+k<=3000
    jobs[b-1+k]=(j+2,k)
  checks[a]={}
 assert len(jobs)==2*len(grid)
 assert len({refs[a]['order']for a in arms})==1
 m,o=init(d);tr=Train(m,o);ob=make_obs(d)
 assert all(digest(m.pack())==refs[a]['init']for a in arms)
 req=len(events[arms[0]])
 for a in arms[1:]:assert list(events[a])==e.sched(req,a,d.seed,d.fam)
 final={};stored={};ops=0;duels=0;branches={}
 def pulse(pos,group):
  save(out/'progress.json',dict(lock=lock,t=pos,arms=group,elapsed=round(time.monotonic()-start,3),ops=ops,terminal=len(final)))
 def capture(pos,group,trainer):
  if pos not in jobs:return
  stage,k=jobs[pos]
  pack=trainer.m.pack()
  h=digest(pack)
  filename=f't{pos}_{h}.pt';p=out/filename
  if h not in stored:
   checkpoint(p,pack);stored[h]=dict(file=filename,sha=sha(p),stage=stage,k=k,t=pos,dim=len(trainer.m.cids)+4)
  assert stored[h]['t']==pos
  for a in group:
   assert str(pos)not in checks[a]
   checks[a][str(pos)]=h
 def branch(assigned,t0,state,observer,rows):
  nonlocal ops,duels
  active=assigned[:]
  for t in range(t0,3001):
   value=step(d,state,observer,t);rows.append(value);ops+=1
   for a in active:
    if value!=refs[a]['rows'][t-1]:
     raise AssertionError((f,t,a,'step mismatch',[(k,value[k],refs[a]['rows'][t-1][k])for k in value if value[k]!=refs[a]['rows'][t-1][k]]))
   if t%250==0:pulse(t,active)
   ask=[a for a in active if t in events[a]]
   if ask:
    others=[a for a in active if a not in ask]
    slot=1+sum(z<t for z in events[ask[0]])
    new,hold,ev=duel(d,state,t,slot);duels+=1
    keep=e.ratio(ev)>spec['policy']['lambda']
    for a in ask:
     z=events[a][t]
     assert bool(z['grow'])==keep and e.clean(ev)==e.clean(z),(f,a,t,'branch differs')
    nextstate=new if keep else hold
    log('request',f,ask,t,round(ev['net_before_penalty'],7),keep)
    del new,hold
    if others:
     otherob=make_obs(d);otherob.load(copy.deepcopy(observer.pack()));otherob.clear_window()
     capture(t,ask,nextstate)
     branch(ask,t+1,nextstate,otherob,rows[:])
     active=others
     del otherob,nextstate
    else:
     state=nextstate;observer.clear_window()
   capture(t,active,state)
  model=digest(state.m.pack())
  for a in active:
   assert model==refs[a]['model']and state.steps==refs[a]['steps'],(f,a,'terminal mismatch')
   assert digest([v['order'] for v in rows])==refs[a]['order']
   assert len(checks[a])==len(jobs)
   if a=='ema_R':
    actual=e.decisions(rows,'up',100)
    assert [x[0]for x in actual]==list(events[a])
    assert all(v[1]+100==v[0]and v[2]=='rise'for v in actual)
   final[a]=model
   log('terminal',f,a,model[:12])
 branch(arms[:],1,tr,ob,[])
 assert set(final)==set(arms) and len(set(final.values()))==3
 assert set(stored)=={h for a in arms for h in checks[a].values()}
 for a in arms:
  for t,h in checks[a].items():
   assert stored[h]['dim']==8+sum(int(q['grow'])for k,q in events[a].items()if k<=int(t))
 rec={a:[dict(at=t,accepted=bool(y['grow'])) for t,y in events[a].items()]for a in arms}
 pulse(3000,[])
 save(out/'done.json',dict(lock=lock,case=f,terminal=final,checkpoints=checks,store=stored,actions=rec,replay_steps=ops,duels=duels,elapsed=time.monotonic()-start))
 log('READY',f,len(stored),ops,round(time.monotonic()-start))
def unit(key):
 lock=register()
 case=next(c for c in plan()['cases']if group_id(c)==key)
 folder=ROOT/'raw'/key
 if ready(folder/'done.json',lock):return
 with tempfile.TemporaryDirectory(dir=ROOT/'temp')as path:run(case,lock,Path(path))
if __name__=='__main__':unit(sys.argv[1])
