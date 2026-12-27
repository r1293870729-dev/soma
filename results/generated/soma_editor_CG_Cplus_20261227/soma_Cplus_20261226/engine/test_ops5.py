"""Run on independently acquired S1 states, never on the timing outcomes."""
from operators4 import *
import traceback
def run(f):
    d=Source(f,P['cover']);d.dev='cpu'
    saved=fileload(d.folder/'scratch/1200.pt')
    obs=st.make_obs(d)
    tr=thaw(saved,'cpu');m,o=tr.snapshot();registry(m,o)
    x,ids=d.role('warm',1200,64)
    rng=torch.get_rng_state().clone()
    before=digest([m.pack(),o.pack()]);z,invalid=evidence(tr.m,x,obs.proj)
    assert not invalid and Counter(v['op']for v in z)==dict(split=2,merge=1,grow=1,prune=4)
    log=[];audit={};seq=[];replay=[]
    probe=x[:8]
    def pred(a):
        with torch.no_grad():
            c,_,r,_=a.encode(probe);return a.decode(c,r)[0]
    for q in z:
        a,b,mapping=child(m,o,q,d.name,1200)
        h=digest([a.pack(),b.pack()])
        replay.append(h)
        a2,b2,_=child(m,o,q,d.name,1200)
        assert h==digest([a2.pack(),b2.pack()])
        del a2,b2
        op=q['op'];seq.append((op,a.nids,a.cids))
        assert torch.equal(a.encoder[0].weight,m.encoder[0].weight)
        assert torch.allclose(b.history['usage'].sum(),o.history['usage'].sum(),atol=1e-6)
        if op in ('prune','grow'):
            assert a.nids==m.nids and torch.equal(a.A,m.A)
            tags=m.labels()['input_proj.weight'][1];new=a.labels()['input_proj.weight'][1]
            for i,key in enumerate(new):
                if key in tags:
                    j=tags.index(key)
                    assert torch.equal(a.input_proj.weight[:,i],m.input_proj.weight[:,j])
                    for u in ['m','v','age']:assert torch.equal(b.s['input_proj.weight'][u][:,i],o.s['input_proj.weight'][u][:,j])
                else:
                    assert all(torch.count_nonzero(v[:,i])==0 for v in b.s['input_proj.weight'].values())
            retained=[m.cids.index(i) for i in a.cids if i in m.cids]
            for n in ('mu_c.weight','mu_c.bias','lv_c.weight','lv_c.bias'):
                for j,i in enumerate(retained):
                    assert torch.equal(dict(a.named_parameters())[n][j],dict(m.named_parameters())[n][i])
                    assert all(torch.equal(b.s[n][s][j],o.s[n][s][i])for s in ('m','v','age'))
            cols={v:k for k,v in enumerate(a.cids)}
            src=retained+list(range(4,8));dst=list(range(len(retained)))+list(range(len(cols),len(cols)+4))
            assert torch.equal(b.history['mu'][dst],o.history['mu'][src])
            assert torch.equal(b.history['second'][dst][:,dst],o.history['second'][src][:,src])
            if op=='prune':assert int(q['id'])not in a.cids
            else:
                g0,_,_=child(m,o,q,d.name,1200,legacy=True)
                init=float((pred(a)-pred(m)).abs().max());assert init<2.e-5
                def pull(model):
                    model.zero_grad(set_to_none=True)
                    mc,_,mr,_=model.encode(probe)
                    (model.decode(mc,mr)[0]-probe).square().mean().backward()
                    return model.mu_c.weight.grad[-1].norm().item()
                audit=dict(max_decode_error=init,old_mu_rec_gradient=pull(g0),new_mu_rec_gradient=pull(a))
                print('gradient-test',f,audit,flush=True)
                # B is identical in the new coordinate. Softmax is shift invariant, but floating point
                # cancellation through responsibilities is not bitwise exact for K > 1.
                assert not g0.B[:,-1].any() and not g0.input_proj.weight[:,4].any()
                assert audit['new_mu_rec_gradient']>0
                assert audit['old_mu_rec_gradient']<=max(1e-10,64*torch.finfo(torch.float32).eps*audit['new_mu_rec_gradient'])
        else:
            i=q.get('index',0)
            assert a.cids==m.cids
            if op=='split':
                assert torch.nonzero(a.A[-1]).flatten().tolist()==[i]
                assert torch.allclose(b.history['usage'][[i,-1]],o.history['usage'][i].repeat(2)/2)
                assert all(not v[-1].any()for v in b.s['B'].values())
                L=torch.eye(2)[[0,1,i]];L-=L.mean(0)
                assert torch.allclose(b.s['B']['m'][:-1],(L@o.s['B']['m'])[:-1],atol=1e-6)
                assert not b.s['B']['v'].any()
            else:assert a.A.numel()==1 and not a.B.any()and not b.s['B']['m'].any()
        # Subsequent parameter-only step must be well-defined and leave parent untouched.
        nxt=Train(a,b,device='cpu');val=nxt.update(probe,d.name,1201);assert torch.isfinite(val).all()
        registry(*nxt.snapshot())
        assert digest([m.pack(),o.pack()])==before
        log.append(dict(op=op,id=q['id'],snapshot=h,after=state(nxt),mapping=mapping))
    # Non-trivial merge union, non-monotone coordinates, invalid registration, no reused IDs.
    sp=next(x for x in z if x['op']=='split' and x['index']==0)
    a,b,_=child(m,o,sp,d.name,1200)
    mg=dict(op='merge',left=0,right=2,id='0.2',weights=[1.,2.])
    c,e,_=child(a,b,mg,d.name,1201)
    raw=torch.stack([(a.B[0]+2*a.B[2])/3,a.B[1]])
    assert torch.allclose(c.B,raw-raw.mean(0),atol=1e-6)and torch.equal(c.A,m.A)
    c,e,_=child(c,e,dict(op='prune',index=1,id='1'),d.name,1202)
    ca,ea,_=child(c,e,dict(op='grow',id='4',new_B_column=torch.zeros(2),direction=torch.ones(c.input_proj.out_features)*.001),d.name,1203)
    assert ca.cids==[0,2,3,4]and ca.next_cid==5
    for q in (dict(op='prune',index=1,id='1'),dict(op='split',index=128,id='4')):
        try:guard(c,q)
        except ValueError:pass
        else:raise RuntimeError('invalid candidate passed')
    c.register_buffer('rogue_state',torch.zeros(1))
    try:registry(c,e)
    except ValueError:pass
    else:raise RuntimeError('unregistered axis')
    assert torch.equal(rng,torch.get_rng_state())
    return dict(family=f,initial=before,checks=log,measure=audit,signature=digest(replay))
if __name__=='__main__':
    for f in P['families']:
        p=ROOT/'tests'/(f+'.json')
        v=run(f)
        if p.exists():assert read(p)['signature']==v['signature']
        save(p,v);print('pass',f,v['measure'],flush=True)

