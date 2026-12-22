"""Additional checks of chained operations. Only reads a calibration snapshot. No new training."""
from operators4 import *
from inspection import source_state
def test(f):
    d=Source(f,P['cover']);m,o,info=source_state(d,1200);before=digest((m.pack(),o.pack()))
    path=[dict(op='split',index=0,id='0'),dict(op='split',index=2,id='2'),
          dict(op='merge',id='0.2',left=0,right=2,weights=[2.,3.]),
          dict(op='prune',index=1,id='1'),dict(op='grow',id='4'),
          dict(op='prune',index=2,id='3'),dict(op='grow',id='5')]
    path_checks=[];prev=m;opt=o
    for t,req in enumerate(path,1):
        op=req['op'];K,D=prev.B.shape
        if op=='grow':
            req=dict(req,new_B_column=torch.zeros(K),direction=torch.linspace(-.004,.004,prev.input_proj.out_features))
        tmp=digest([prev.pack(),opt.pack()])
        a,b,tbl=child(prev,opt,req,d.name,t+1200)
        assert digest([prev.pack(),opt.pack()])==tmp and b.updates==o.updates
        assert a.next_nid>=prev.next_nid and a.next_cid>=prev.next_cid
        # Independently rederive the neighbour sets using IDs, rather than indices.
        new_id=prev.next_nid;edges={tuple(sorted((prev.nids[i],prev.nids[j])))for i in range(K)for j in range(i)if prev.A[i,j]}
        if op=='split':edges.add((int(req['id']),new_id))
        if op=='merge':
            first,last=map(int,req['id'].split('.'))
            replace=lambda n:first if n==last else n
            edges={tuple(sorted([replace(k),replace(j)]))for k,j in edges if replace(k)!=replace(j)}
        assert edges==set(tuple(sorted(s))for s in length(a)['edges'])
        # Verify per-coordinate random numbers for *future* minibatches, including all private axes.
        left=noise(prev,d.name,'online',1265,17);right=noise(a,d.name,'online',1265,17)
        assert torch.equal(left[:,-4:],right[:,-4:])
        for key in set(a.cids)&set(prev.cids):assert torch.equal(left[:,prev.cids.index(key)],right[:,a.cids.index(key)])
        for key,v in prev.named_parameters():
            if key.startswith(('encoder.','decoder.','mu_r.','lv_r.')) or key=='input_proj.bias':
                assert torch.equal(v,dict(a.named_parameters())[key])
                for slot in opt.s[key]:assert torch.equal(opt.s[key][slot],b.s[key][slot])
        if op in ('prune','grow'):
            for cid in a.cids:
                i=a.cids.index(cid)
                if cid in prev.cids:
                    j=prev.cids.index(cid)
                    assert torch.allclose(prev.B[:,j],a.B[:,i],atol=1e-6)
                    for k in ['m','v','age']:assert torch.equal(b.s['B'][k][:,i],opt.s['B'][k][:,j])
                    for k in ['mu_c.weight','mu_c.bias','lv_c.weight','lv_c.bias']:
                        assert torch.equal(dict(prev.named_parameters())[k][j],dict(a.named_parameters())[k][i])
                else:
                    assert cid==prev.next_cid and not a.B[:,i].any()
                    assert not a.mu_c.weight[i].any() and not a.mu_c.bias[i].any()
                    assert not a.lv_c.weight[i].any()and abs(float(a.lv_c.bias[i].detach())-math.log(.1**2))<1.e-5
                    for k in ['mu_c.weight','mu_c.bias','lv_c.weight','lv_c.bias']:
                        for z in b.s[k].values():assert not z[i].any()
            def columns(m):
                D=len(m.cids)
                return {**{('r',i):D+i for i in range(4)},**{(role,c):pos+x for role,pos in [('c',0),('self',D+4),('neighbour',2*D+4)]for x,c in enumerate(m.cids)}}
            for key,i in columns(a).items():
                if key in columns(prev):
                    j=columns(prev)[key]
                    assert torch.equal(prev.input_proj.weight[:,j],a.input_proj.weight[:,i])
                    for slot in opt.s['input_proj.weight']:assert torch.equal(opt.s['input_proj.weight'][slot][:,j],b.s['input_proj.weight'][slot][:,i])
                elif key[0]=='c':assert torch.equal(a.input_proj.weight[:,i],req['direction'])
                else:assert not a.input_proj.weight[:,i].any()
        else:
            u=opt.history['usage'].clone();M=torch.eye(K)
            if op=='split':
                j=req['index'];u[j]/=2;u=torch.cat([u,u[j:j+1]]);M=torch.cat([M,M[j:j+1]])
            else:
                j=req['left'];k=req['right']
                u[j]+=u[k];u=torch.cat([u[:k],u[k+1:]])
                M[j]=.4*M[j]+.6*M[k];M=torch.cat([M[:k],M[k+1:]])
            assert torch.allclose(u,b.history['usage'])
            H=M-M.mean(0)
            expected=H@opt.s['B']['m']
            if op=='split':expected[-1]=0
            assert torch.allclose(expected,b.s['B']['m'],atol=1e-7)
            for i,row in enumerate(H):
                if (row.abs()>1e-8).sum()>=2:
                    assert not b.s['B']['age'][i].any() and not b.s['B']['v'][i].any()
        path_checks.append(dict(op=op,nodes=a.nids,coords=a.cids,edges=sorted(edges),common_noise=True,slot_mapping=True))
        prev,opt=a,b
    assert prev.cids==[0,2,4,5]and prev.nids==[0,1,3]
    assert digest((m.pack(),o.pack()))==before
    assert sha(d.folder/'scratch/1200.pt')==info['file_hash']
    return dict(source=f,steps=path_checks,original=before)
if __name__=='__main__':
    rows=[]
    for f in P['families']:
        rows.append(test(f));print('passed',f,flush=True)
    save(ROOT/'tests/composition.json',dict(sha=sha(ROOT/'test_composition5.py'),trials=rows))
