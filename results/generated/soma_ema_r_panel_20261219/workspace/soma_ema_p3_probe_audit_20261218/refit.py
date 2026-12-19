"""CPU-only audit. Recreate the original probe banks and re-fit linear heads on frozen terminal weights."""
from pathlib import Path
import sys,os,json,math,csv,statistics,collections,gc,time,tempfile,shutil
HOME=Path(__file__).resolve().parent
P=HOME.parent/'soma_ema_p3_20261218'
B=HOME.parent/'soma_ema_common_20261216'
os.environ['SOMA_DEVICE']='cpu'
sys.path.insert(0,str(B))
from streams import Stream,ROLES
from probes import fit_head
import streams as st, data
from common import C,digest,sha,torch,np
from model import SOMA
assert not any('test' in str(x) for x in C['probe_head']['l2_grid'])
load=lambda p:json.loads(p.read_text())
def head(x,y,k,ref):
    labels={j:torch.as_tensor(np.array(y[j],dtype=np.int64))for j in ROLES}
    out,w=fit_head(x,labels,list(range(k)),C['probe_head'])
    logits=((x['probe-test']-w['mean'])/w['std'])@w['weight']+w['bias']
    truth=labels['probe-test'].numpy()
    cm=np.bincount(k*truth+logits.argmax(1).numpy(),minlength=k*k).reshape(k,k)
    n=cm.sum(1)
    v=100*statistics.fmean((cm.diagonal()/n).tolist())
    assert n.tolist()==ref['support'] and n.min()>0 and n.sum()==512
    assert abs(v-ref['BA'])<1e-9 and abs(100*cm.trace()/512-ref['acc'])<1e-9,(v,ref['BA'])
    assert out['selected_l2']==ref['l2'] and abs(out['validation_cross_entropy']-ref['ce'])<1e-8
    return dict(BA=v,hits=cm.diagonal().tolist(),support=n.tolist(),head_hash_equal=digest(w)==ref['digest'],l2=ref['l2'])
def run(f,seed,rows,tmp):
    label=f+'_'+str(seed)
    dest=HOME/'refits'/(label+'.json')
    if dest.exists():
        z=load(dest)
        assert z['trial']==[r['model'] for r in rows]and z['code']==sha(Path(__file__))
        return
    if f not in ('mixed_harmonics','product_fourier'):
        for ext in ['.npy','.json']:
            name=f+'_seed'+str(seed)+'_roles'+ext
            shutil.copyfile(B/'core/reference/data_cache'/name,tmp/'data_cache'/name)
    d=Stream(f,seed,4)
    if d.ds!='controlled':assert d.a.partition['physical_identity_cross_role_overlap']==0
    bags={j:d.probe(j) for j in range(3+int(d.ds=='controlled'))}
    ids={r:set(i for b in bags.values()for i in b[r]['ids'])for r in ROLES}
    assert all(not ids[u]&ids[v]for u in ROLES for v in ROLES if u!=v)
    assert all(len(b[r]['ids'])==len(set(b[r]['ids']))==C['probe_roles'][r]for r in ROLES for b in bags.values())
    ph=digest([{r:[b[r]['ids'],b[r]['labels'].tolist(),b[r]['x']]for r in ROLES}for b in bags.values()])
    group={}
    for row in rows:
        raw=HOME.parent/row['path'];qfile=raw.with_name('probe_'+raw.name);pt=raw.with_suffix('.pt')
        meta=load(raw);q=load(qfile)
        assert sha(raw)==q['raw_sha']==row['trajectory_sha256']and sha(qfile)==row['probe_sha256'] and sha(pt)==meta['sha']
        assert q['probe_hash']==ph and q['scorer']==sha(B/'assess.py')
        m=SOMA.unpack(torch.load(pt,map_location='cpu',weights_only=True)).eval()
        assert digest(m.pack())==meta['model']==row['model']==q['model'] and len(m.cids)+4==int(row['total_width'])
        feat={};cut={}
        with torch.no_grad():
            for j,bag in bags.items():
                feat[j]={};cut[j]={}
                for role in ROLES:
                    vv=[m.encode(batch)for batch in bag[role]['x'].split(64)]
                    mu=torch.cat([a[0]for a in vv]).double()
                    r=torch.cat([a[2]for a in vv]).double()
                    feat[j][role]=torch.cat([mu,r],1)
                    cut[j][role]=torch.cat([mu[:,:4],r],1)
        assert digest(feat)==q['feature_hash']
        results={}
        for name,stage,col,k in d.defs:
            j=3 if name=='S3_branch'else stage
            y={r:bags[j][r]['labels'][:,col]for r in ROLES}
            full=head(feat[j],y,k,q['raw_tasks'][name])
            restricted=head(cut[j],y,k,q['restricted_tasks'][name]) if len(m.cids)>4 else full
            assert abs(full['BA']-float(row[name]))<1e-9 and abs(restricted['BA']-q['old_coords_tasks'][name])<1e-9
            results[name]=dict(full=full,restricted=restricted,classes=k)
        assert abs(statistics.fmean(x['full']['BA'] for x in results.values())-float(row['BA']))<1e-9
        group[row['method']]=dict(model=q['model'],tasks=results)
    out=dict(source=f,seed=seed,trial=[r['model']for r in rows],probe_hash=ph,arms=group,code=sha(Path(__file__)))
    tmpout=dest.with_suffix('.tmp');tmpout.write_text(json.dumps(out,separators=(',',':')));tmpout.replace(dest)
    print(time.strftime('%H:%M:%S'),label,'3 matched, tasks',len(d.defs),flush=True)
if __name__=='__main__':
    st.P['layouts'].update(load(P/'protocol/replication_lock.json')['layouts'])
    trips=collections.defaultdict(list)
    for r in csv.DictReader((P/'reports/trajectories.csv').open(encoding='utf-8-sig')):
        if sys.argv[1:] and r['dataset']not in sys.argv[1:]:continue
        trips[r['source'],int(r['seed'])].append(r)
    with tempfile.TemporaryDirectory(dir=HOME)as t:
        tmp=Path(t);data.ROOT=tmp;st.OUT=tmp/'units';st.STA=tmp/'cache'
        (tmp/'data_cache').mkdir()
        for (f,s),triple in trips.items():
            assert len(triple)==3
            run(f,s,triple,tmp);gc.collect()
    print('OK',len(trips))
