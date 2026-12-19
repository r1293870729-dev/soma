"""Reusable temporary readout. Existing decoder and training graph stay untouched.
Call after each completed update. An alarm enables features only for the next
`duration` diagnostic steps (including that step). Probe heads must be fitted
independently for the 8- and 16-dimensional representations.
"""
from parents import eg,common,torch,HERE,folder,gens,seeds
class TemporaryReadout:
    def __init__(self,source,seed,duration,delay):
        if source not in gens or duration not in range(10,201,10) or delay not in (0,100):
            raise ValueError('Outside the tested controlled design')
        self.rows=[]
        self.monitor=eg.Online('up',delay)
        self.end=0;self.duration=duration;self.requests=[]
        g=torch.Generator().manual_seed(common.seed_for('fixed-readout-v1',source,seed))
        self.proj=torch.linalg.qr(torch.randn(128,8,generator=g,dtype=torch.double),mode='reduced').Q
    def update(self,ema_R):
        # Only scalar R or initial warm-up None. The time index is implicit.
        self.rows.append({'R':ema_R})
        event=self.monitor.tick(self.rows)
        if event:
            t=event[0]
            self.end=t+self.duration
            self.requests.append(t)
        return self.enabled
    @property
    def enabled(self):
        return len(self.rows)<self.end
    @torch.no_grad()
    def read(self,m,x):
        if m.ds!='controlled' or len(m.cids)!=4 or len(m.nids)!=1:
            raise ValueError('Expected the controlled K=1 shared-4 private-4 model')
        h=m.encoder(x).flatten(1)
        z=torch.cat([m.mu_c(h),m.mu_r(h)],1).double()
        return torch.cat([z,h.double()@self.proj],1) if self.enabled else z
if __name__=='__main__':
    from parents import get_model,stream
    for seed in seeds:
        for f in gens:
            p=folder(f,seed)
            meta=common.read(p/'manifest.json')
            trace=common.read(p/'trace.json')
            for delay in (0,100):
                for duration in (100,200):
                    signal=TemporaryReadout(f,seed,duration,delay)
                    times=meta['schedule'][str(delay)]['ema_R']
                    enabled=[signal.update(q['R']) for q in trace]
                    assert enabled==[any(i<=j<i+duration for i in times) for j in range(1,3001)]
                    assert signal.requests==times and sum(enabled)==duration*len(times)
    model=get_model(gens[0],seeds[0],3000)
    d=stream(gens[0],seeds[0]);x=d.valid(0)[:10]
    before=common.digest(model.pack())
    sig=TemporaryReadout(gens[0],seeds[0],200,0)
    off=sig.read(model,x)
    for q in common.read(folder(gens[0],seeds[0])/'trace.json'):
        if sig.update(q['R']):break
    on=sig.read(model,x)
    assert off.shape==(10,8) and on.shape==(10,16) and torch.equal(off,on[:,:8])
    assert before==common.digest(model.pack())
    print('96 replay checks passed. Active width 16, inactive width 8, identical backbone parameters.')
