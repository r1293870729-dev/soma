"""V5, V5-C (check compression only), V6. Shared candidate, no label input."""
import veto6
from veto6 import *
def eligible(op,representation_pass):
    if op is None:return False
    if op not in ('split','grow','merge','prune'):raise ValueError(op)
    return op in ('split','grow') or representation_pass
def inspect8(d,t,policy):
    rec,win,null=inspect6(d,t,policy)
    # The same V6 test is available on all V5 candidates for the V6 comparison only.
    op=rec['accepted']
    protect=op in ('prune','merge')
    retained=eligible(op,bool(rec['guard'] and rec['guard']['keep']))
    rec['compression']=dict(screened=protect,keep=retained,
        encoder_rows=rec['guard']['encoder_rows'] if protect else 0,
        seconds=rec['guard']['seconds'] if protect else 0.)
    assert (win is None)==(op is None)
    return rec,win,null
def tests8():
    tests()
    for ok in (True,False):
        assert all(eligible(x,ok)for x in ('split','grow'))
        assert all(eligible(x,ok)==ok for x in ('prune','merge'))
        assert not eligible(None,ok)
    print('PASS exact V5 reuse for expansion, V6 for compression, no reopening and no method-dependent rule.')

