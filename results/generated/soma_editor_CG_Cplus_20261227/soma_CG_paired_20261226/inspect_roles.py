from shared import *
import gc
for f in P['sources'][2:]:
    d=Source(f,P['seeds'][0])
    print(f,'roles',d.defs)
    for role in ('probe_train','probe_val','probe_test'):
        n=[len(d.pool(role,j))for j in range(3)]
        allids=[set(d.a.ids[t].tobytes()for t in d.pool(role,j))for j in range(3)]
        print(role,n,[len(allids[j]&allids[j-1])for j in range(3)])
    del d;gc.collect()
