"""Snapshots for downstream diagnostics after the policies are sealed."""
from shared import c,sha
def save_probe_model(path,tr):
    p=tr.m.pack()
    p['model']={k:z.detach().cpu()for k,z in p['model'].items()}
    c.checkpoint(path,p)
    return sha(path)
