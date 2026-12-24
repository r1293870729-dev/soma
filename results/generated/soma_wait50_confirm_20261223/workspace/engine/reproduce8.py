"""Start a fresh replication outside the scored archive. This never downloads data."""
import argparse,json,os,pathlib,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--image-project',default=os.environ.get('SOMA_IMAGE_PROJECT'))
    p.add_argument('--old-project',default=os.environ.get('SOMA_OLD_PROJECT'))
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();out=a.output.expanduser().resolve()
    if not __debug__:p.error("Run with assertions enabled")
    if out==root or root in out.parents:p.error('Use a separate sibling directory')
    local=root/'local.json'
    values=json.loads(local.read_text()) if local.exists() else {}
    image=a.image_project or values.get('image_project')
    old=a.old_project or values.get('old_data_project')
    if not image or not old:p.error('Supply --image-project and --old-project with the two prepared data roots')
    image=Path(image).expanduser().resolve();old=Path(old).expanduser().resolve()
    cache=image/'data_cache'
    needs=[cache/'numeric_paths.json',old/'data/cifar10/cifar-10-batches-py',
           old/'data/CIFAR-C/motion_blur.npy',old/'data/CIFAR-C/frost.npy']
    needs+=[cache/(f+'_'+q+'.npy')for f in ('cifar','dsprites','shapes3d')for q in ('labels','hashes')]
    needs+=[cache/f'cifar_observation_hashes_{i}.npy' for i in range(3)]
    if needs[0].exists():
        indices=json.loads(needs[0].read_text())
        for name in ('dsprites_images','shapes3d_images'):
            if not Path(indices[name]).is_absolute():p.error('Use absolute image paths in numeric_paths.json')
            needs.append(Path(indices[name]))
    missing=[str(f)for f in needs if not f.exists()]
    if missing:p.error('Missing local files\n'+'\n'.join(missing))
    loc=dict(image_project=str(image),old_data_project=str(old))
    if a.resume:
        if not (out/'fresh-run.json').exists() or json.loads((out/'local.json').read_text())!=loc:p.error("Use an existing independent run with the same data")
    else:
        if out.exists():p.error('Output exists. Use --resume for an earlier replication, or give a new path')
        out.mkdir(parents=True)
        for f in ('plans','tests','reports','logs','runs'):(out/f).mkdir()
        for f in [*root.glob('*.py'),root/'panel8.html',root/'timing_panel.html',root/'check_timing.cjs',root/'README.md',root/'check8.cjs']:
            shutil.copy2(f,out/f.name)
        shutil.copytree(root/'vendor',out/'vendor',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(root/'prior',out/'prior')
        shutil.copytree(root/'archive',out/'archive')
        shutil.copytree(root/'legacy',out/'legacy')
        (out/'logs'/'incidents').mkdir()
        for b in ('history','v7lock','previous'):shutil.copytree(root/b,out/b)
        for s in ('protocol','timing_replication','parents','analysis','frozen','replication','study'):shutil.copy2(root/'plans'/(s+'.json'),out/'plans'/(s+'.json'))
        for f in (root/'plans').glob('*_roles.*'):shutil.copy2(f,out/'plans'/f.name)
        (out/'local.json').write_text(json.dumps(loc))
        (out/'fresh-run.json').write_text(json.dumps(dict(isolated=True)))
    if a.prepare_only:
        print('Prepared',out)
        return
    # Run sequentially by default. All registered seeds, independent external evaluation last.
    commands=['runner8.py freeze','checked8.py test','recover7.py all','checked8.py cpu','checked8.py gpu','finish9.py']
    env={**os.environ,'KMP_USE_SHM':'0','PYTHONDONTWRITEBYTECODE':'1',
         'SOMA_IMAGE_PROJECT':str(image),'SOMA_OLD_PROJECT':str(old)}
    for cmd in commands:
        print('Starting',cmd,flush=True)
        subprocess.run([sys.executable,'-B',*cmd.split()],cwd=out,env=env,check=True)
    print(out/'reports/index.html')
if __name__=='__main__':main()
