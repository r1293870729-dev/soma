"""Prepare a NEW controlled-only working copy. No training, downloads or existing outputs."""
import argparse,hashlib,json,shutil
from pathlib import Path
from verify_and_build import W,B,digest
def setup(dst):
    if not __debug__:
        raise RuntimeError('Run without -O')
    base=W/B
    pinned=json.loads((base/'configs/frozen.json').read_text())
    run='core/reference/configs/run.json'
    assert pinned['files'][run]==(base/'core/reference/configs/run.sha256').read_text().strip()
    differing=[key for key,h in pinned['files'].items() if digest(base/key)!=h]
    assert differing==[run],differing
    config=json.loads((base/run).read_text())
    assert config['image_paths']=={'image_project':'DATA/image_project','old_data_project':'DATA/old_data_project'}
    if dst.exists() or W in dst.resolve().parents:
        raise FileExistsError('Choose a new output path outside the archived workspace.')
    dst.mkdir(parents=True,exist_ok=False)
    for name in pinned['files']:
        target=dst/name
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(base/name,target)
    (dst/'results').mkdir()
    (dst/'cache').mkdir()
    (dst/'core/reference/data_cache').mkdir()
    stamp={'purpose':'new controlled-only run, local image paths removed',
           'original_freeze':digest(base/'configs/frozen.json'),
           'files':{n:digest(dst/n) for n in pinned['files']}}
    (dst/'core/reference/configs/run.sha256').write_text(stamp['files'][run]+'\n')
    (dst/'configs/frozen.json').write_text(json.dumps(stamp,sort_keys=True,indent=2)+'\n')
    shutil.copyfile(base/'requirements.txt',dst/'requirements.txt')
    print('New work directory',dst.resolve())
    print('Prepared',len(stamp['files']),'pinned inputs. No models trained.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('new_directory',type=Path)
    setup(p.parse_args().new_directory)
