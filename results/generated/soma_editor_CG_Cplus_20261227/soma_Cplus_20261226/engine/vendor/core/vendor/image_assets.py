from pathlib import Path
import json
import numpy as np

def image_pools(ds,labels):
    if ds=='dsprites':return [np.flatnonzero((labels[:,3]==0)&(labels[:,4]<2)),np.flatnonzero(labels[:,4]<2),np.arange(len(labels))]
    if ds=='shapes3d':return [np.flatnonzero((labels[:,4]==0)&(labels[:,5]<2)),np.flatnonzero(labels[:,5]<2),np.arange(len(labels))]
    return [np.arange(50000),np.arange(50000,60000),np.arange(50000,60000)]

class Images:
    def __init__(self,ds,p):
        self.ds=ds;self.p=p;self.cache=Path(p['paths']['image_project'])/'data_cache';self.old=Path(p['paths']['old_data_project'])
        self.labels=np.load(self.cache/f'{ds}_labels.npy',allow_pickle=False)
        self.ids=np.load(self.cache/f'{ds}_hashes.npy',mmap_mode='r',allow_pickle=False);self.pools=image_pools(ds,self.labels)
        self.images=None
    def load(self):
        if self.images is not None:return
        if self.ds!='cifar':
            path=json.loads((self.cache/'numeric_paths.json').read_text())[self.ds+'_images'];self.images=np.load(path,mmap_mode='r',allow_pickle=False)
        else:
            from torchvision.datasets import CIFAR10
            self.images=[CIFAR10(str(self.old/'data/cifar10'),train=True,download=False).data,
                np.load(self.old/'data/CIFAR-C/motion_blur.npy',mmap_mode='r',allow_pickle=False),
                np.load(self.old/'data/CIFAR-C/frost.npy',mmap_mode='r',allow_pickle=False)]
            self.obs=[np.load(self.cache/f'cifar_observation_hashes_{i}.npy',allow_pickle=False) for i in range(3)]
    def read(self,stage,ids,arrived):
        if stage>arrived:raise ValueError('Future observation access')
        self.load();import torch
        ids=np.asarray(ids,dtype=np.int64)
        a=(self.images[stage][ids if stage==0 else 20000+ids-50000] if self.ds=='cifar' else self.images[ids])
        x=torch.from_numpy(np.array(a,copy=True)).float()
        return x.unsqueeze(1) if self.ds=='dsprites' else x.permute(0,3,1,2).contiguous()/255
    def keys(self,stage,ids):
        self.load();return self.obs[stage][ids if stage==0 else ids-50000] if self.ds=='cifar' else self.ids[ids]
