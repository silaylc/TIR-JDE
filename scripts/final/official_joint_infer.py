import os, sys, json, time, random, hashlib, zipfile, math
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np, cv2, torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.nn.modules import Detect, Conv
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics import __file__ as ULTRA
from tqdm import tqdm
import pandas as pd
from scipy.optimize import linear_sum_assignment
torch.manual_seed(3407); np.random.seed(3407); random.seed(3407)
torch.backends.cudnn.benchmark=False
torch.set_num_threads(2)
cv2.setNumThreads(0)
assert torch.cuda.is_available()
device=torch.device('cuda:0')
dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print('Source:',ULTRA,'GPU:',torch.cuda.get_device_name(0),'AMP:',dtype,flush=True)
cfg=json.loads(Path(sys.argv[1]).read_text())
OUT=Path(cfg['out']); OUT.mkdir(exist_ok=True)
WEIGHT=Path(cfg['weight'])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
PARENT_HASH=sha(WEIGHT)
assert PARENT_HASH==cfg['sha256']
def atomic(obj,p):
    tmp=p.with_suffix('.partial')
    torch.save(obj,tmp); os.replace(tmp,p)
def js(obj,p):
    t=p.with_suffix('.partial');t.write_text(json.dumps(obj,indent=2));os.replace(t,p)
via=YOLO(str(WEIGHT)).model.float().to(device).eval()
via.requires_grad_(False)
assert len(via.model)==22 and list(via.model[-1].f)==[14,17,20]
assert via.model[-1].nc==1 and not via.model[-1].end2end
class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=nn.Sequential(Conv(128,64,1),nn.Conv2d(64,64,3,padding=1,groups=64),nn.SiLU(),nn.Conv2d(64,64,1,bias=False))
        nn.init.zeros_(self.adapter[-1].weight)
        self.head=Detect(nc=1,ch=(64,))
        self.head.stride=torch.tensor([4.],device=device)
        # Complete compatible P3 branches, not arbitrary partial tensor transfer.
        self.head.cv2[0]=deepcopy(via.model[-1].cv2[0])
        self.head.cv3[0]=deepcopy(via.model[-1].cv3[0])
        self.head.cv2[0].requires_grad_(True);self.head.cv3[0].requires_grad_(True)
        assert self.head.cv2[0][0].conv.in_channels==64
        assert self.head.cv3[0][-1].out_channels==1
        # 4x denser grid: conservative starting class prior.
        with torch.no_grad(): self.head.cv3[0][-1].bias.sub_(math.log(4))
        self.head.dfl.requires_grad_(False)
    def forward(self,a,b):
        up=F.interpolate(b,size=a.shape[-2:],mode='nearest')
        return self.head([up+self.adapter(torch.cat([a,up],1))])
class Joint(nn.Module):
    def __init__(self,via,branch):
        super().__init__()
        self.base=via.model[:-1]
        self.adapter=branch.adapter
        self.head=Detect(nc=1,ch=(64,64,128,256))
        self.head.stride=torch.tensor([4.,8.,16.,32.],device=device)
        for k,(reg,cls) in enumerate(zip([branch.head.cv2[0],*via.model[-1].cv2],[branch.head.cv3[0],*via.model[-1].cv3])):
            self.head.cv2[k]=deepcopy(reg)
            self.head.cv3[k]=deepcopy(cls)
        self.head.dfl.load_state_dict(via.model[-1].dfl.state_dict())
        self.head.dfl.requires_grad_(False)
    def forward(self,x):
        y=[]
        for m in self.base:
            if m.f!=-1:
                x=y[m.f] if isinstance(m.f,int) else [x if i==-1 else y[i] for i in m.f]
            x=m(x);y.append(x)
        up=F.interpolate(y[14],size=y[2].shape[-2:],mode='nearest')
        return self.head([up+self.adapter(torch.cat([y[2],up],1)),y[14],y[17],y[20]])
    def setup(self,epoch):
        # Frozen BN statistics throughout the inherited network.
        self.eval()
        self.requires_grad_(False)
        self.adapter.requires_grad_(True).train()
        self.head.training=True
        for block in (self.head.cv2[0],self.head.cv3[0]):
            block.requires_grad_(True).train()
        if epoch>=2:
            for m in self.base[9:]: m.requires_grad_(True)
        if epoch>=5:
            for group in (self.head.cv2,self.head.cv3):
                for m in group[1:]:m.requires_grad_(True)

prior=Path(cfg['p2_init'])
assert sha(prior)==cfg['p2_sha256']
ck=torch.load(prior,map_location='cpu',weights_only=True)
assert ck['parent_sha256']==PARENT_HASH
branch=Branch().to(device)
branch.load_state_dict(ck['branch'],strict=True)
del ck
joint=Joint(via,branch).to(device).eval()
joint.head.stride=torch.tensor([4.,8.,16.,32.],device=device)
# Verify inherited scale outputs BEFORE tuning. No silent transfer mismatch.
with torch.no_grad():
    x=torch.rand(1,3,640,640,device=device)
    old=via(x)[1]
    raw=joint(x)[1]
    assert len(old)==3 and len(raw)==4
    for a,b in zip(old,raw[1:]):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
    assert torch.isfinite(raw[0]).all()
    del x,old,raw
print('ViA P3/P4/P5 raw outputs preserved; P2 initialized from prior checkpoint.',flush=True)
H,W=1280,1600
class Images(Dataset):
    def __init__(self,items,train=False):
        self.items=items;self.train=train;self.z=None
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        item=self.items[i]
        if 'zip' in item:
            if self.z is None:self.z=zipfile.ZipFile(cfg['archive'])
            im=cv2.imdecode(np.frombuffer(self.z.read(item['zip']),np.uint8),cv2.IMREAD_COLOR)
        else: im=cv2.imread(item['path'],cv2.IMREAD_COLOR)
        if im is None:raise RuntimeError(item)
        h,w=im.shape[:2]; ratio=min(W/w,H/h)
        nw,nh=round(w*ratio),round(h*ratio)
        dx,dy=(W-nw)//2,(H-nh)//2
        resized=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
        canvas=np.full((H,W,3),114,np.uint8);canvas[dy:dy+nh,dx:dx+nw]=resized
        g=np.array(item.get('boxes',[]),np.float32).reshape(-1,4)
        # xywh upper-left in original pixels, clip before normalization.
        if len(g):
            g[:,2:]+=g[:,:2]
            g[:,[0,2]]=np.clip(g[:,[0,2]],0,w)
            g[:,[1,3]]=np.clip(g[:,[1,3]],0,h)
            g=g[(g[:,2:]>g[:,:2]).all(1)]
            g[:,[0,2]]=g[:,[0,2]]*(nw/w)+dx
            g[:,[1,3]]=g[:,[1,3]]*(nh/h)+dy
            g=np.c_[(g[:,:2]+g[:,2:])/2,g[:,2:]-g[:,:2]]
            g/=np.array([W,H,W,H],np.float32)
        if self.train:
            rng=random.Random(3407+item.get('epoch',0)*1000003+item['frame']*131+sum(ord(c)*17 for c in item['seq']))
            if rng.random()<.5:
                canvas=canvas[:,::-1].copy();g[:,0]=1-g[:,0]
            if rng.random()<.3:
                gain=rng.uniform(.85,1.15);offset=rng.uniform(-10,10)
                canvas=np.clip(canvas.astype(np.float32)*gain+offset,0,255).astype(np.uint8)
            if rng.random()<.12:
                canvas=cv2.GaussianBlur(canvas,(3,3),.65)
        return torch.from_numpy(canvas[:,:,::-1].transpose(2,0,1).copy()),torch.from_numpy(g),item,(nw/w,nh/h,dx,dy,w,h)
def collate(xs):
    im,boxes,items,meta=zip(*xs)
    idx=torch.cat([torch.full((len(b),),i,dtype=torch.float32) for i,b in enumerate(boxes)])
    g=torch.cat(boxes,0)
    return torch.stack(im),dict(batch_idx=idx,cls=torch.zeros((len(g),1)),bboxes=g),items,meta
def loader(items,batch,train=False):
    return DataLoader(Images(items,train),batch_size=batch,shuffle=False,num_workers=2,prefetch_factor=1,
                      pin_memory=True,collate_fn=collate,persistent_workers=False)
def iou(a,b):
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    inter=wh.prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-9)
def infer(items,batch):
    joint.eval()
    for images,_,its,metas in loader(items,batch):
        with torch.no_grad():
            pred=joint(images.to(device,non_blocking=True).float()/255)[0].float().transpose(1,2)
        for q,it,meta in zip(pred,its,metas):
            q=q[q[:,4]>=.05]
            if len(q):
                q=q[q[:,4].topk(min(len(q),30000)).indices]
                box=torch.cat((q[:,:2]-q[:,2:4]/2,q[:,:2]+q[:,2:4]/2),1)
                keep=nms(box,q[:,4],.7)[:300]
                r=torch.cat([box[keep],q[keep,4:5]],1).cpu().numpy()
                sx,sy,dx,dy,w,h=meta
                r[:,[0,2]]=np.clip((r[:,[0,2]]-dx)/sx,0,w)
                r[:,[1,3]]=np.clip((r[:,[1,3]]-dy)/sy,0,h)
                r=r[(r[:,2:4]>r[:,:2]).all(1)&np.isfinite(r).all(1)]
            else:r=np.empty((0,5),np.float32)
            yield it,r

checkpoint=Path(cfg['joint_checkpoint'])
assert sha(checkpoint)==cfg['checkpoint_sha256']
ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert ck['parent_sha256']==PARENT_HASH and ck['config_id']==cfg['config_id']
joint.load_state_dict(ck['model'],strict=True)
print('Selected joint epoch:',ck['epoch'],flush=True)
del ck
joint.eval()
dest=OUT/'dets';dest.mkdir(exist_ok=True)
for seq in cfg['seqs']:
    path=dest/(seq+'.txt')
    receipt=dest/(seq+'.json')
    entry=cfg['index'][seq]
    n=len(entry['members'])
    if receipt.exists() and path.exists():
        r=json.loads(receipt.read_text())
        if r=={'frames':n,'sha256':sha(path),'checkpoint_sha256':cfg['checkpoint_sha256']}:
            print('READY',seq,n,flush=True);continue
    cfg['archive']=entry['archive']
    items=[{'seq':seq,'frame':i+1,'zip':m} for i,m in enumerate(entry['members'])]
    for batch in (4,2,1):
        try:
            rows=[]
            for it,p in tqdm(infer(items,batch),total=n,desc=seq,mininterval=4):
                if len(p):rows.append(np.c_[np.full(len(p),it['frame']),p])
            break
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            rows=[];torch.cuda.empty_cache()
            print('OOM, retry batch',batch//2,flush=True)
    a=np.vstack(rows) if rows else np.empty((0,6))
    tmp=path.with_suffix('.partial')
    np.savetxt(tmp,a,delimiter=',',fmt=['%d','%.4f','%.4f','%.4f','%.4f','%.6f'])
    tmp.replace(path)
    js({'frames':n,'sha256':sha(path),'checkpoint_sha256':cfg['checkpoint_sha256']},receipt)
    print('DONE',seq,n,'frames',len(a),'boxes',flush=True)
js({'videos':len(cfg['seqs']),'frames':sum(len(cfg['index'][s]['members']) for s in cfg['seqs']),
    'checkpoint_sha256':cfg['checkpoint_sha256']},OUT/'inference_done.json')
print('Official test inference completed:',dest,flush=True)
