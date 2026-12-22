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
def frozen_features(x):
    y=[]
    with torch.no_grad():
        for m in via.model[:15]:
            if m.f!=-1:
                x=y[m.f] if isinstance(m.f,int) else [x if i==-1 else y[i] for i in m.f]
            x=m(x); y.append(x)
    return y[2],y[14]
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
branch=Branch().to(device)
branch.head.stride=torch.tensor([4.],device=device)
criterion=v8DetectionLoss(SimpleNamespace(parameters=branch.parameters,model=[branch.head],
                                      args=SimpleNamespace(box=9.,cls=.7,dfl=1.5)),tal_topk=10)
# Parent output invariance: independent branch, no mutation of original model or BN.
with torch.no_grad():
    x=torch.rand(1,3,640,640,device=device)
    y0=via(x)[0].clone()
    a,b=frozen_features(x)
    assert a.shape[1]==b.shape[1]==64 and a.shape[-1]==160 and b.shape[-1]==80
    branch.eval(); z=branch(a,b)
    y1=via(x)[0]
    assert torch.equal(y0,y1), 'Parent output changed!'
    # Preserve original output for post-train regression test.
    assert z[0].shape[1]==5 and torch.isfinite(z[0]).all()
    del a,b,z,y1
print('Parent output bitwise identical; P2 output verified.',flush=True)
# Local ZIP read, explicit frame alignment validated against known validation labels by setup.
TRAIN=cfg['train_items']; VITEMS=cfg['val_items']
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
            if random.random()<.5:
                canvas=canvas[:,::-1].copy();g[:,0]=1-g[:,0]
            if random.random()<.3:
                gain=random.uniform(.90,1.10);offset=random.uniform(-8,8)
                canvas=np.clip(canvas.astype(np.float32)*gain+offset,0,255).astype(np.uint8)
        return torch.from_numpy(canvas[:,:,::-1].transpose(2,0,1).copy()),torch.from_numpy(g),item,(nw/w,nh/h,dx,dy,w,h)
def collate(xs):
    im,boxes,items,meta=zip(*xs)
    idx=torch.cat([torch.full((len(b),),i,dtype=torch.float32) for i,b in enumerate(boxes)])
    g=torch.cat(boxes,0)
    return torch.stack(im),dict(batch_idx=idx,cls=torch.zeros((len(g),1)),bboxes=g),items,meta
def loader(items,batch,train=False):
    return DataLoader(Images(items,train),batch_size=batch,shuffle=train,num_workers=2,prefetch_factor=1,
                      pin_memory=True,collate_fn=collate,persistent_workers=False)
def iou(a,b):
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    inter=wh.prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-9)
def infer(items,batch):
    branch.eval()
    for images,_,its,metas in loader(items,batch):
        with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
            a,b=frozen_features(images.to(device,non_blocking=True).float()/255)
            pred=branch(a,b)[0].float().transpose(1,2)
        for q,it,meta in zip(pred,its,metas):
            q=q[q[:,4]>=.05]
            if len(q):
                q=q[q[:,4].topk(min(len(q),1500)).indices]
                box=torch.cat((q[:,:2]-q[:,2:4]/2,q[:,:2]+q[:,2:4]/2),1)
                keep=nms(box,q[:,4],.55)[:300]
                r=torch.cat([box[keep],q[keep,4:5]],1).cpu().numpy()
                sx,sy,dx,dy,w,h=meta
                r[:,[0,2]]=np.clip((r[:,[0,2]]-dx)/sx,0,w)
                r[:,[1,3]]=np.clip((r[:,[1,3]]-dy)/sy,0,h)
                r=r[(r[:,2:4]>r[:,:2]).all(1)&np.isfinite(r).all(1)]
            else:r=np.empty((0,5),np.float32)
            yield it,r
# ViA fixed boxes; a conservative recovery-only union.
def recover(v,p,threshold):
    q=p[(p[:,4]>=threshold)&(np.sqrt((p[:,2:4]-p[:,:2]).prod(1))<16)].copy()
    if len(v) and len(q):
        ov=iou(v[:,:4],q[:,:4])
        vc=(v[:,:2]+v[:,2:4])/2;qc=(q[:,:2]+q[:,2:4])/2
        vs=v[:,2:4]-v[:,:2];qs=q[:,2:4]-q[:,:2]
        dist=np.linalg.norm((vc[:,None,:]-qc[None,:,:])/np.sqrt(np.maximum(vs[:,None,:]*qs[None,:,:],1e-6)),axis=2)
        q=q[(ov.max(0)<.15)&(dist.min(0)>.75)]
    q[:,4]*=.85
    return np.vstack([v,q])
def load_via():
    cache={}
    for s in cfg['seqs']:
        a=np.loadtxt(Path(cfg['via_cache'])/(s+'.txt'),delimiter=',',ndmin=2)
        a=a[np.argsort(a[:,0],kind='stable')]
        idx=np.searchsorted(a[:,0],np.arange(1,cfg['lengths'][s]+2))
        cache[s]=[a[i:j,1:6] for i,j in zip(idx[:-1],idx[1:])]
    return cache
def match_counts(g,p,t):
    if not len(g) or not len(p):return 0
    ov=iou(g,p[:,:4])
    r,c=linear_sum_assignment(-np.where(ov>=t,1+ov/(max(len(g),len(p))+1),0))
    return int((ov[r,c]>=t).sum())
VIA=load_via()
THRESHOLDS=[.20,.35,.50]
def proxy(batch):
    counts={str(t):np.zeros(3) for t in [0]+THRESHOLDS}
    for it,p2 in infer(VITEMS,batch):
        g=np.array(it['boxes'],float).reshape(-1,4);g[:,2:]+=g[:,:2]
        v=VIA[it['seq']][it['frame']-1]
        # Count IoU50/75 matched targets and FP/FN at unchanged ViA confidence cutoff.
        for t in [0]+THRESHOLDS:
            r=v if t==0 else recover(v,p2,t)
            r=r[r[:,4]>=.15]
            for alpha in [.5,.75]:
                tp=match_counts(g,r,alpha)
                counts[str(t)]+=np.array([tp,len(r)-tp,len(g)-tp])
    table={}
    for t,(tp,fp,fn) in counts.items():
        table[t]={'tp':float(tp),'fp':float(fp),'fn':float(fn),'score':float(tp/max(tp+.5*fp+.5*fn,1))}
    return table
def step(images,targets,optimizer,scaler,update=True):
    optimizer.zero_grad(set_to_none=True)
    images=images.to(device,non_blocking=True).float()/255
    targets={k:v.to(device,non_blocking=True) for k,v in targets.items()}
    with torch.autocast('cuda',dtype=dtype):
        a,b=frozen_features(images)
        preds=branch(a,b)
    # FP32 assigner and localization loss avoid reduced-precision IoU issues.
    loss,parts=criterion([p.float() for p in preds],targets)
    loss=loss/len(images)
    assert torch.isfinite(loss).item(), parts
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(branch.parameters(),10.)
    if update:scaler.step(optimizer)
    scaler.update()
    return float(loss.detach())
if sys.argv[2]=='train':
    last=OUT/'last_branch.pt';best=OUT/'best_branch.pt'
    optimizer=torch.optim.AdamW([p for p in branch.parameters() if p.requires_grad],lr=.0008,weight_decay=.0005)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    start_epoch=0;best_score=-1e9;history=[]
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        assert ck['parent_sha256']==PARENT_HASH and ck['config_id']==cfg['config_id']
        branch.load_state_dict(ck['branch']);optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler']);start_epoch=ck['epoch'];best_score=ck['best_score'];history=ck['history']
    # Real forward/backward preflight, no optimizer update, try smaller batch on OOM.
    batch=cfg['batch']
    for bs in [b for b in [batch,4,2,1] if b<=batch]:
        try:
            backup=deepcopy(branch.state_dict());branch.train()
            xx,tt,_,_=next(iter(loader(sorted(TRAIN,key=lambda it:len(it["boxes"]),reverse=True)[:bs],bs)))
            step(xx,tt,optimizer,scaler,False);optimizer.zero_grad(set_to_none=True)
            branch.load_state_dict(backup);batch=bs
            print('Dry run OK, batch',batch,flush=True);break
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True);branch.load_state_dict(backup);torch.cuda.empty_cache()
            if bs==1:raise
    partial=OUT/'partial_branch.pt'
    if partial.exists() and (not last.exists() or partial.stat().st_mtime>last.stat().st_mtime):
        cp=torch.load(partial,map_location='cpu',weights_only=True)
        assert cp['parent_sha256']==PARENT_HASH and cp['config_id']==cfg['config_id']
        branch.load_state_dict(cp['branch']);optimizer.load_state_dict(cp['optimizer']);scaler.load_state_dict(cp['scaler'])
        print('Partial step checkpoint restored; epoch restarts with reshuffling.',flush=True)
    best_t=.35
    for epoch in range(start_epoch,cfg['epochs']):
        if time.time()>=cfg['train_stop']:break
        t0=time.time();branch.train();vals=[];completed=0
        # Fixed per-sequence stride sample with epoch shuffling.
        epoch_items=TRAIN
        for i,(images,targets,_,_) in enumerate(tqdm(loader(epoch_items,batch,True),desc=f'Epoch {epoch+1}')):
            if time.time()>=cfg['train_stop']:break
            # Warmup & gradual decay.
            lr=.0008*min(1.,(epoch*len(epoch_items)/batch+i+1)/100)*(.65**epoch)
            for pg in optimizer.param_groups:pg['lr']=lr
            vals.append(step(images,targets,optimizer,scaler));completed+=len(images)
            if (i+1)%300==0:
                atomic({'branch':branch.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                        'parent_sha256':PARENT_HASH,'config_id':cfg['config_id']},partial)
            if (i+1)%100==0:
                print('loss',round(float(np.mean(vals[-100:])),4),'images',completed,'remaining_min',round((cfg['train_stop']-time.time())/60),flush=True)
        if not completed:break
        table=proxy(min(batch,4))
        chosen=max(THRESHOLDS,key=lambda t:table[str(t)]['score'])
        delta=table[str(chosen)]['score']-table['0']['score']
        row={'epoch':epoch+1,'images':completed,'loss':float(np.mean(vals)),'proxy':table,'delta_proxy':delta,'threshold':chosen,'seconds':time.time()-t0}
        history.append(row); print(json.dumps(row),flush=True)
        improved=delta>best_score
        if improved:best_score=delta;best_t=chosen
        ck={'epoch':epoch+1,'branch':branch.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
            'parent_sha256':PARENT_HASH,'config_id':cfg['config_id'],'best_score':best_score,'history':history,'threshold':chosen}
        atomic(ck,last)
        if improved:atomic({k:ck[k] for k in ('epoch','branch','parent_sha256','config_id','threshold','best_score')},best)
        js(history,OUT/'history.json')
        if partial.exists():partial.unlink()
        if time.time()+1.15*(time.time()-t0)>=cfg['train_stop']:break
    assert best.exists(),'No trained checkpoint saved.'
    via.eval()
    with torch.no_grad():assert torch.equal(y0,via(x)[0])
    assert sha(WEIGHT)==PARENT_HASH
    print('Original ViA remains byte identical.',flush=True)
elif sys.argv[2]=='infer':
    ck=torch.load(OUT/'best_branch.pt',map_location='cpu',weights_only=True)
    assert ck['parent_sha256']==PARENT_HASH and ck['config_id']==cfg['config_id']
    branch.load_state_dict(ck['branch'])
    dest=OUT/'p2_dets';dest.mkdir(exist_ok=True)
    # One completed video per atomic file; safe restart with same immutable config.
    for s in cfg['seqs']:
        fp=dest/(s+'.txt')
        if fp.exists():continue
        items=[{'seq':s,'frame':i+1,'path':str(p)} for i,p in enumerate(sorted((Path(cfg['img'])/s).glob('*.jpg'),key=lambda p:int(p.stem)))]
        assert len(items)==cfg['lengths'][s]
        rows=[]
        for it,p in infer(items,4):
            if len(p):rows.append(np.c_[np.full(len(p),it['frame']),p])
        a=np.vstack(rows) if rows else np.empty((0,6))
        tmp=fp.with_suffix('.partial');np.savetxt(tmp,a,delimiter=',',fmt=['%d','%.4f','%.4f','%.4f','%.4f','%.6f']);tmp.replace(fp)
        print(s,len(a),flush=True)
else:raise ValueError(sys.argv[2])
