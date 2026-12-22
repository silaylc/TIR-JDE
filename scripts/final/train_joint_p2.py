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
# Joint target assignment; auxiliary original-scale supervised loss prevents forgetting.
args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
criterion=v8DetectionLoss(SimpleNamespace(parameters=joint.parameters,model=[joint.head],args=args),tal_topk=10)
aux=v8DetectionLoss(SimpleNamespace(parameters=via.parameters,model=[via.model[-1]],args=args),tal_topk=10)
p2=list(joint.adapter.parameters())+list(joint.head.cv2[0].parameters())+list(joint.head.cv3[0].parameters())
neck=list(joint.base[9:].parameters())
native=[p for group in (joint.head.cv2,joint.head.cv3) for m in group[1:] for p in m.parameters()]
optim=torch.optim.AdamW([dict(params=p2,lr=.0004),dict(params=neck,lr=.00008),dict(params=native,lr=.00004)],weight_decay=.0005)
scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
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
def proxy(batch):
    # HOTA's detection component uses a range of IoU thresholds; proxy is box-level only.
    counts={k:np.zeros((4,3)) for k in ('via','joint')}
    tiny={k:np.zeros(2) for k in counts}
    for it,p in infer(VITEMS,batch):
        g=np.array(it['boxes'],float).reshape(-1,4);g[:,2:]+=g[:,:2]
        v=VIA[it['seq']][it['frame']-1]
        for k,a in [('via',v),('joint',p)]:
            a=a[a[:,4]>=.15]
            for j,t in enumerate((.25,.5,.75,.9)):
                tp=match_counts(g,a,t)
                counts[k][j]+=[tp,len(a)-tp,len(g)-tp]
            sm=g[np.sqrt(np.maximum((g[:,2:]-g[:,:2]).prod(1),0))<8]
            tiny[k]+=[match_counts(sm,a,.5),len(sm)]
    result={}
    for k,c in counts.items():
        tp,fp,fn=c.T
        result[k]=dict(proxy=float(np.mean(tp/np.maximum(tp+fp+fn,1))),
                       f1_50=float(2*tp[1]/max(2*tp[1]+fp[1]+fn[1],1)),
                       recall50=float(tp[1]/max(tp[1]+fn[1],1)),
                       precision50=float(tp[1]/max(tp[1]+fp[1],1)),
                       recall_tiny50=float(tiny[k][0]/max(tiny[k][1],1)))
    return result

def backward(images,targets,denom):
    images=images.to(device,non_blocking=True).float()/255
    targets={k:v.to(device,non_blocking=True) for k,v in targets.items()}
    with torch.autocast('cuda',dtype=dtype):
        pred=joint(images)
    pred=[p.float() for p in pred]
    l1,_=criterion(pred,targets)
    l2,_=aux(pred[1:],targets)
    loss=(l1+.25*l2)/len(images)
    if not torch.isfinite(loss):raise RuntimeError('Non-finite detection loss')
    scaler.scale(loss/denom).backward()
    return float(loss.detach())

def optstep():
    scaler.unscale_(optim)
    torch.nn.utils.clip_grad_norm_([p for p in joint.parameters() if p.requires_grad],10.)
    scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True)

def cpu_state():
    return {k:v.detach().cpu().clone() for k,v in joint.state_dict().items()}

def checkpoint(epoch,next_batch,history,best_score,bad,batch,loss_sum,loss_n):
    return dict(model=joint.state_dict(),optimizer=optim.state_dict(),scaler=scaler.state_dict(),
                epoch=epoch,next_batch=next_batch,history=history,best_score=best_score,
                bad=bad,batch=batch,loss_sum=loss_sum,loss_n=loss_n,config_id=cfg['config_id'],parent_sha256=PARENT_HASH)

LAST=OUT/'last_joint.pt'; BEST=OUT/'best_joint.pt'
if sys.argv[2]=='train':
    ep=cursor=bad=loss_n=0;loss_sum=0.;history=[];best_score=-1.;batch=cfg['batch']
    if LAST.exists():
        c=torch.load(LAST,map_location='cpu',weights_only=True)
        assert c['config_id']==cfg['config_id'] and c['parent_sha256']==PARENT_HASH
        joint.load_state_dict(c['model']);optim.load_state_dict(c['optimizer']);scaler.load_state_dict(c['scaler'])
        ep,cursor,history,best_score,bad,batch,loss_sum,loss_n=[c[k] for k in ('epoch','next_batch','history','best_score','bad','batch','loss_sum','loss_n')]
        del c
        print('RESUME epoch',ep+1,'next batch',cursor,'batch size',batch,flush=True)
    else:
        # Verify the most expensive phase with dense frames before actual training; rollback all BN changes.
        backup=cpu_state()
        for bs in [4,2,1]:
            joint.setup(5)
            try:
                items=sorted(TRAIN,key=lambda a:len(a['boxes']),reverse=True)[:bs]
                xx,tt,_,_=next(iter(loader(items,bs)))
                backward(xx,tt,1)
                optim.zero_grad(set_to_none=True)
                joint.load_state_dict(backup)
                batch=bs
                print('Full-phase forward/backward preflight passed, batch=',bs,flush=True)
                break
            except torch.cuda.OutOfMemoryError:
                optim.zero_grad(set_to_none=True)
                if bs==1:raise
            finally:
                joint.load_state_dict(backup)
                torch.cuda.empty_cache()
        del backup
        atomic(checkpoint(0,0,history,best_score,bad,batch,0.,0),LAST)
    accum=max(1,16//batch)
    stop_reason='max_epochs'
    for epoch in range(ep,cfg['epochs']):
        if time.time()>=cfg['train_stop']:
            stop_reason='deadline';break
        t0=time.time()
        # Rotating stride covers every source frame in four epochs.
        items=[dict(it,epoch=epoch) for it in TRAIN if (it['frame']-1-it['phase'])%4==epoch%4]
        np.random.default_rng(3407+epoch).shuffle(items)
        total=math.ceil(len(items)/batch)
        if epoch!=ep:cursor=0;loss_sum=0.;loss_n=0
        if cursor>total:raise RuntimeError('Resume cursor mismatch')
        joint.setup(epoch);optim.zero_grad(set_to_none=True)
        dl=loader(items[cursor*batch:],batch,True)
        for i,(images,targets,_,_) in enumerate(tqdm(dl,total=total-cursor,desc=f'Epoch {epoch+1}'),start=cursor):
            group_start=(i//accum)*accum
            denom=min(accum,total-group_start)
            factor=max(.10,1-.9*epoch/max(cfg['epochs']-1,1))*min(1.,(epoch*total+i+1)/100)
            for pg,lr in zip(optim.param_groups,(.0004,.00008,.00004)): pg['lr']=lr*factor
            v=backward(images,targets,denom);loss_sum+=v;loss_n+=1
            done=(i+1)%accum==0 or i+1==total
            if done:
                optstep()
                if (i+1)%(accum*50)==0 or i+1==total or time.time()>=cfg['train_stop']:
                    atomic(checkpoint(epoch,i+1,history,best_score,bad,batch,loss_sum,loss_n),LAST)
                if time.time()>=cfg['train_stop']:break
        if not loss_n:break
        table=proxy(min(batch,4));s=table['joint']['proxy'];delta=s-table['via']['proxy']
        row=dict(epoch=epoch+1,loss=loss_sum/loss_n,validation=table,delta_proxy=delta,seconds=time.time()-t0,
                 trained_batches=loss_n,expected_batches=total)
        history.append(row)
        print(json.dumps(row),flush=True)
        # Significant-progress patience rather than noisy raw loss.
        prev=max([r['validation']['joint']['proxy'] for r in history[:-1]],default=-1.)
        if s>best_score:
            best_score=s
            atomic(dict(model=joint.state_dict(),epoch=epoch+1,score=s,config_id=cfg['config_id'],parent_sha256=PARENT_HASH),BEST)
        if epoch==5 or s>prev+.0005:bad=0
        else:bad+=1
        atomic(checkpoint(epoch+1,0,history,best_score,bad,batch,0.,0),LAST)
        js(history,OUT/'history.json')
        cursor=0;loss_sum=0.;loss_n=0
        if epoch>=5 and bad>=5:
            stop_reason='early_stop_patience_5';break
        if epoch>=7 and best_score<table['via']['proxy']-.015 and bad>=3:
            stop_reason='no_recovery_vs_via';break
        if time.time()+max(900,(time.time()-t0)*.8)>=cfg['train_stop']:
            stop_reason='time_budget';break
    assert sha(WEIGHT)==PARENT_HASH
    js(dict(reason=stop_reason,history=history,best_score=best_score),OUT/'stop_reason.json')
    if not BEST.exists():
        raise RuntimeError('No validated checkpoint yet; rerun before deadline or retain original ViA.')
elif sys.argv[2]=='infer':
    ck=torch.load(BEST,map_location='cpu',weights_only=True)
    assert ck['config_id']==cfg['config_id'] and ck['parent_sha256']==PARENT_HASH
    joint.load_state_dict(ck['model']);del ck
    dest=OUT/'joint_dets';dest.mkdir(exist_ok=True)
    for s in cfg['seqs']:
        fp=dest/(s+'.txt')
        if fp.exists():continue
        items=[{'seq':s,'frame':i+1,'path':str(p)} for i,p in enumerate(sorted((Path(cfg['img'])/s).glob('*.jpg'),key=lambda p:int(p.stem)))]
        assert len(items)==cfg['lengths'][s]
        rows=[]
        for it,p in infer(items,1):
            if len(p):rows.append(np.c_[np.full(len(p),it['frame']),p])
        a=np.vstack(rows) if rows else np.empty((0,6))
        tmp=fp.with_suffix('.partial');np.savetxt(tmp,a,delimiter=',',fmt=['%d','%.4f','%.4f','%.4f','%.4f','%.6f']);tmp.replace(fp)
        print(s,len(a),flush=True)
else:raise ValueError(sys.argv[2])
