"""Frozen V4 + selective appearance tracker for cached detections and embeddings.

The compatibility patches exactly reproduce the final research-run association logic.
Run via python -m tir_jde.trackers.final_selective --help.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

def build_runner(source, base):
    # Patch a disposable copy; preserve the original tracker package.
    PATCH=base/'sb_adaptive_v4'
    shutil.copytree(source,PATCH,dirs_exist_ok=True)
    cost_file=PATCH/'costs.py'
    src=cost_file.read_text()
    needle='return 1.0 - np.exp(-np.sqrt(d2) / C)'
    assert src.count(needle)==1
    replacement='''import os
    alpha = float(os.environ.get("NWD_SIZE_ALPHA", "0"))
    if alpha != 0:
        sa = np.sqrt(np.maximum(A[:, 2]*A[:, 3], 1e-6))
        sb = np.sqrt(np.maximum(B[:, 2]*B[:, 3], 1e-6))
        size = np.sqrt(sa[:, None]*sb[None, :])
        C = C * np.clip((size/8.0)**alpha, .65, 1.5)
    return 1.0 - np.exp(-np.sqrt(d2) / C)'''
    cost_file.write_text(src.replace(needle,replacement))
    track_file=PATCH/'track.py'
    src=track_file.read_text()
    needle='rows = rows[dets[rows, 5] > a.conf_thres] if len(rows) else rows'
    assert src.count(needle)==1
    replacement='''if len(rows):
                    # Dets: frame, x1, y1, x2, y2, confidence.
                    offset = float(os.environ.get("TINY_CONF_OFFSET", "0"))
                    if offset == 0:
                        rows = rows[dets[rows, 5] > a.conf_thres]
                    else:
                        box = dets[rows, 1:5]
                        sz = np.sqrt(np.maximum((box[:,2]-box[:,0])*(box[:,3]-box[:,1]), 0))
                        # Full effect at <=8px; zero at 16px.
                        weight = np.clip((16.0-sz)/8.0, 0., 1.)
                        threshold = np.clip(a.conf_thres + offset*weight, a.track_low_thresh, .95)
                        rows = rows[dets[rows, 5] > threshold]'''
    track_file.write_text(src.replace(needle,replacement))
    compile(cost_file.read_text(),str(cost_file),'exec')
    compile(track_file.read_text(),str(track_file),'exec')
    spec=importlib.util.spec_from_file_location('sbapi_v4',PATCH/'api.py')
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    # Runner uses the copied track.py.
    os.environ.pop('TRACK_SCRIPT',None)

    # First-frame initialization must not discard an official seed purely due to area.
    # The validated area filter remains unchanged for all later frames.
    src=track_file.read_text()
    needle='if w * h > a.min_box_area:'
    assert src.count(needle)==1
    track_file.write_text(src.replace(needle,'if f == 1 or w * h > a.min_box_area:'))
    compile(track_file.read_text(),str(track_file),'exec')
    SAFE=base/'sb_adaptive_selective_joint_v1'
    shutil.copytree(PATCH,SAFE,dirs_exist_ok=True)
    xp=SAFE/'extras.py'
    s=xp.read_text()
    start=s.index('        def _fuse_r(tracker, pos, emb, detections):')
    end=s.index('        MB._fuse_r = _fuse_r',start)
    NEW="""        mode=os.environ.get("SEL_MODE","adaptive")
        margin=float(os.environ.get("SEL_MARGIN",".10"))
        strength=float(os.environ.get("SEL_STRENGTH",".20"))
        STATS.setdefault("selective_pairs",0)
        STATS.setdefault("selective_changed",0)
        STATS.setdefault("selective_weight_sum",0.)

        def _feat(v):
            if v is None:return None
            a=np.asarray(v,dtype=np.float32)
            if a.shape!=(128,) or not np.isfinite(a).all():return None
            norm=float(np.linalg.norm(a))
            return a/norm if norm>1e-8 else None

        def _fuse_r(tracker,pos,emb,tracks,detections,img):
            STATS["r_calls"]+=1
            hist=tracker.__dict__.setdefault("_sel_hist",[])
            scores=np.array([d.score for d in detections],float)
            if len(hist)>=warm:
                lo,hi=np.percentile(hist,[10,90])
                qs=np.clip((scores-lo)/(hi-lo+1e-6),0.,1.)
            else:qs=np.full(len(scores),.5)
            if tracker.frame_id>1:
                hist.extend(scores.tolist())
                # Bound online score memory; never use future frames.
                if len(hist)>4096:del hist[:-4096]
            if pos.size==0:return pos
            tf=[_feat(t.smooth_feat) for t in tracks]
            df=[_feat(d.curr_feat) for d in detections]
            tv=np.array([v is not None for v in tf])
            dv=np.array([v is not None for v in df])
            tr=np.stack([v if v is not None else np.zeros(128,np.float32) for v in tf])
            dt=np.stack([v if v is not None else np.zeros(128,np.float32) for v in df])
            sim=np.clip(tr@dt.T,-1.,1.)
            threshold=tracker.args.match_thresh
            allowed=np.isfinite(pos)&(pos<=threshold)&tv[:,None]&dv[None,:]
            masked=np.where(allowed,pos,np.inf)
            rn=allowed&(pos<=masked.min(1,keepdims=True)+margin)
            cn=allowed&(pos<=masked.min(0,keepdims=True)+margin)
            # Only actual competing near-motion candidates, rather than all geometrical matches.
            active=(rn&(rn.sum(1,keepdims=True)>=2))|(cn&(cn.sum(0,keepdims=True)>=2))
            if not active.any():return pos
            appearance=(1.-sim)*.5
            area=np.array([max(0.,d.tlwh[2]*d.tlwh[3]) for d in detections])
            qa=np.clip(np.log1p(area)/np.log1p(a90),0.,1.)
            if mode=="tie":
                weights=np.full(pos.shape,strength)
            elif mode=="adaptive":
                weights=np.broadcast_to(strength*np.sqrt(qa*qs)[None,:],pos.shape)
            else:raise ValueError(mode)
            # Center the appearance cost locally, so it only reorders ambiguous candidates;
            # do not systematically lower all assignment costs.
            total=(appearance*active).sum(1,keepdims=True)
            center=np.divide(total,active.sum(1,keepdims=True),out=np.zeros_like(total),where=active.sum(1,keepdims=True)>0)
            # A column-only conflict may have one candidate per row; center by column then.
            ct=(appearance*active).sum(0,keepdims=True)
            cc=np.divide(ct,active.sum(0,keepdims=True),out=np.zeros_like(ct),where=active.sum(0,keepdims=True)>0)
            center=np.where(active.sum(1,keepdims=True)>=2,center,cc)
            corrected=np.clip(pos+weights*(appearance-center),0.,threshold)
            out=np.where(active,corrected,pos)
            STATS["selective_pairs"]+=int(active.sum())
            STATS["selective_changed"]+=int(np.count_nonzero(active&(np.abs(out-pos)>1e-7)))
            STATS["selective_weight_sum"]+=float(weights[active].sum())
            assert np.array_equal(out[~active],pos[~active])
            return out

"""
    s=s[:start]+NEW+s[end:]
    old='_fuse_r(self, ious_dists, emb_dists, detections)'
    assert s.count(old)==1
    s=s.replace(old,'_fuse_r(self, ious_dists, emb_dists, strack_pool, detections, img)')
    compile(s,str(xp),'exec')
    xp.write_text(s)
    spec=importlib.util.spec_from_file_location('sbapi_selective',SAFE/'api.py')
    api_sel=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_sel)
    print('Selective association ready')
    api_file=SAFE/'api.py'
    a=api_file.read_text()
    a=a.replace('stats = json.loads(lines[-1].split(" ", 1)[1]) if lines else {}',
                'stats = json.loads(lines[-1].split(" ", 1)[1]) if lines else {}\n    if not lines: raise RuntimeError("PATCH_STATS missing")')
    needle='if emb_dir is not None and stats.get("emb_calls", 0) == 0:'
    assert a.count(needle)==1
    a=a.replace(needle,'if len(seqs) != 1 and emb_dir is not None and stats.get("emb_calls", 0) == 0:')
    needle='if part in need and stats.get(need[part], 0) == 0:'
    assert a.count(needle)==1
    a=a.replace(needle,'if len(seqs) != 1 and part in need and stats.get(need[part], 0) == 0:')
    compile(a,str(api_file),'exec')
    api_file.write_text(a)
    spec=importlib.util.spec_from_file_location('sbapi_selective_official',api_file)
    api_sel=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_sel)
    return api_sel, SAFE

def read(path):
    a=np.loadtxt(path,delimiter=',',ndmin=2)
    assert a.shape[1]>=6 and np.isfinite(a[:,:6]).all() and (a[:,4:6]>0).all(),path
    assert (a[:,:2]==np.floor(a[:,:2])).all() and (a[:,0]>=1).all(),path
    assert not pd.DataFrame(a[:,:2]).duplicated().any(),path
    return a[np.argsort(a[:,0],kind='stable')]

def calibrate(pred):
    if not len(pred):return pred.copy(),np.ones(2)
    out=pred.copy()
    ref={int(r[1]):r[4:6] for r in pred[pred[:,0]==1]}
    by_id={}
    scale=np.ones(2)
    ends=np.r_[0,np.flatnonzero(np.diff(pred[:,0]))+1,len(pred)]
    for start,stop in zip(ends[:-1],ends[1:]):
        frame=out[start:stop]
        f=frame[0,0]
        if f<=1: continue
        if f<=12:
            for r in frame:
                i=int(r[1])
                if i in ref:
                    by_id.setdefault(i,[]).append(np.log(ref[i]/r[4:6]))
            ratios=[np.median(a,axis=0) for a in by_id.values() if len(a)>=3]
            if len(ratios)>=4:
                shift=np.median(ratios,axis=0)
                scale=np.exp(.70*np.clip(shift,-.45,0.)) if np.all(shift < -.08) else np.ones(2)
        if np.any(scale!=1):
            frame[:,2:4]+=frame[:,4:6]*(1-scale)/2
            frame[:,4:6]*=scale
            frame[:,2:6]=np.round(frame[:,2:6],2)
    assert (out[:,4:6]>0).all()
    return out,scale
from collections import defaultdict
def groups(a):
    b=a[np.lexsort((a[:,0],a[:,1]))]
    return np.split(b,np.flatnonzero(np.diff(b[:,1]))+1)
def velocity(t):
    return (t[-1,:2]-t[0,:2])/(t[-1,4]-t[0,4])
def state(t):
    return np.c_[t[:,2:4]+t[:,4:6]/2,np.log(t[:,4:6]),t[:,0]]
def stitch(a,limit,gate):
    tracks=groups(a)
    start,end={},{}
    for t in tracks:
        if len(t)<4: continue
        z=state(t)
        if z[3,4]-z[0,4]<=5: start[t[0,1]]=(z[0],velocity(z[:4]))
        if z[-1,4]-z[-4,4]<=5: end[t[0,1]]=(z[-1],velocity(z[-4:]))
    left,right=defaultdict(list),defaultdict(list)
    for i,(u,v) in end.items():
        for j,(w,h) in start.items():
            dt=w[4]-u[4]
            if not 1<=dt<=limit+1: continue
            ds=np.max(abs(w[2:4]-u[2:4]))
            if ds>np.log(1.6): continue
            size=np.exp((u[2:4]+w[2:4])/2)
            d=w[:2]-u[:2]
            cost=(np.linalg.norm((d-v*dt)/size)+np.linalg.norm((d-h*dt)/size))/(2*np.sqrt(dt))+ds
            if cost<=gate:
                left[i].append((cost,j))
                right[j].append((cost,i))
    def best(x):
        x=sorted(x)
        if len(x)==1 or x[1][0]-x[0][0]>.15:return x[0][1]
    parent={}
    for i,c in left.items():
        j=best(c)
        if j is not None and best(right[j])==i:parent[j]=i
    for t in tracks:
        i=t[0,1]
        while i in parent:i=parent[i]
        t[:,1]=i
    return np.vstack(tracks)

def post(a,link,gate,gap,smooth):
    if not len(a) or not (link or gap or smooth):return a
    if link:a=stitch(a,link,gate)
    boxes=defaultdict(list)
    result=[]
    if gap:
        for r in a:boxes[r[0]].append(r[2:6])
    for t in groups(a):
        z=state(t)
        dt=np.diff(t[:,0])
        if smooth and len(t)>2:
            idx=np.where((dt[:-1]==1)&(dt[1:]==1))[0]+1
            idx=idx[t[idx,0]>1]
            med=np.median(np.stack([z[idx+i,2:4] for i in (-1,0,1)]),axis=0)
            z[idx,2:4]+=smooth*(med-z[idx,2:4])
            t[idx,4:6]=np.exp(z[idx,2:4])
            t[idx,2:4]=z[idx,:2]-t[idx,4:6]/2
        result.append(t)
        for j in np.where((dt>1)&(dt<=gap+1))[0]:
            u,w=z[j:j+2]
            size=np.exp((u[2:4]+w[2:4])/2)
            if np.max(abs(w[2:4]-u[2:4]))>np.log(1.5):continue
            v=(w[:2]-u[:2])/dt[j]
            if np.linalg.norm(v/size)>.75:continue
            if dt[j]>4:
                if j<2 or j+3>=len(t) or dt[j-2:j].sum()+dt[j+1:j+3].sum()!=4:continue
                if any(np.linalg.norm((velocity(seg)-v)/size)>.4 for seg in (z[j-2:j+1],z[j+1:j+4])):continue
            for k in range(1,int(dt[j])):
                p=u+(w-u)*k/dt[j]
                r=t[j].copy()
                r[0]+=k
                r[4:6]=np.exp(p[2:4])
                r[2:4]=p[:2]-r[4:6]/2
                r[6]=min(t[j,6],t[j+1,6])
                others=boxes[r[0]]
                if others:
                    b=np.array(others)
                    wh=np.maximum(0,np.minimum(b[:,:2]+b[:,2:],r[2:4]+r[4:6])-np.maximum(b[:,:2],r[2:4]))
                    inter=wh.prod(axis=1)
                    if np.any(inter/(b[:,2:].prod(axis=1)+r[4:6].prod()-inter)>.3):continue
                others.append(r[2:6])
                result.append(r[None])
    b=np.vstack(result)
    b=b[np.lexsort((b[:,1],b[:,0]))]
    assert not pd.DataFrame(b[:,:2]).duplicated().any()
    return b
def args_for(p):
    return dict(cmc='sparseOptFlow',cost_mode='nwd',nwd_c=p['c'],match_thresh=p['match'],coast_k=0,
        extras='cmcgate,akf,oru',
        extras_env={'AKF_CMAX':p['akf_cmax'],'CMC_MIN_INLIER':p['cmc_min'],
                    'NWD_SIZE_ALPHA':p['alpha'],'TINY_CONF_OFFSET':p['tiny']},
        extra=['--conf_thres',str(p['conf']),'--track_high_thresh',str(p['high']),
               '--track_low_thresh','0.05','--new_track_thresh',str(p['new']),
               '--track_buffer',str(p['buffer']),'--min_box_area',str(p['area']),
               '--kf_q','1.0','--kf_r','1.0'])
def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)
# MOT output verification and bijective remap from tracker IDs to official first-frame IDs.
def mot_read(path):
    if not path.stat().st_size:return np.empty((0,10))
    a=np.loadtxt(path,delimiter=',',ndmin=2)
    assert a.shape[1]==10 and np.isfinite(a).all(),path
    return a
def verify(a,seq,lengths,first):
    assert a.shape[1]==10 and np.isfinite(a).all()
    assert (a[:,:2]==np.floor(a[:,:2])).all()
    assert ((a[:,0]>=1)&(a[:,0]<=lengths[seq])).all()
    assert (a[:,4:6]>0).all() and not pd.DataFrame(a[:,:2]).duplicated().any()
    g=first[seq][:,:6];t=a[a[:,0]==1,:6]
    assert g.shape==t.shape, (seq,g.shape,t.shape)
    assert np.allclose(g[np.argsort(g[:,1])],t[np.argsort(t[:,1])],atol=1e-7,rtol=0),seq
def align_ids(a,g):
    t=a[a[:,0]==1]
    assert len(t)==len(g),(len(t),len(g))
    if len(g):
        cost=np.max(np.abs(t[:,None,2:6]-g[None,:,2:6]),axis=2)
        i,j=linear_sum_assignment(cost)
        assert np.max(cost[i,j])<=.011,('First-frame boxes differ',float(np.max(cost[i,j])))
        mapping={int(t[ii,1]):int(g[jj,1]) for ii,jj in zip(i,j)}
    else:mapping={}
    used=set(mapping.values())
    free=max(used|{0})+1
    for tid in sorted(set(a[:,1].astype(int))):
        if tid not in mapping:
            while free in used:free+=1
            mapping[tid]=free;used.add(free);free+=1
    out=a.copy()
    out[:,1]=[mapping[int(tid)] for tid in a[:,1]]
    # The exact public initialization boxes replace only their rounded tracker equivalents.
    rows=np.flatnonzero(out[:,0]==1)
    lookup={int(r[1]):r[:6] for r in g}
    for k in rows:out[k,:6]=lookup[int(out[k,1])]
    return out[np.lexsort((out[:,1],out[:,0]))]

P = dict(conf=.15, high=.1, new=.6, buffer=90, area=4, c=12., match=.85,
         alpha=.25, tiny=.015, akf_cmax=.95, cmc_min=.65)
POST = dict(link=25, gate=1., gap=30, smooth=.75)
A90=262.37237548828125
PATCH_SHA="ffaf28083c5b82dd21831be1a25fbec1aaba12f7d54bb52078f4a6874ce5d142"

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def selective_args(emb):
    opts=args_for(P)
    opts['emb_dir']=emb
    opts['extras']+=',r'  # compatibility hook name; adaptive r disabled by tie mode
    opts['extras_env'].update(R_A90=A90,R_MAX=.45,R_WARMUP=50,SEL_MODE='tie',SEL_MARGIN=.20,SEL_STRENGTH=.45)
    return opts

def seeds(path):
    a=np.loadtxt(path,delimiter=',',ndmin=2) if path.stat().st_size else np.empty((0,6))
    assert a.shape[1]>=6 and np.isfinite(a[:,:6]).all(),path
    assert (a[:,0]==1).all(),f"Only first-frame initialization is accepted: {path}"
    assert len(set(a[:,1]))==len(a) and (a[:,1]==np.floor(a[:,1])).all()
    assert (a[:,4:6]>0).all(),path
    return a[:,:6]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('dets','first_frame','images','embeddings','sb_root','out'):
        ap.add_argument('--'+key.replace('_','-'),required=True,type=Path)
    ap.add_argument('--sequences',required=True,type=Path,help='Text file of sequence names, in image-folder naming convention')
    args=ap.parse_args()
    seqs=args.sequences.read_text().split()
    assert len(seqs)==len(set(seqs)) and seqs
    for s in seqs:assert Path(s).name==s and s not in ('.','..')
    paths={k:getattr(args,k).resolve() for k in ('dets','first_frame','images','embeddings','sb_root','out')}
    dets,seed_dir,images,emb,sb,out=(paths[k] for k in ('dets','first_frame','images','embeddings','sb_root','out'))
    out.mkdir(parents=True,exist_ok=True)
    tracks=out/'tracks';tracks.mkdir(exist_ok=True)
    receipts=out/'receipts';receipts.mkdir(exist_ok=True)
    first={};lengths={}
    with tempfile.TemporaryDirectory() as base:
        base=Path(base)
        api,safe=build_runner(Path(__file__).resolve().parent/'sb',base)
        assert sha(safe/'extras.py')==PATCH_SHA,'Unexpected base tracker or patch version'
        gtdir=base/'first_frame';gtdir.mkdir()
        config=dict(tracker=P,post=POST,mode='tie',strength=.45,margin=.20,
                    source={f.name:sha(f) for f in safe.glob('*.py')},seed_policy='first_frame_only')
        configfile=out/'config.json'
        if configfile.exists():assert json.loads(configfile.read_text())==config
        else:atomic(configfile,config)
        for seq in seqs:
            frames=sorted((images/seq).glob('*.jpg'))
            assert frames and [int(f.stem) for f in frames]==list(range(len(frames))),seq
            lengths[seq]=len(frames)
            first[seq]=seeds(seed_dir/(seq+'.txt'))
            gt=gtdir/(seq+'.txt')
            np.savetxt(gt,first[seq],delimiter=',',fmt=['%d','%d','%.10f','%.10f','%.10f','%.10f'])
            (gtdir/(seq+'.len')).write_text(str(lengths[seq]))
            dp=dets/(seq+'.txt');ep=emb/(seq+'.npz')
            a=np.loadtxt(dp,delimiter=',',ndmin=2) if dp.stat().st_size else np.empty((0,6))
            assert a.shape[1]==6 and np.isfinite(a).all()
            assert ((a[:,0]>=1)&(a[:,0]<=lengths[seq])&(a[:,0]==np.floor(a[:,0]))).all(),seq
            assert (a[:,3:5]>a[:,1:3]).all() and ((a[:,5]>=0)&(a[:,5]<=1)).all(),seq
            with np.load(ep,allow_pickle=False) as d:
                assert d['det_emb'].shape==(len(a),128) and d['gt1_emb'].shape==(len(first[seq]),128)
                assert np.isfinite(d['det_emb']).all() and np.isfinite(d['gt1_emb']).all()
            dest=tracks/(seq+'.txt');rp=receipts/(seq+'.json')
            # Hash every input that can change a resumed sequence.
            ih=hashlib.sha256()
            for f in frames:ih.update(bytes.fromhex(sha(f)))
            inputs=dict(det_sha256=sha(dp),emb_sha256=sha(ep),seed_sha256=sha(gt),images_sha256=ih.hexdigest())
            if dest.exists() and rp.exists():
                rec=json.loads(rp.read_text())
                if rec['inputs']==inputs and rec['sha256']==sha(dest):
                    verify(mot_read(dest),seq,lengths,first)
                    print('READY',seq,flush=True);continue
            ts=time.monotonic()
            rawdir=base/'raw'
            if rawdir.exists():shutil.rmtree(rawdir)
            stats=api.run_tracker(dets,gtdir,images,[seq],rawdir,str(sb),**selective_args(emb))
            a,scale=calibrate(mot_read(rawdir/(seq+'.txt')))
            a=align_ids(post(a,**POST),first[seq])
            verify(a,seq,lengths,first)
            tmp=dest.with_suffix('.partial')
            np.savetxt(tmp,a,delimiter=',',fmt=['%d','%d','%.10f','%.10f','%.10f','%.10f','%.6f','%d','%d','%d'])
            verify(mot_read(tmp),seq,lengths,first);tmp.replace(dest)
            atomic(rp,dict(inputs=inputs,sha256=sha(dest),frames=lengths[seq],rows=len(a),stats=stats,
                           calibration=scale.tolist(),seconds=round(time.monotonic()-ts,2)))
            print('DONE',seq,len(a),flush=True)
    audit={k:sum(json.loads((receipts/(s+'.json')).read_text())['stats'].get(k,0) for s in seqs)
           for k in ['emb_calls','r_calls','selective_pairs','selective_changed']}
    atomic(out/'tracker_audit.json',audit)
    print('Tracking complete:',out,audit)

if __name__=='__main__':
    main()
