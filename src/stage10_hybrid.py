"""Matched Stage 10 fusion experiments. No test arrays read. Epoch checkpoints."""
from pathlib import Path
import argparse, math, tempfile, time, platform
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
import stage9_cnn as s9
from cnn_model import PairedCNN, encode_pair
from hybrid_model import HybridCNN, MODES

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
USED = [0,2,3,5]
NAMES = ['benign_ref_logp_per_base','benign_alt_logp_per_base','benign_delta_logp',
         'pathogenic_ref_logp_per_base','pathogenic_alt_logp_per_base','pathogenic_delta_logp']
sha, checked, read_json, write_json = s9.sha, s9.checked, s9.read_json, s9.write_json

class Data:
    def __init__(self, root):
        self.root = root
        self.base = s9.Data(root)
        self.indices = self.base.indices
        self.identity = dict(self.base.identity)
        enc = root/'data/processed/encoded'; feat = root/'data/processed/hmm_features'
        m = read_json(enc/'encoding_manifest.json'); fm = read_json(feat/'feature_manifest.json')
        cm = read_json(root/'reports/stage8/evaluation/classifier_manifest.json')
        fh = sha(feat/'feature_manifest.json')
        if (fm['encoding_manifest_sha256'] != self.identity['encoding_manifest_sha256'] or
            fm['fit_manifest_sha256'] != self.identity['fit_manifest_sha256'] or
            cm['feature_manifest_sha256'] != fh or fm['feature_names'] != NAMES or
            fm['classifier_columns'] != USED or fm['test_processed'] is not False):
            raise RuntimeError('HMM provenance mismatch')
        self.identity['hmm_feature_manifest_sha256'] = fh
        self.hmm = {}
        for split in ('train','validation'):
            spec = fm['splits'][split]; n = len(self.base.arrays[split]['labels'])
            if spec['source_rows_sha256'] != m['splits'][split]['files']['source_rows']['sha256']:
                raise RuntimeError('HMM source row mismatch')
            a = s9.load_array(feat/f'{split}.npy',spec)
            if a.shape != (n,6) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise RuntimeError('HMM array invalid')
            for j in (0,3):
                if not np.allclose((a[:,j+1].astype(float)-a[:,j])*201,a[:,j+2],atol=6e-5,rtol=0):
                    raise RuntimeError('HMM likelihood identity mismatch')
            self.hmm[split] = a
        # Only fitting pool, float64 accumulation; four columns fit comfortably in RAM.
        values = self.hmm['train'][self.indices][:,USED].astype(np.float64)
        self.mean = values.mean(axis=0).astype(np.float32)
        std = values.std(axis=0); self.scale = np.where(std<1e-8,1.,std).astype(np.float32)
        del values
        self.normalization = {'feature_names':[NAMES[i] for i in USED], 'mean':self.mean.tolist(),
                              'scale':self.scale.tolist(),'rows':len(self.indices)}
        rep = root/'reports/stage9/evaluation'
        if 'FINAL STATUS: PASS' not in (rep/'cnn_evaluation_report.txt').read_text().splitlines():
            raise RuntimeError('Stage 9 report must pass')
        selection = read_json(rep/'cnn_selection.json')
        if selection['test_evaluated'] is not False or any(selection.get(k)!=v for k,v in self.base.identity.items()):
            raise RuntimeError('Stage 9 selection provenance mismatch')
        folder = root/'artifacts/cnn/mutation'; summary = read_json(folder/'training_summary.json')
        if selection['models']['mutation'] != summary:
            raise RuntimeError('Stage 9 training summary mismatch')
        ck = s9.read_checkpoint(checked(folder/'best.pt',summary['best_sha256']))
        if (ck['mode']!='mutation' or ck['config']!=summary['config'] or ck['best_epoch']!=summary['best_epoch'] or
            any(ck['config'].get(k)!=v for k,v in self.base.identity.items()) or
            ck['config']['model_code_sha256']!=sha(Path(s9.__file__).with_name('cnn_model.py'))):
            raise RuntimeError('Pretrained CNN provenance mismatch')
        self.pretrained = ck['state_dict']
        self.identity.update(stage9_mutation_sha256=summary['best_sha256'],stage9_selection_sha256=sha(rep/'cnn_selection.json'))
        self.cache = {}
        print('HMM alignment, Stage 9 checkpoint and train-only normalization: PASS')

    def model(self,mode):
        s9.seed(0)
        return HybridCNN(mode,self.pretrained,self.mean,self.scale)

    def orders(self,split):
        return self.indices if split=='train' else np.arange(len(self.base.arrays[split]['labels']))

    def batches(self,split,batch,device,positions,frozen):
        a = self.base.arrays[split]; order = self.orders(split)
        for start in range(0,len(positions),batch):
            pos=positions[start:start+batch]; ix=order[pos]
            h=torch.from_numpy(self.hmm[split][ix][:,USED].copy()).to(device)
            y=torch.from_numpy(a['labels'][ix].astype(np.float32)).to(device)
            if frozen:
                x=torch.from_numpy(self.cache[split][pos].copy()).to(device)
            else:
                x=encode_pair(torch.from_numpy(a['reference'][ix].copy()),torch.from_numpy(a['alternate'][ix].copy()),'mutation').to(device)
            yield x,h,y

    def cache_identity(self):
        return {**self.identity,'cnn_code_sha256':sha(Path(s9.__file__).with_name('cnn_model.py')),
                'hybrid_code_sha256':sha(Path(__file__).with_name('hybrid_model.py'))}

    def prepare(self,run_root,batch,device):
        folder=run_root/'data/processed/stage10_embeddings'
        if folder.exists():
            self.load_cache(run_root); print('Existing verified embedding cache reused'); return
        folder.parent.mkdir(parents=True,exist_ok=True)
        encoder=self.model('frozen_cnn').to(device).eval()
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            out=Path(tmp)/'stage10_embeddings'; out.mkdir()
            meta={'identity':self.cache_identity(),'device':str(device),'torch_version':str(torch.__version__),'splits':{},'test_processed':False}
            with torch.inference_mode():
                for split in ('train','validation'):
                    order=self.orders(split); n=len(order); path=out/f'{split}.npy'
                    arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,96))
                    offset=0
                    for step,(x,_) in enumerate(self.base.batches(split,batch,'mutation',device,order),1):
                        h=encoder.embedding(x).cpu().numpy()
                        if not np.isfinite(h).all(): raise RuntimeError('Nonfinite embedding')
                        arr[offset:offset+len(h)]=h; offset+=len(h)
                        if step%500==0: print(f'Caching {split}: {offset:,}/{n:,}',flush=True)
                    if offset!=n: raise RuntimeError('Cache row mismatch')
                    arr.flush(); del arr
                    meta['splits'][split]={'sha256':sha(path),'shape':[n,96],'dtype':'float32'}
                    print(f'Cached {split}: {n:,} x 96')
            write_json(out/'manifest.json',meta)
            if folder.exists(): raise RuntimeError('Cache appeared during preparation')
            out.rename(folder)
        self.load_cache(run_root)

    def load_cache(self,run_root):
        folder=run_root/'data/processed/stage10_embeddings'; meta=read_json(folder/'manifest.json')
        if meta['identity']!=self.cache_identity() or meta['test_processed'] is not False: raise RuntimeError('Cache identity mismatch')
        self.cache_hash=sha(folder/'manifest.json')
        for split in ('train','validation'):
            a=s9.load_array(folder/f'{split}.npy',meta['splits'][split])
            if a.shape!=(len(self.orders(split)),96) or a.dtype!=np.float32 or not np.isfinite(a).all(): raise RuntimeError('Cache invalid')
            self.cache[split]=a


def predict(model,x,h):
    return model.forward_embedding(x,h) if model.frozen else model(x,h)


def validation(data,model,device,batch):
    model.eval(); n=len(data.orders('validation')); scores=[]; loss=0.
    with torch.inference_mode():
        for x,h,y in data.batches('validation',batch,device,np.arange(n),model.frozen):
            z=predict(model,x,h); loss+=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum').item()
            scores.append(torch.sigmoid(z).cpu().numpy())
    p=np.concatenate(scores); y=np.asarray(data.base.arrays['validation']['labels'])
    if not np.isfinite(p).all() or not math.isfinite(loss): raise RuntimeError('Nonfinite validation')
    return y,p,loss/n


def config_for(data,args):
    return {**data.identity,'mode':args.model,'batch':args.batch_size,'epochs':args.epochs,'patience':args.patience,
            'head_lr':args.lr,'encoder_lr':args.encoder_lr,'weight_decay':.0001,'min_delta':.0001,'seed':SEED,
            'normalization':data.normalization,'source_code_sha256':sha(Path(__file__)),
            'model_code_sha256':sha(Path(__file__).with_name('hybrid_model.py')),
            'stage9_code_sha256':sha(Path(s9.__file__)), 'cnn_code_sha256':sha(Path(s9.__file__).with_name('cnn_model.py')),
            'cache_sha256':data.cache_hash if args.model.startswith('frozen_') else None}


def train(data,run_root,args,device):
    mode=args.model; folder=run_root/'artifacts/hybrid'/mode; folder.mkdir(parents=True,exist_ok=True)
    path=folder/'checkpoint.pt'; summary=folder/'training_summary.json'; cfg=config_for(data,args)
    if path.exists()!=args.resume: raise RuntimeError('Existing checkpoint requires --resume; resume requires an existing checkpoint')
    if not args.resume and any((folder/f).exists() for f in ['best.pt','training_summary.json','history.csv']): raise RuntimeError('Existing outputs; back up directory')
    model=data.model(mode).to(device)
    groups=[{'params':model.head.parameters(),'lr':args.lr}]
    if not model.frozen: groups.append({'params':model.conv.parameters(),'lr':args.encoder_lr})
    opt=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay']); weights=torch.tensor(data.base.weights,dtype=torch.float32,device=device)
    history=[]; best_ap=-1.; best_state=None; best_epoch=0; stale=0; anchor=-1.; start_epoch=1
    if args.resume:
        ck=s9.read_checkpoint(path)
        if ck['config']!=cfg: raise RuntimeError('Resume configuration, source or cache changed')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        history=ck['history']; best_ap=ck['best_ap']; best_state=ck['best_state']; best_epoch=ck['best_epoch']; stale=ck['stale']; anchor=ck['anchor']; start_epoch=ck['epoch']+1
        print(f'Resuming {mode} after epoch {start_epoch-1}')
    print(f'{mode}: trainable parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    for epoch in range(start_epoch,args.epochs+1):
        if stale>=args.patience: break
        s9.seed(epoch); model.train(); pos=np.random.default_rng(SEED+epoch).permutation(len(data.indices)); total=0.; start=time.perf_counter()
        for step,(x,h,y) in enumerate(data.batches('train',args.batch_size,device,pos,model.frozen),1):
            opt.zero_grad(set_to_none=True); loss=s9.loss_fn(predict(model,x,h),y,weights)
            if not torch.isfinite(loss).item(): raise RuntimeError('Nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step(); total+=loss.item()*len(y)
            if step%500==0: print(f'Epoch {epoch}, batch {step}/{math.ceil(len(pos)/args.batch_size)}',flush=True)
        y,p,vl=validation(data,model,device,args.batch_size); ap=float(average_precision_score(y,p)); auc=float(roc_auc_score(y,p))
        history.append(dict(epoch=epoch,train_weighted_bce=total/len(pos),validation_unweighted_bce=vl,validation_ap=ap,validation_roc_auc=auc,seconds=time.perf_counter()-start,device=str(device),torch_version=str(torch.__version__)))
        if ap>best_ap: best_ap=ap; best_epoch=epoch; best_state=s9.cpu_state(model)
        if ap>anchor+cfg['min_delta']: anchor=ap; stale=0
        else: stale+=1
        s9.atomic_save(dict(config=cfg,epoch=epoch,model=s9.cpu_state(model),optimizer=opt.state_dict(),history=history,best_ap=best_ap,best_epoch=best_epoch,best_state=best_state,stale=stale,anchor=anchor),path)
        print(f'Epoch {epoch}: train BCE={total/len(pos):.6f} | val AP={ap:.6f} | val AUC={auc:.6f} | stale={stale}',flush=True)
    if best_state is None: raise RuntimeError('No trained epochs')
    if model.frozen:
        for key,value in best_state.items():
            if key.startswith('conv.') and not torch.equal(value,data.pretrained[key]): raise RuntimeError('Frozen encoder changed')
    s9.atomic_save(dict(mode=mode,config=cfg,state_dict=best_state,best_epoch=best_epoch),folder/'best.pt')
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    write_json(summary,dict(config=cfg,best_epoch=best_epoch,best_validation_ap=best_ap,epochs_completed=len(history),best_sha256=sha(folder/'best.pt'),history_sha256=sha(folder/'history.csv'),checkpoint_sha256=sha(path),python=platform.python_version(),torch_version=str(torch.__version__),test_evaluated=False))
    print(f'{mode}: best epoch={best_epoch}; best validation AP={best_ap:.6f}\nFINAL TRAINING STATUS: PASS')


def evaluate(data,run_root,batch,device):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=run_root/'reports/stage10/evaluation'; out.mkdir(parents=True,exist_ok=True)
    report=out/'hybrid_evaluation_report.txt'; report.unlink(missing_ok=True)
    rows=[]; predictions={}; summaries={}; common=[]
    for mode in MODES:
        folder=run_root/'artifacts/hybrid'/mode; sm=read_json(folder/'training_summary.json'); cfg=sm['config']
        ck=s9.read_checkpoint(checked(folder/'best.pt',sm['best_sha256']))
        from types import SimpleNamespace
        expected=config_for(data,SimpleNamespace(model=mode,batch_size=cfg['batch'],epochs=cfg['epochs'],patience=cfg['patience'],lr=cfg['head_lr'],encoder_lr=cfg['encoder_lr']))
        if cfg!=expected or ck['config']!=cfg or ck['mode']!=mode or ck['best_epoch']!=sm['best_epoch'] or sm['test_evaluated'] is not False: raise RuntimeError('Checkpoint provenance mismatch')
        common.append({k:v for k,v in cfg.items() if k not in ('mode','cache_sha256')})
        model=data.model(mode).to(device); model.load_state_dict(ck['state_dict'],strict=True)
        y,p,_=validation(data,model,device,batch); cut=s9.threshold(y,p); predictions[mode]=p; summaries[mode]=sm
        for op,t in [('default',.5),('selected',cut)]: rows.append(dict(model=mode,operating_point=op,training_rows=len(data.indices),best_epoch=sm['best_epoch'],**s9.metrics(y,p,t)))
        np.savez_compressed(folder/'validation_scores.npz',scores=p,source_rows=data.base.arrays['validation']['source_rows'])
        hist=pd.read_csv(checked(folder/'history.csv',sm['history_sha256'])); hist.to_csv(out/f'{mode}_history.csv',index=False)
        fig,ax=plt.subplots(figsize=(6,4)); ax.plot(hist.epoch,hist.validation_ap,marker='o'); ax.axvline(sm['best_epoch'],linestyle='--'); ax.set(xlabel='Epoch',ylabel='Validation AP',title=mode); fig.tight_layout(); fig.savefig(out/f'{mode}_learning.png',dpi=140); plt.close(fig)
        r=rows[-1]; matrix=np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]])
        fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(matrix,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign','Pathogenic'],yticklabels=['Benign','Pathogenic'],xlabel='Predicted',ylabel='Actual',title=mode)
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{mode}_confusion.png',dpi=140); plt.close(fig)
        print(f'{mode}: validation AP={r["average_precision"]:.6f}; AUC={r["roc_auc"]:.6f}')
    if any(c!=common[0] for c in common[1:]): raise RuntimeError('Ablation configurations not matched')
    df=pd.DataFrame(rows); df.to_csv(out/'all_validation_metrics.csv',index=False)
    selected=df[df.operating_point=='selected'].sort_values(['average_precision','roc_auc','model'],ascending=[False,False,True]); selected.to_csv(out/'model_comparison.csv',index=False)
    ap=selected.set_index('model').average_precision
    diffs={'frozen_hmm_gain':float(ap.frozen_hybrid-ap.frozen_cnn),'joint_hmm_gain':float(ap.joint_hybrid-ap.joint_cnn),'hybrid_finetuning_gain':float(ap.joint_hybrid-ap.frozen_hybrid),'cnn_finetuning_gain':float(ap.joint_cnn-ap.frozen_cnn)}
    pd.DataFrame([{'comparison':k,'delta_ap':v} for k,v in diffs.items()]).to_csv(out/'ablation_differences.csv',index=False)
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(7,5))
        for mode,p in predictions.items():
            if kind=='roc': x,v,_=roc_curve(y,p); ax.plot(x,v,label=f'{mode} AUC={roc_auc_score(y,p):.4f}')
            else: v,x,_=precision_recall_curve(y,p); ax.step(x,v,where='post',label=f'{mode} AP={average_precision_score(y,p):.4f}')
        if kind=='roc': ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else: ax.axhline(y.mean(),linestyle='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'{kind}_curves.png',dpi=160); plt.close(fig)
    hybrids=selected[selected.model.str.endswith('_hybrid')]
    write_json(out/'hybrid_selection.json',{**data.identity,'primary_metric':'average_precision','best_overall':selected.iloc[0]['model'],'best_hybrid':hybrids.iloc[0]['model'],'thresholds':{r['model']:r['threshold'] for r in selected.to_dict('records')},'normalization':data.normalization,'ablation_differences':diffs,'models':summaries,'test_evaluated':False})
    text='\n'.join(['STAGE 10 — HYBRID VALIDATION EVALUATION',f'Matched fitting rows: {len(data.indices):,}',f'Validation rows: {len(y):,}',f'Validation prevalence: {y.mean():.6f}',selected[['model','average_precision','roc_auc','balanced_accuracy','precision','recall','f1','mcc']].to_string(index=False,float_format=lambda x:f'{x:.6f}'),*[f'{k}: {v:+.6f}' for k,v in diffs.items()],f'Best overall: {selected.iloc[0]["model"]}',f'Best hybrid: {hybrids.iloc[0]["model"]}','Validation-selected thresholds are exploratory.','Test dataset evaluated: NO','FINAL STATUS: PASS',''])
    report.write_text(text); print(text)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('step',choices=['check','prepare','train','evaluate']); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--run-root',type=Path); p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto'); p.add_argument('--model',choices=MODES,default='frozen_cnn'); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--epochs',type=int,default=8); p.add_argument('--patience',type=int,default=3); p.add_argument('--lr',type=float,default=.001); p.add_argument('--encoder-lr',type=float,default=.0001); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if min(a.batch_size,a.epochs,a.patience)<1 or any(not math.isfinite(v) or v<=0 for v in (a.lr,a.encoder_lr)): p.error('Invalid hyperparameters')
    torch.set_num_threads(4); device=s9.device_for(a.device); print(f'PyTorch {torch.__version__} | device: {device}')
    data=Data(a.root); run=a.run_root or a.root
    if a.step=='check':
        for mode in MODES:
            model=data.model(mode).to(device); x=torch.zeros(2,13,201,device=device); h=torch.ones(2,4,device=device); loss=model(x,h).sum(); loss.backward()
            if not torch.isfinite(loss).item(): raise RuntimeError('Device check failed')
        print('Device forward/backward: PASS | FINAL CHECK STATUS: PASS')
    elif a.step=='prepare': data.prepare(run,a.batch_size,device); print('FINAL CACHE STATUS: PASS')
    elif a.step=='train':
        if a.model.startswith('frozen_'): data.load_cache(run)
        train(data,run,a,device)
    else: data.load_cache(run); evaluate(data,run,a.batch_size,device)

if __name__=='__main__': main()
