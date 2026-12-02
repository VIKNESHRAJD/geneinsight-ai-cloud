"""Train matched paired CNNs; never read test arrays. Resume at epoch boundaries."""
from pathlib import Path
import argparse, hashlib, json, math, platform, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    roc_curve, confusion_matrix, matthews_corrcoef, accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score)
from cnn_model import PairedCNN, encode_pair, CHANNELS, WINDOW

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TOTAL = 1535029


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def checked(path, expected):
    if sha(path) != expected: raise RuntimeError(f'Checksum mismatch: {path}')
    return path


def read_json(path): return json.loads(Path(path).read_text())


def write_json(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def load_array(path, spec):
    x = np.load(checked(path, spec['sha256']), mmap_mode='r', allow_pickle=False)
    if list(x.shape) != spec['shape'] or str(x.dtype) != spec['dtype']:
        raise RuntimeError(f'Array specification mismatch: {path}')
    return x


class Data:
    def __init__(self, root):
        enc = root/'data/processed/encoded'; hmm = root/'artifacts/hmm'
        if 'FINAL STATUS: PASS' not in (enc/'verification_report.txt').read_text().splitlines():
            raise RuntimeError('Stage 6 verification must pass')
        if 'FINAL STATUS: PASS' not in (root/'reports/stage8/evaluation/hmm_evaluation_report.txt').read_text().splitlines():
            raise RuntimeError('Stage 8 evaluation must pass')
        mp = enc/'encoding_manifest.json'; fp = hmm/'fit_manifest.json'
        m = read_json(mp); f = read_json(fp)
        if (m['total_records'] != TOTAL or m['window_size'] != WINDOW or m['centre_index'] != 100 or
            m['nucleotide_mapping'] != dict(zip('ACGT', range(4)))):
            raise RuntimeError('Unexpected Stage 6 manifest')
        if f['encoding_manifest_sha256'] != sha(mp) or f['shared_training_groups'] != 0:
            raise RuntimeError('Stage 8 group provenance mismatch')
        cm = read_json(root/'reports/stage8/evaluation/classifier_manifest.json')
        if cm['encoding_manifest_sha256'] != sha(mp) or cm['fit_manifest_sha256'] != sha(fp) or cm['test_evaluated'] is not False:
            raise RuntimeError('Stage 8 classifier provenance mismatch')
        self.identity = {'encoding_manifest_sha256':sha(mp), 'fit_manifest_sha256':sha(fp),
                         'classifier_indices_sha256':f['files']['classifier_indices.npy']}
        self.arrays = {}
        for split in ('train','validation'):
            s = m['splits'][split]; a = {}
            for key in ('reference','alternate','labels','source_rows'):
                a[key] = load_array(enc/split/f'{key}.npy', s['files'][key])
            n = s['records']
            if (a['reference'].shape != (n,WINDOW) or a['alternate'].shape != (n,WINDOW) or
                a['labels'].shape != (n,) or a['source_rows'].shape != (n,) or
                not np.array_equal(np.unique(a['labels']), [0,1])):
                raise RuntimeError(f'Invalid arrays: {split}')
            for start in range(0,n,20000):
                r=a['reference'][start:start+20000]; t=a['alternate'][start:start+20000]; d=r!=t
                if np.any((r<0)|(r>3)) or np.any((t<0)|(t>3)) or not np.all(d[:,100]) or not np.all(d.sum(axis=1)==1):
                    raise RuntimeError(f'Invalid centred SNV: {split}, offset {start}')
            self.arrays[split] = a
        train = self.arrays['train']; n=len(train['labels'])
        idx = np.load(checked(hmm/'classifier_indices.npy', f['files']['classifier_indices.npy']), allow_pickle=False)
        pool = np.load(checked(hmm/'hmm_pool_indices.npy', f['files']['hmm_pool_indices.npy']), allow_pickle=False)
        for x in (idx,pool):
            if x.ndim!=1 or x.dtype.kind not in 'iu' or len(x)==0 or np.any(x<0) or np.any(x>=n):
                raise RuntimeError('Invalid fitting indices')
        if not np.array_equal(np.sort(np.concatenate([idx,pool])), np.arange(n)):
            raise RuntimeError('Fitting pools must partition train exactly')
        if len(idx)!=f['classifier_pool_rows'] or len(idx)!=cm['classifier_training_rows']:
            raise RuntimeError('Classifier fitting count mismatch')
        self.indices = idx.astype(np.int64, copy=False)
        self.counts = np.bincount(train['labels'][idx], minlength=2)
        if np.any(self.counts==0): raise RuntimeError('Missing fitting class')
        self.weights = len(idx)/(2*self.counts)
        print(f'Classifier fitting pool: {len(idx):,}; HMM pool excluded: {len(pool):,}')
        print(f'Validation records: {len(self.arrays["validation"]["labels"]):,}')
        print(f'Class counts: {self.counts.tolist()}; weights: {self.weights.tolist()}')
        print('Stage 8 group partition provenance: PASS | Test dataset read: NO')

    def batches(self, split, batch, mode, device, order):
        a = self.arrays[split]
        for start in range(0,len(order),batch):
            i=order[start:start+batch]
            # Encode on CPU (portable one_hot), transfer only the current float32 batch.
            r=torch.from_numpy(a['reference'][i].copy())
            t=torch.from_numpy(a['alternate'][i].copy())
            x=encode_pair(r,t,mode).to(device)
            y=torch.from_numpy(a['labels'][i].astype(np.float32)).to(device)
            yield x,y


def device_for(name):
    if name=='auto':
        name='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if name=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    return torch.device(name)


def seed(epoch):
    torch.manual_seed(SEED+epoch)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED+epoch)
    if torch.backends.mps.is_available() and hasattr(torch.mps,'manual_seed'): torch.mps.manual_seed(SEED+epoch)


def loss_fn(logits, y, weights):
    # Equivalent to class-weighted BCE, not calibrated probabilities.
    raw=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')
    return (raw*torch.where(y>0.5,weights[1],weights[0])).mean()


def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def read_checkpoint(path):
    # Only load checkpoints created by this project.
    return torch.load(path,map_location='cpu',weights_only=True)


def cpu_state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def validation(data, model, mode, device, batch):
    model.eval(); n=len(data.arrays['validation']['labels']); out=[]; total_loss=0.
    with torch.inference_mode():
        for x,y in data.batches('validation',batch,mode,device,np.arange(n)):
            z=model(x)
            total_loss+=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum').item()
            out.append(torch.sigmoid(z).cpu().numpy())
    p=np.concatenate(out); y=np.asarray(data.arrays['validation']['labels'])
    if not np.isfinite(p).all() or not math.isfinite(total_loss): raise RuntimeError('Non-finite validation outputs')
    return y,p,total_loss/n


def train(data, run_root, args, device):
    mode=args.model; folder=run_root/'artifacts/cnn'/mode; folder.mkdir(parents=True,exist_ok=True)
    path=folder/'checkpoint.pt'; complete=folder/'training_summary.json'
    config={'mode':mode,'batch':args.batch_size,'epochs':args.epochs,'patience':args.patience,
            'lr':args.lr,'weight_decay':0.0001,'seed':SEED,'min_delta':0.0001,
            'source_code_sha256':sha(Path(__file__)), 'model_code_sha256':sha(Path(__file__).with_name('cnn_model.py')),
            **data.identity}
    if path.exists() and not args.resume: raise RuntimeError(f'Checkpoint exists: {path}; use --resume')
    if args.resume and not path.exists(): raise RuntimeError('No checkpoint to resume')
    seed(0); model=PairedCNN(mode).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=config['weight_decay'])
    weights=torch.tensor(data.weights,dtype=torch.float32,device=device)
    history=[]; best_ap=-1.; best_state=None; best_epoch=0; stale=0; start_epoch=1; anchor=-1.
    if args.resume:
        ck=read_checkpoint(path)
        if ck['config']!=config: raise RuntimeError('Resume configuration or data/code checksum changed; use original arguments')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        history=ck['history']; best_ap=ck['best_ap']; best_state=ck['best_state']; best_epoch=ck['best_epoch']; stale=ck['stale']; anchor=ck['anchor']; start_epoch=ck['epoch']+1
        print(f'Resuming after epoch {start_epoch-1}; device={device}')
    print(f'{mode}: device={device}; parameters={sum(p.numel() for p in model.parameters()):,}')
    for epoch in range(start_epoch,args.epochs+1):
        if stale>=args.patience: break
        seed(epoch); model.train(); order=np.random.default_rng(SEED+epoch).permutation(data.indices)
        sum_loss=0.; start=time.perf_counter()
        for step,(x,y) in enumerate(data.batches('train',args.batch_size,mode,device,order),1):
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y,weights)
            if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            sum_loss+=loss.detach().item()*len(y)
            if step%500==0: print(f'  epoch {epoch}, batch {step}/{math.ceil(len(order)/args.batch_size)}',flush=True)
        y,p,vl=validation(data,model,mode,device,args.batch_size)
        ap=float(average_precision_score(y,p)); auc=float(roc_auc_score(y,p))
        row={'epoch':epoch,'train_weighted_bce':sum_loss/len(order),'validation_unweighted_bce':vl,
             'validation_ap':ap,'validation_roc_auc':auc,'seconds':time.perf_counter()-start,
             'device':str(device),'torch_version':str(torch.__version__)}
        history.append(row)
        if ap>best_ap: best_ap=ap; best_epoch=epoch; best_state=cpu_state(model)
        if ap>anchor+config['min_delta']: anchor=ap; stale=0
        else: stale+=1
        # One atomic checkpoint contains current optimizer AND best weights, avoiding inconsistent separate files.
        atomic_save({'config':config,'epoch':epoch,'model':cpu_state(model),'optimizer':opt.state_dict(),
                     'history':history,'best_ap':best_ap,'best_epoch':best_epoch,'best_state':best_state,
                     'stale':stale,'anchor':anchor},path)
        print(f'Epoch {epoch}: train BCE={row["train_weighted_bce"]:.6f} | val AP={ap:.6f} | val AUC={auc:.6f} | stale={stale}',flush=True)
    if best_state is None: raise RuntimeError('No trained epochs')
    atomic_save({'mode':mode,'state_dict':best_state,'config':config,'best_epoch':best_epoch},folder/'best.pt')
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    write_json(complete,{'config':config,'best_epoch':best_epoch,'best_validation_ap':best_ap,
                        'epochs_completed':len(history),'stopped_early':stale>=args.patience and len(history)<args.epochs,
                        'best_sha256':sha(folder/'best.pt'),'checkpoint_sha256':sha(path),
                        'history_sha256':sha(folder/'history.csv'),
                        'torch_version':str(torch.__version__),'device':str(device),'python':platform.python_version(),
                        'test_evaluated':False})
    print(f'{mode}: best epoch={best_epoch}; best validation AP={best_ap:.6f}')
    print('FINAL TRAINING STATUS: PASS')


def threshold(y,p):
    precision,recall,cut=precision_recall_curve(y,p)
    den=precision[:-1]+recall[:-1]; f=np.divide(2*precision[:-1]*recall[:-1],den,out=np.zeros_like(den),where=den>0)
    ix=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12)); return float(cut[ix[np.argmin(abs(cut[ix]-.5))]])


def metrics(y,p,t):
    pred=(p>=t).astype(np.uint8); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=float(t),average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
                specificity=float(tn/(tn+fp)),f1=float(f1_score(y,pred,zero_division=0)),mcc=float(matthews_corrcoef(y,pred)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def evaluate(data, root, run_root, batch, device):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=run_root/'reports/stage9/evaluation'; out.mkdir(parents=True,exist_ok=True)
    report=out/'cnn_evaluation_report.txt'; report.unlink(missing_ok=True)
    rows=[]; scores={}; summaries={}
    for mode in CHANNELS:
        folder=run_root/'artifacts/cnn'/mode; s=read_json(folder/'training_summary.json')
        ck=read_checkpoint(checked(folder/'best.pt',s['best_sha256']))
        if ck['mode']!=mode or ck['config']!=s['config'] or ck['best_epoch']!=s['best_epoch'] or any(ck['config'].get(k)!=v for k,v in data.identity.items()):
            raise RuntimeError('CNN model provenance mismatch')
        if ck['config']['model_code_sha256']!=sha(Path(__file__).with_name('cnn_model.py')): raise RuntimeError('CNN architecture changed')
        model=PairedCNN(mode).to(device); model.load_state_dict(ck['state_dict'])
        y,p,_=validation(data,model,mode,device,batch); cut=threshold(y,p); scores[mode]=p; summaries[mode]=s
        for op,t in [('default',.5),('selected',cut)]:
            rows.append({'model':mode,'operating_point':op,'training_rows':len(data.indices),'best_epoch':s['best_epoch'],**metrics(y,p,t)})
        # Store predictions with source identifiers for later paired group-level analysis.
        np.savez_compressed(folder/'validation_scores.npz',scores=p,source_rows=data.arrays['validation']['source_rows'])
        hist=pd.read_csv(checked(folder/'history.csv',s['history_sha256'])); hist.to_csv(out/f'{mode}_history.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,4)); ax.plot(hist.epoch,hist.validation_ap,marker='o'); ax.axvline(s['best_epoch'],linestyle='--'); ax.set(xlabel='Epoch',ylabel='Validation AP',title=f'{mode}: learning curve'); fig.tight_layout(); fig.savefig(out/f'{mode}_learning_curve.png',dpi=160); plt.close(fig)
        r=rows[-1]; matrix=np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]])
        fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(matrix,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign','Pathogenic'],yticklabels=['Benign','Pathogenic'],xlabel='Predicted',ylabel='Actual',title=f'{mode}: selected threshold')
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{mode}_confusion.png',dpi=160); plt.close(fig)
        print(f'{mode}: validation AP={r["average_precision"]:.6f}; AUC={r["roc_auc"]:.6f}')
        del model
    configs=[{k:v for k,v in summaries[mode]['config'].items() if k!='mode'} for mode in CHANNELS]
    if configs[0]!=configs[1]: raise RuntimeError('CNN configurations differ; comparison is not matched')
    df=pd.DataFrame(rows); df.to_csv(out/'all_validation_metrics.csv',index=False)
    selected=df[df.operating_point=='selected'].sort_values(['average_precision','roc_auc','model'],ascending=[False,False,True]); selected.to_csv(out/'model_comparison.csv',index=False)
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(7,5))
        for name,p in scores.items():
            if kind=='roc': x,v,_=roc_curve(y,p); ax.plot(x,v,label=f'{name} AUC={roc_auc_score(y,p):.4f}')
            else: v,x,_=precision_recall_curve(y,p); ax.step(x,v,where='post',label=f'{name} AP={average_precision_score(y,p):.4f}')
        if kind=='roc': ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else: ax.axhline(y.mean(),linestyle='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.legend(); ax.set_title('Stage 9 validation'); fig.tight_layout(); fig.savefig(out/f'{kind}_curves.png',dpi=160); plt.close(fig)
    ap=selected.set_index('model').average_precision; delta=float(ap['mutation']-ap['basic'])
    write_json(out/'cnn_selection.json',{**data.identity,'primary_metric':'average_precision','best_model':selected.iloc[0]['model'],
        'thresholds':{r['model']:r['threshold'] for r in selected.to_dict('records')},'matched_ap_difference':delta,
        'models':summaries,'test_evaluated':False})
    cols=['model','average_precision','roc_auc','accuracy','balanced_accuracy','precision','recall','f1','mcc','threshold']
    text='\n'.join(['STAGE 9 — CNN VALIDATION EVALUATION',f'Matched fitting rows: {len(data.indices):,}',f'Validation rows: {len(y):,}',f'Validation prevalence: {y.mean():.6f}',selected[cols].to_string(index=False,float_format=lambda x:f'{x:.6f}'),f'Mutation-aware minus basic AP: {delta:+.6f}',f'Best CNN: {selected.iloc[0]["model"]}','Validation-selected thresholds are exploratory.','Test dataset evaluated: NO','FINAL STATUS: PASS',''])
    report.write_text(text); print(text)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('step',choices=['check','train','evaluate']); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--run-root',type=Path); p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto'); p.add_argument('--model',choices=list(CHANNELS),default='basic'); p.add_argument('--batch-size',type=int,default=256); p.add_argument('--epochs',type=int,default=8); p.add_argument('--patience',type=int,default=3); p.add_argument('--lr',type=float,default=.001); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    if min(args.batch_size,args.epochs,args.patience)<1 or not math.isfinite(args.lr) or args.lr<=0: p.error('Invalid training settings')
    torch.set_num_threads(4); device=device_for(args.device); print(f'PyTorch {torch.__version__} | device: {device}')
    # Actual forward, backward and optimizer check before expensive work.
    model=PairedCNN('mutation').to(device); opt=torch.optim.AdamW(model.parameters()); x=torch.zeros(2,13,WINDOW,device=device); loss=loss_fn(model(x),torch.tensor([0.,1.],device=device),torch.ones(2,device=device)); loss.backward(); opt.step(); del model,opt,x,loss
    print('Device forward/backward check: PASS')
    data=Data(args.root); run_root=args.run_root or args.root
    if args.step=='check': print('FINAL CHECK STATUS: PASS')
    elif args.step=='train': train(data,run_root,args,device)
    else: evaluate(data,args.root,run_root,args.batch_size,device)


if __name__=='__main__': main()
