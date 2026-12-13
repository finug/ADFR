"""Evaluate original frozen models. No fitting, calibration, or model selection."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from sklearn.metrics import f1_score, recall_score
from frozen_preprocessing import PreprocessorState, impute_raw, transform_with_preprocessor
from frozen_autoencoder import BenignAutoencoder, raw_reconstruction_residual, normalize_residual
from adfr_residual_context_gate_core import ResidualAppendMLP, ResidualContextFeatureGate, normalized_residual_context, sattolo_rows

ROOT = Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def save(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def forbid_training(*args,**kwargs):
    raise RuntimeError('This entry point supports frozen inference only.')

def compare(actual, expected):
    if actual.shape!=expected.shape or actual.dtype!=expected.dtype:
        return {'exact':False,'max_abs_error':None,'within_tolerance':False}
    delta = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
    exact=np.array_equal(np.ascontiguousarray(actual).view(np.uint8),np.ascontiguousarray(expected).view(np.uint8))
    return {'exact':bool(exact), 'max_abs_error':float(delta.max()),
            'within_tolerance':bool(np.allclose(actual,expected,atol=1e-6,rtol=1e-5))}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=ROOT/'reference',help='Reference directory; defaults to the included reference folder')
    parser.add_argument('--output',type=Path,required=True,help='New, nonexistent output directory')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--folds',type=int,nargs='+',choices=[1,2,3],default=[1,2,3])
    parser.add_argument('--max-rows',type=int,default=0,help='0 evaluates all rows; positive value evaluates a prefix per fold')
    args=parser.parse_args()
    if args.max_rows<0: parser.error('--max-rows must be nonnegative')
    if len(set(args.folds))!=len(args.folds): parser.error('--folds must not contain duplicates')
    if args.output.exists(): parser.error('Output already exists; choose a new directory.')
    if args.device=='cuda' and not torch.cuda.is_available(): parser.error('CUDA is unavailable.')
    from verify_files import verify
    verify()
    for fold in args.folds:
        for filename in ['assessment_readouts.npz','label_identity.json']:
            supplied=args.reference/f'outer_fold_{fold}'/filename
            canonical=ROOT/f'reference/outer_fold_{fold}'/filename
            if sha(supplied)!=sha(canonical): raise ValueError('Reference content differs from the distributed reference')
    config=read(ROOT/'config/benchmark.json')
    classes=read(ROOT/'config/classes.json'); benign=classes.index('Benign')
    if sha(args.dataset)!=config['dataset_sha256']: raise ValueError('Source dataset SHA256 mismatch')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    torch.Tensor.backward=forbid_training
    torch.autograd.backward=forbid_training
    torch.autograd.grad=forbid_training
    lgb.LGBMClassifier.fit=forbid_training
    lgb.train=forbid_training
    save(args.output/'runtime.json',{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
        'torch':torch.__version__,'lightgbm':lgb.__version__,'device':args.device,'threads':2,
        'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,
        'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'dataset_sha256':config['dataset_sha256'],'assessment_prefix_rows':args.max_rows})
    features=config['features']
    print('Reading source CSV; no data are written to the source location.',flush=True)
    frame=pd.read_csv(args.dataset,usecols=features+['Attack'])
    raw=frame[features].to_numpy(dtype=np.float32,copy=True)
    labels=frame['Attack'].astype(str).to_numpy();del frame
    raw[np.isinf(raw)]=np.nan
    reports=[]
    for fold in args.folds:
        folder=ROOT/f'models/outer_fold_{fold}'
        selection=read(folder/'selection.json')
        state=PreprocessorState(**read(folder/'preprocessor_state.json'))
        ci=np.asarray(state.continuous_indices,dtype=np.int64)
        assert len(ci)==36 and len(state.coded_indices)==13
        assert sorted(state.continuous_indices+state.coded_indices)==list(range(49))
        with np.load(args.reference/f'outer_fold_{fold}/assessment_readouts.npz',allow_pickle=False) as z:
            ids=z['row_ids']; label_identity=read(args.reference/f'outer_fold_{fold}/label_identity.json')
            actual_labels=np.asarray([classes.index(x) for x in labels[ids]],dtype=np.int64)
            if (actual_labels.dtype.str!=label_identity['dtype'] or list(actual_labels.shape)!=label_identity['shape'] or hashlib.sha256(actual_labels.tobytes(order='C')).hexdigest()!=label_identity['sha256']): raise ValueError('Reference label/row identity mismatch')
            # Full fold context is required before applying the row-shuffle control.
            x=transform_with_preprocessor(raw[ids],state)
            ae=BenignAutoencoder(36).to(args.device)
            ae.load_state_dict(torch.load(folder/'benign_autoencoder_state.pt',map_location=args.device,weights_only=True),strict=True)
            ae.requires_grad_(False);ae.eval()
            with np.load(folder/'residual_normalizer.npz',allow_pickle=False) as n: normalizer={k:n[k] for k in n.files}
            context=normalized_residual_context(normalize_residual(raw_reconstruction_residual(ae,x[:,ci],torch.device(args.device)),normalizer))
            del ae
            count=min(len(ids),args.max_rows) if args.max_rows else len(ids)
            y=actual_labels[:count]; batch=int(selection['backbone']['batch_size'])
            for variant in config['neural_variants']+['sample_weighted_lightgbm_raw']:
                print(f'Fold {fold}: {variant}, {count} rows',flush=True)
                multiplier=None
                if variant=='sample_weighted_lightgbm_raw':
                    booster=lgb.Booster(model_file=str(folder/'sample_weighted_lightgbm_raw.txt'))
                    prob=booster.predict(impute_raw(raw[ids[:count]],state),num_threads=2)
                    pred=prob.argmax(axis=1);score=(1-prob[:,benign]).astype(np.float32)
                    del booster,prob
                else:
                    alpha=float(selection['variants'][variant]['alpha'])
                    model=(ResidualAppendMLP(49,len(classes)) if variant=='residual_append_context' else ResidualContextFeatureGate(49,ci,len(classes),alpha,variant)).to(args.device)
                    model.load_state_dict(torch.load(folder/(variant+'_model_state.pt'),map_location=args.device,weights_only=True),strict=True)
                    model.requires_grad_(False);model.eval()
                    e=context[sattolo_rows(len(context),42+fold*10000+902)] if variant=='residual_row_shuffled_context_gate' else context
                    pred=np.empty(count,dtype=np.int64);score=np.empty(count,dtype=np.float32)
                    if variant=='full_raw_residual_context_gate': multiplier=np.empty((count,36),dtype=np.float32)
                    with torch.inference_mode():
                        for start in range(0,count,batch):
                            stop=min(start+batch,count)
                            bx=torch.from_numpy(x[start:stop]).to(args.device);be=torch.from_numpy(e[start:stop]).to(args.device)
                            if isinstance(model,ResidualContextFeatureGate): logits,m=model.forward_with_multiplier(bx,be)
                            else: logits=model(bx,be)
                            prob=torch.softmax(logits,dim=1)
                            pred[start:stop]=prob.argmax(dim=1).cpu().numpy()
                            score[start:stop]=(1-prob[:,benign]).cpu().numpy()
                            if multiplier is not None: multiplier[start:stop]=m.cpu().numpy()
                    del model,e
                old_pred=z['prediction__'+variant][:count];old_score=z['attack_score__'+variant][:count]
                report={'outer_fold':fold,'variant':variant,'rows':count,
                    'prediction_mismatches':int(np.count_nonzero(pred!=old_pred)),
                    'attack_score':compare(score,old_score),
                    'macro_f1':float(f1_score(y,pred,average='macro',labels=np.arange(len(classes)),zero_division=0)),
                    'class_recalls':recall_score(y,pred,labels=np.arange(len(classes)),average=None,zero_division=0).tolist(),
                    'benign_fpr':float(np.mean(pred[y==benign]!=benign)) if np.any(y==benign) else None}
                if multiplier is not None: report['multiplier']=compare(multiplier,z['candidate_multiplier'][:count])
                reports.append(report)
                save(args.output/'comparisons.json',reports)
            del x,context
    passed=all(r['prediction_mismatches']==0 and r['attack_score']['within_tolerance'] and r.get('multiplier',{'within_tolerance':True})['within_tolerance'] for r in reports)
    save(args.output/'summary.json',{'prediction_and_tolerance_checks_pass':passed,
        'all_outputs_bitwise_equal':all(r['prediction_mismatches']==0 and r['attack_score']['exact'] and r.get('multiplier',{'exact':True})['exact'] for r in reports),
        'arm_fold_comparisons':len(reports),'prediction_cells_compared':sum(r['rows'] for r in reports),
        'max_rows_per_fold':args.max_rows,'full_three_fold_coverage':args.max_rows==0 and sorted(set(args.folds))==[1,2,3],
        'model_training':False,'comparisons':reports})
    if not passed: raise SystemExit(1)
    print('Completed frozen-model comparisons.',flush=True)

if __name__=='__main__': main()
