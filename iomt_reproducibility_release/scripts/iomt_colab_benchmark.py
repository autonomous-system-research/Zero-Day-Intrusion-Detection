"""CPU feature-vector benchmark, not physical gateway nor raw feature extraction."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse, json, platform, resource, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn, joblib, psutil
from threadpoolctl import threadpool_limits

def run(bundle,out):
    b=Path(bundle); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((b/'metadata.json').read_text()); ref=json.loads((b/'reference_check.json').read_text())
    if not all(x['match_4dp'] for x in ref.values()): raise ValueError('Reference mismatch; inspect original export before benchmarking')
    if meta['sklearn']!=sklearn.__version__ or meta['lightgbm']!=lgb.__version__: raise ValueError('Software version mismatch with exported model')
    df=pd.read_csv(b/'benchmark_features.csv'); cols=meta['features']; classes=np.asarray(meta['classes']); alpha=meta['alpha']
    proc=psutil.Process(); baseline=proc.memory_info().rss
    t=time.perf_counter_ns(); model=lgb.Booster(model_file=str(b/'lightgbm.txt')); pre=joblib.load(b/'preprocessor.joblib')
    with np.load(b/'calibration_preprocess.npz',allow_pickle=False) as z: scores=[z[f'score_{j}'] for j in range(len(classes))]
    load_ms=(time.perf_counter_ns()-t)/1e6; loaded=proc.memory_info().rss
    def pipeline(raw):
        t0=time.perf_counter_ns(); x=np.asarray(pre.transform(raw[cols]),dtype=np.float32); t1=time.perf_counter_ns()
        p=model.predict(x,num_threads=1); t2=time.perf_counter_ns()
        v=np.column_stack([(1+len(s)-np.searchsorted(s,1-p[:,j],side='left'))/(len(s)+1) for j,s in enumerate(scores)]).astype(np.float32)
        a=v>alpha; pred=np.where(a.any(1),classes[np.argmax(np.where(a,p,-1),axis=1)],'Unknown'); t3=time.perf_counter_ns()
        return pred,np.array([t1-t0,t2-t1,t3-t2,t3-t0])/1e6
    rows=[]; summary=[]; throughput=[]
    with threadpool_limits(limits=1):
        for i in range(min(50,len(df))): pipeline(df.iloc[i:i+1])
        for rep in range(3):
            st=time.perf_counter(); vals=[]
            for i in range(len(df)):
                _,v=pipeline(df.iloc[i:i+1]); vals.append(v); rows.append([rep,i,*v])
            elapsed=time.perf_counter()-st
            summary.append(dict(repeat=rep,rows=len(df),wall_s=elapsed,rows_per_s=len(df)/elapsed,**{f'{stage}_{q}_ms':float(np.quantile(np.asarray(vals)[:,j],p)) for j,stage in enumerate(['preprocess','inference','conformal_decision','total']) for q,p in [('p50',.5),('p95',.95),('p99',.99)]}))
        for bs in (1,256):
            if bs==1: continue # per-record wall throughput is already reported above
            for rep in range(3):
                st=time.perf_counter()
                for i in range(0,len(df),bs): pipeline(df.iloc[i:i+bs])
                elapsed=time.perf_counter()-st; throughput.append(dict(repeat=rep,batch_size=bs,rows=len(df),wall_s=elapsed,rows_per_s=len(df)/elapsed))
    files=['lightgbm.txt','preprocessor.joblib','calibration_preprocess.npz','metadata.json']
    cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor())
    info=dict(environment='Google Colab CPU VM (not physical gateway)',cpu=cpu,machine=platform.machine(),os=platform.platform(),python=platform.python_version(),logical_cpu=psutil.cpu_count(),cpu_affinity=proc.cpu_affinity(),thread_limit=1,ram_bytes=psutil.virtual_memory().total,baseline_rss_bytes=baseline,loaded_rss_bytes=loaded,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,model_load_ms=load_ms,file_sizes_bytes={f:(b/f).stat().st_size for f in files},total_predictor_bytes=sum((b/f).stat().st_size for f in files),raw_feature_extraction='not measured; precomputed feature vectors',lightgbm=lgb.__version__,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,held_out=meta['held_out'],features=cols,n_classes=len(classes),calibration_counts=meta['calibration_counts'],warmup_rows=min(50,len(df)),repetitions=3)
    pd.DataFrame(rows,columns=['repeat','row','preprocess_ms','inference_ms','conformal_decision_ms','total_ms']).to_csv(out/'latency.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'single_record_summary.csv',index=False); pd.DataFrame(throughput).to_csv(out/'batch_throughput.csv',index=False)
    (out/'hardware_and_size.json').write_text(json.dumps(info,indent=2)); shutil.copyfile(b/'reference_check.json',out/'reference_check.json')
    print(shutil.make_archive(str(out),'zip',root_dir=out))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--bundle',default='/content/iomt_original_gateway_bundle'); p.add_argument('--out',default='/content/iomt_colab_benchmark'); a=p.parse_args(); run(a.bundle,a.out)
