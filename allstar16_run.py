"""MIsCORE-BBH v0.1 supplemental benchmark: same 16-model roster, standard PyCBC match.
Run: python allstar16_run.py [--full] [--install]
--full regenerates external waveforms from their original implementations.
Without --full, the newly generated reference comparator projections are used and R5 is generated fresh.
"""
import os, sys, pathlib, json, time, hashlib, urllib.request, zipfile, subprocess, argparse, math, csv
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
t_total=time.perf_counter()
ap=argparse.ArgumentParser()
ap.add_argument('--full',action='store_true',help='Regenerate all 16 external models (requires extra dependencies and downloads)')
ap.add_argument('--install',action='store_true',help='Install scoring/R5 dependencies in this Python environment')
ap.add_argument('--dir',type=pathlib.Path,default=pathlib.Path.cwd()/'miscore_allstar16')
ap.add_argument('--prepared-external',type=pathlib.Path,help='Use a previously generated external NPZ for validation of the full adapter')
args=ap.parse_args()
root=args.dir.resolve();root.mkdir(parents=True,exist_ok=True)
BASE='https://raw.githubusercontent.com/MIsCORE-Research/MIsCORE-BBH-Pilot/main/'
def get(name,expected=None):
    local=pathlib.Path(__file__).resolve().parent/name
    target=root/name
    if not target.exists():
        if local.exists():target.write_bytes(local.read_bytes())
        else:urllib.request.urlretrieve(BASE+name,target)
    if expected:assert hashlib.sha256(target.read_bytes()).hexdigest()==expected,name+' hash mismatch'
    return target
archive=get('MIsCORE-BBH-Waveform-v0.1.zip','79a897b7f6cdff2cf9c7b01de02670583cff0636e24b7ddbefb733aceb90e025')
with zipfile.ZipFile(archive) as z:
    for member in z.namelist():
        assert (root/member).resolve().is_relative_to(root)
    z.extractall(root)
if args.install:
    subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(root/'requirements.txt'),'pycbc==2.12.1','lalsuite==8.0.2','pandas'],check=True)
import numpy as np, pandas as pd
from scipy.signal.windows import tukey
import lal
from pycbc.types import TimeSeries
from pycbc.filter import match
from pycbc.psd import aLIGOZeroDetHighPower
MODES=[(l,m) for l in (2,3) for m in range(-l,l+1)]
HARM=np.array([[lal.SpinWeightedSphericalHarmonic(th,0.,-2,l,m) for l,m in MODES] for th in (0.,math.pi/3)])
ledger=json.loads(get('allstar16_manifest.json').read_text())
REF=np.load(get('allstar16_reference.npz',ledger['reference_sha256']),allow_pickle=False)
ROSTER=ledger['allstar16_roster'];assert len(ROSTER)==16
external=None
if args.full or args.prepared_external:
    if args.prepared_external:
        external=np.load(args.prepared_external,allow_pickle=False)
        fresh_meta_path=args.prepared_external.with_name(args.prepared_external.name.replace('_nopickle.npz','_meta.json'))
    else:
        gen=get('allstar16_generate.py')
        man=get('manifest_7.json')
        setup=get('allstar16_setup_external.py')
        subprocess.run([sys.executable,str(setup),'--dir',str(root)],check=True)
        env=json.loads((root/'external_environment.json').read_text())
        xenv={**os.environ,'ALLSTAR16_DALI_DIR':env['dali_dir'],'ALLSTAR16_NRHybSur3dq8':env['nrhyb_file']}
        subprocess.run([env['python'],str(gen),'--manifest',str(man),'--out-dir',str(root),'--out-prefix','fresh16'],env=xenv,check=True)
        external=np.load(root/'fresh16_nopickle.npz',allow_pickle=False)
        fresh_meta_path=root/'fresh16_meta.json'
    freshmeta=json.loads(fresh_meta_path.read_text(encoding='utf8'))
    assert len(freshmeta['models_roster'])==16
# Load the frozen engine; verify each artifact independently of ZIP hash.
manifest=json.loads((root/'provenance/release_model_sha256.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
sys.path.insert(0,str(root/'dist_full'))
os.environ['NUMBA_CACHE_DIR']=str(root/'numba_cache')
import s9p_final_engine as sfe
t_init=time.perf_counter()
engine=sfe.load_engine(root/'dist_full/weights')
print('Engine init seconds',round(time.perf_counter()-t_init,3))
FS=4096.; DT=1./FS
def make_grid(e):
    g=e['input'];msec=g['M_tot']*4.925490947e-6
    return e['u_min']+np.arange(e['n'])*DT/msec
def interp_modes(new,old,hm):
    assert new[0]>=old[0]-1e-7 and new[-1]<=old[-1]+1e-7
    return np.stack([np.interp(new,old,hm[:,k]) for k in range(len(MODES))],axis=1)
def r5_modes(e,u):
    g=dict(e['input'])
    for k in ('L_lvk','n_lvk','c1_lvk','c2_lvk'):g[k]=np.array(g[k],dtype=float)
    # Generate on a uniform native grid with a margin; centre at model's own mode-norm peak.
    ug=np.arange(np.floor((u[0]-100)*4)/4,np.ceil((u[-1]+100)*4)/4+.125,.25)
    a=time.perf_counter()
    result=sfe.generate_12m_final(engine,e['source']['id'],g,ug,flux_model='S9_A01_S6_Q1_MONLY',cfg=sfe.FINAL_CANDIDATES['S9P_Final_Full'],ref_freq_convention='horizon_metadata_om_ref')
    ms=(time.perf_counter()-a)*1e3
    h=np.asarray(result['h12_td'])
    assert h.shape==(len(ug),len(MODES)) and np.isfinite(h).all()
    peak=ug[np.argmax(np.sum(abs(h)**2,axis=1))]
    return interp_modes(u,ug-peak,h),ms
def standard_mismatch(ref,trial,flow,fhigh):
    n=len(ref);assert len(trial)==n
    w=tukey(n,alpha=.04)
    pad=2**math.ceil(math.log2(2*n))
    ar=np.zeros(pad);at=np.zeros(pad)
    ar[:n]=np.asarray(ref,dtype=float)*w;at[:n]=np.asarray(trial,dtype=float)*w
    a=TimeSeries(ar,delta_t=DT);b=TimeSeries(at,delta_t=DT)
    psd=aLIGOZeroDetHighPower(pad//2+1,1./(pad*DT),float(flow))
    score,_=match(a,b,psd=psd,low_frequency_cutoff=float(flow),high_frequency_cutoff=float(fhigh),subsample_interpolation=True)
    return max(0.,1.-float(score))
# Check a basic exact-match control before scoring any model.
x=np.sin(2*np.pi*80*np.arange(4096)*DT)
assert standard_mismatch(x,x,20,1024)<1e-7
rows=[]; errors=[]
for e in ledger['events']:
    sid=e['sid']; g=e['input']; full_e={'sid':sid,'source':e['source'],'input':g,'u_min':e['original_u_min'],'n':e['original_n']}
    u=make_grid(full_e)
    i,j=e['i'],e['j']; uc=u[i:j]
    assert abs(uc[0]-e['u_min'])<1e-5 and abs(uc[-1]-e['u_max'])<1e-5
    print('Computing',sid,e['geometry'],flush=True)
    _,cold_ms=r5_modes(full_e,u); hr,warm_ms=r5_modes(full_e,u)
    hr=hr[i:j]
    for view in (0,1):
        nr=REF[f'{sid}__NR__{view}']
        rr=100*standard_mismatch(nr,(hr@HARM[view]).real,g['f_low'],g['f_high'])
        row={'SXS':sid,'geometry':e['geometry'],'cohort':e['cohort'],'q':g['q'],'inclination_deg':view*60,'common_samples':e['n'],'u_start_M':e['u_min'],'u_end_M':e['u_max'],'R5_mismatch_pct':rr,'R5_warm_ms':warm_ms,'R5_first_ms':cold_ms}
        for model in ROSTER:
            st=e['models'][model]['status']
            if st!='OK':
                row[model]=st;continue
            if external is None:
                wave=REF[f'{sid}__{model}__{view}']
            else:
                key=next(k for k in freshmeta['events'] if k.endswith('__'+sid))
                prefix=key+'__'+model+'__'
                fm=freshmeta['events'][key].get(model,{})
                if not fm.get('ok') or prefix+'u' not in external:
                    row[model]='FAIL_GENERATION';errors.append((sid,model,'generation'));continue
                ue=external[prefix+'u'];he=external[prefix+'h12']
                if ue[0]>uc[0]+1e-5 or ue[-1]<uc[-1]-1e-5:
                    row[model]='FAIL_COMMON_LENGTH';errors.append((sid,model,'length'));continue
                wave=np.interp(uc,ue,(he@HARM[view]).real).astype(np.float32)
            row[model]=100*standard_mismatch(nr,wave,g['f_low'],g['f_high'])
        vals=[v for m,v in row.items() if m in ROSTER and isinstance(v,(int,float,np.floating))]
        row['rank']=1+sum(v<rr for v in vals);row['eligible_models']=len(vals)
        rows.append(row)
df=pd.DataFrame(rows)
out_csv=root/'allstar16_results.csv';df.to_csv(out_csv,index=False)
sumrows=[]
for m in ROSTER:
    valid=[x for x in rows if isinstance(x[m],(int,float,np.floating))]
    W=sum(x['R5_mismatch_pct']<x[m] for x in valid); L=sum(x['R5_mismatch_pct']>x[m] for x in valid)
    sumrows.append({'model':m,'comparisons':len(valid),'R5_wins':W,'R5_losses':L,'ties':len(valid)-W-L,'R5_mean_pct':np.mean([x['R5_mismatch_pct'] for x in valid]) if valid else np.nan,'rival_mean_pct':np.mean([x[m] for x in valid]) if valid else np.nan})
sm=pd.DataFrame(sumrows);sm.to_csv(root/'allstar16_model_summary.csv',index=False)
print(sm.to_string(index=False))
print(df[['SXS','inclination_deg','R5_mismatch_pct','eligible_models','rank']].to_string(index=False))
common=[x for x in rows if x['eligible_models']==16]
print('R5 total wins/losses/ties:',int(sm.R5_wins.sum()),int(sm.R5_losses.sum()),int(sm.ties.sum()))
print('All 16 shared comparisons:',len(common)*16,'R5 wins:',sum(x['R5_mismatch_pct']<x[m] for x in common for m in ROSTER))
print('First-place views:',sum(x['rank']==1 for x in rows),'/',len(rows))
print('Mode:', 'Fresh all comparators' if external is not None else 'Previously generated frozen comparator projections; R5 freshly generated')
print('Total runtime seconds:',round(time.perf_counter()-t_total,2),'outputs:',str(out_csv))
if errors:print('Incomplete comparator generation:',errors);raise RuntimeError('Some expected comparator results could not be reproduced')
