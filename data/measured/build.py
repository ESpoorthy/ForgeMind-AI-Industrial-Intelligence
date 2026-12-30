"""Run from package directory with original s.zip and u.zip in this directory."""
from pathlib import Path
import zipfile, hashlib, json
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

hashes={'s':'5afa5de6cdb053084231f4bef896f921ed181d565af0c01dbe36bfe64191526c','u':'24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'}
def archive(k):
    path=Path(k+'.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[k], 'Check archive version'
    return zipfile.ZipFile(path)
s=archive('s')
u=archive('u')
parts=[]
for v,n in [(1,16),(2,4)]:
    for i in range(n):
        run=f'valve{v}/{i}'
        d=pd.read_csv(s.open('SKAB-master/data/'+run+'.csv'),sep=';')
        assert list(d.columns)==['datetime','Accelerometer1RMS','Accelerometer2RMS','Current','Pressure','Temperature','Thermocouple','Voltage','Volume Flow RateRMS','anomaly','changepoint']
        d.columns='timestamp accel1_rms_g accel2_rms_g current_a pressure_bar motor_c fluid_c voltage_v flow_rms_l_min anomaly changepoint'.split()
        sensors=list(d.columns[1:9])
        for c in ['anomaly','changepoint']:
            assert set(d[c])=={0,1}
            d[c]=d[c].astype(int)
        delta=pd.to_datetime(d.timestamp).diff().dt.total_seconds()
        assert (delta.iloc[1:]>0).all()
        d['gap_over_1s']=delta.gt(1).astype(int)
        d.insert(0,'run_id',run)
        d.insert(0,'split','train' if i<(.625*n if v==1 else 2) else 'validation' if i<(13 if v==1 else 3) else 'test')
        parts.append(d)
p=pd.concat(parts,ignore_index=True)
assert len(p)==22472 and p.timestamp.is_unique and not p.duplicated(sensors).any()
p.groupby(['split','run_id']).agg(start=('timestamp','min'),end=('timestamp','max'),rows=('timestamp','size'),anomalies=('anomaly','sum'),gaps=('gap_over_1s','sum')).to_csv('pump_runs.csv')
targets=['cooler_pct','valve_pct','leakage_grade','accumulator_bar']
h=pd.read_csv(u.open('profile.txt'),sep='\t',header=None,names=targets+['unstable_flag'])
assert h.shape==(2205,5)
g=h.groupby(targets).ngroup()
# Keep every occurrence of a given four-component configuration together.
train,rest=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42).split(h,groups=g))
va,te=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(rest,groups=g.iloc[rest]))
split=np.full(len(h),'train',dtype='U10')
split[rest[va]]='validation'
split[rest[te]]='test'
h.insert(0,'cycle_id',np.arange(1,len(h)+1))
h.insert(0,'split',split)
assert h.groupby(targets).split.nunique().max()==1
for t in targets:
    assert all(set(x[t])==set(h[t]) for _,x in h.groupby('split'))
sec={'split':np.repeat(split,60),'cycle_id':np.repeat(h.cycle_id.values,60),'second_index':np.tile(np.arange(60),len(h))}
features=[]
for prefix,count,rate,unit in [('PS',6,100,'bar'),('EPS',1,100,'w'),('FS',2,10,'l_min'),('TS',4,1,'c'),('VS',1,1,'mm_s')]:
    for i in range(1,count+1):
        channel=prefix+str(i)
        key=channel.lower()+'_'+unit
        x=np.loadtxt(u.open(channel+'.txt'))
        assert x.shape==(2205,rate*60) and np.isfinite(x).all()
        sec[key]=x.reshape(-1,rate).mean(axis=1)
        for stat,fn in [('mean',np.mean),('std',np.std),('min',np.min),('max',np.max)]:
            name=key+'_'+stat
            h[name]=fn(x,axis=1)
            features.append(name)
assert not h.duplicated(features).any()
schema={}
for name,d,cols,ys in [('pump',p,sensors,['anomaly','changepoint']),('hydraulic',h,features,targets),('hydraulic_seconds',pd.DataFrame(sec),list(sec)[3:],[])]:
    assert not d.isna().any().any() and np.isfinite(d[cols]).all().all()
    d.to_parquet(name+'.parquet',index=False,compression='zstd')
    pd.testing.assert_frame_equal(pd.read_parquet(name+'.parquet'),d)
    if name!='hydraulic_seconds': d.to_csv(name+'.csv',index=False)
    schema[name]=dict(features=cols,labels=ys,rows=len(d),split_counts=d.split.value_counts().to_dict(),missing=0)
    print(name,d.split.value_counts().to_dict())
    for t in ys: print(pd.crosstab(d.split,d[t]))
Path('schema.json').write_text(json.dumps(schema,indent=2))
