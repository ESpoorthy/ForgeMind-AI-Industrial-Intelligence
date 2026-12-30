from pathlib import Path
import numpy as np, pandas as pd, hashlib, zipfile, json
z=zipfile.ZipFile('b.zip')
assert z.comment.decode() == '129d43e0aa71e1da992bb4c0f69d54fd990c58cf'
rows=[]
for k,(rpm,force) in enumerate([(1800,4000),(1650,4200),(1500,5000)],1):
    for j in [1,2]:
        bid=f'Bearing{k}_{j}'
        files=sorted(f for f in z.namelist() if '/Learning_set/'+bid+'/acc_' in f and f.endswith('.csv'))
        assert files
        split={'Bearing1_2':'validation','Bearing2_2':'test'}.get(bid,'train')
        for i,f in enumerate(files,1):
            assert f.endswith(f'acc_{i:05}.csv')
            raw=z.read(f)
            a=np.fromstring(raw.replace(b';',b',').replace(b'\r',b'').strip().replace(b'\n',b','),sep=',').reshape(2560,6)
            assert np.isfinite(a).all()
            r=dict(split=split,bearing_id=bid,snapshot=i,rpm=rpm,load_n=force,nominal_seconds_to_last=(len(files)-i)*10)
            for axis,x in zip(['horizontal','vertical'],a[:,4:].T):
                rms=np.sqrt(np.mean(x*x))
                peak=np.abs(x).max()
                stats={'rms_g':rms,'abs_peak_g':peak,'std_g':x.std(),'peak_to_peak_g':np.ptp(x),'crest_factor':peak/rms,'kurtosis':np.mean(((x-x.mean())/x.std())**4)}
                r.update({axis+'_'+name:v for name,v in stats.items()})
            rows.append(r)
        print(bid,len(files),flush=True)
d=pd.DataFrame(rows)
cols=list(d.columns[6:])
assert d.groupby('bearing_id').split.nunique().max()==1 and np.isfinite(d[cols]).all().all()
assert not d.duplicated(cols).any()
d.to_csv('bearings.csv',index=False)
d.to_parquet('bearings.parquet',index=False,compression='zstd')
pd.testing.assert_frame_equal(d,pd.read_parquet('bearings.parquet'))
Path('bearing_schema.json').write_text(json.dumps(dict(features=['rpm','load_n']+cols,labels=['nominal_seconds_to_last'],rows=len(d),split_counts=d.split.value_counts().to_dict()),indent=2))
