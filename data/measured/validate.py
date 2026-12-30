"""Fit only measured training data. Report validation metrics and save predictions."""
import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
schema=json.loads(Path('schema.json').read_text())
results={}
for name in ['pump','hydraulic']:
    df=pd.read_parquet(name+'.parquet')
    cols=schema[name]['features']
    tr=df[df.split=='train']
    va=df[df.split=='validation']
    ids=['run_id','timestamp'] if name=='pump' else ['cycle_id']
    pred=va[ids].copy()
    for y in (['anomaly'] if name=='pump' else schema[name]['labels']):
        clf=RandomForestClassifier(n_estimators=150,random_state=42,class_weight='balanced',n_jobs=2)
        clf.fit(tr[cols],tr[y])
        guess=clf.predict(va[cols])
        pred[y]=va[y]
        pred[y+'_prediction']=guess
        report=classification_report(va[y],guess,output_dict=True,zero_division=0)
        results[y]=dict(report=report,classes=clf.classes_.tolist(),confusion_matrix=confusion_matrix(va[y],guess).tolist())
        print(y,report['macro avg']['f1-score'])
    pred.to_csv(name+'_validation_predictions.csv',index=False)
Path('validation.json').write_text(json.dumps(results,indent=2))
