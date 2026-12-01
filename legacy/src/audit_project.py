"""Independently audit enhanced KNIME outputs and archived reference models."""
from pathlib import Path
import csv,hashlib,json,math,re,zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,precision_score,recall_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[2]

def need(condition,message):
    if not condition:raise AssertionError(message)
def near(a,b):return np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-10,atol=1e-11,equal_nan=False)
def metrics(y,p):
    hard=np.asarray(p)>.5;tn,fp,fn,tp=confusion_matrix(y,hard,labels=[0,1]).ravel()
    return {'roc_auc':roc_auc_score(y,p),'precision':precision_score(y,hard,zero_division=0),
            'recall':recall_score(y,hard,zero_division=0),'f1':f1_score(y,hard,zero_division=0),
            'TN':tn,'FP':fp,'FN':fn,'TP':tp}

def audit(core=None,diagnostics=None,archives=True,python_models=True):
    core=Path(core) if core else ROOT/'outputs/native/core';diagnostics=Path(diagnostics) if diagnostics else ROOT/'outputs/native/diagnostics'
    raw=pd.read_csv(ROOT/'data/Telco-Customer-Churn.csv',dtype={'customerID':str}).set_index('customerID')
    raw.TotalCharges=pd.to_numeric(raw.TotalCharges.astype('string').str.strip().replace('',pd.NA),errors='raise')
    prep=json.loads((ROOT/'outputs/python_reference/settings.json').read_text());cats=prep['training_preprocessing']['categories'];numeric=prep['numeric_predictors']
    need(hashlib.sha256((ROOT/'data/Telco-Customer-Churn.csv').read_bytes()).hexdigest()==prep['source_sha256'],'Original CSV hash')
    split=pd.read_csv(ROOT/'outputs/python_reference/split_ids.csv');train=split.loc[split.partition.eq('train'),'customerID'].tolist();test=split.loc[split.partition.eq('test'),'customerID'].tolist()
    foldmap=pd.read_csv(ROOT/'outputs/python_reference/baseline_cv_predictions.csv').set_index('customerID')['fold']
    need(len(raw)==7043 and len(train)==5634 and len(test)==1409 and set(train).isdisjoint(test),'Disjoint saved partitions')
    need(set(train)|set(test)==set(raw.index),'Source coverage')
    features=pd.read_csv(ROOT/'outputs/python_reference/encoded_features.csv').feature.tolist();max_error=0.
    for fold,policy in [(None,'median')]+[(f,p) for f in range(1,6) for p in ['median','zero']]:
        fitting=train if fold is None else [i for i in train if foldmap[i]!=fold];applying=test if fold is None else [i for i in train if foldmap[i]==fold]
        values=raw.loc[fitting,numeric].copy();medians=values.median()
        if policy=='zero':medians['TotalCharges']=0.
        values=values.fillna(medians);means=values.mean();scales=values.std(ddof=0).replace(0,1)
        for col,levels in cats.items():need(set(raw.loc[fitting,col].astype(str))==set(map(str,levels)),f'Category coverage {fold}/{policy}/{col}')
        for part,ids in [('fit',fitting),('validation',applying)]:
            directory=core if fold is None else diagnostics
            name=('final_training' if part=='fit' else 'final_test') if fold is None else f'fold{fold}_{policy}_{part}'
            encname=name+'_encoded.csv' if fold is None else name+'_prepared.csv'
            enc=pd.read_csv(directory/encname).set_index('customerID');scaled=pd.read_csv(directory/(name+'_scaled.csv')).set_index('customerID')
            need(enc.index.tolist()==ids and scaled.index.tolist()==ids,f'Preparation scope ID/order {name}')
            need([f for f in enc if f in features]==features,f'Feature order {name}')
            expected=raw.loc[ids,numeric].fillna(medians);standard=(expected-means)/scales
            for col in numeric:
                need(near(enc['numeric__'+col],expected[col]),f'Training-only imputation {name}/{col}')
                need(near(scaled['numeric__'+col],standard[col]),f'Training-only scaling {name}/{col}')
                max_error=max(max_error,float(np.max(np.abs(scaled['numeric__'+col]-standard[col]))))
            for col,levels in cats.items():
                for v in levels:need(np.array_equal(enc['categorical__'+col+'_'+str(v)],raw.loc[ids,col].eq(v).astype(int)),f'Encoding {name}/{col}/{v}')
    final=pd.read_csv(core/'test_predictions.csv');scores=pd.read_csv(core/'test_metrics.csv')
    for name,rows in final.groupby('model',sort=False):
        need(rows.customerID.tolist()==test,f'Test IDs/order {name}');need(np.array_equal(rows.actual,raw.loc[test,'Churn'].eq('Yes').astype(int)),'Test labels')
        need(rows.churn_probability.between(0,1).all() and np.array_equal(rows.prediction,rows.churn_probability.gt(.5).astype(int)),'Test probabilities/decisions')
        actual=metrics(rows.actual,rows.churn_probability);saved=scores[scores.model==name].iloc[0]
        for key,value in actual.items():need(near(saved[key],value),f'Native primary metrics {name}/{key}')
    oof=pd.read_csv(diagnostics/'diagnostic_oof_predictions.csv');native_auc=pd.read_csv(diagnostics/'diagnostic_fold_auc.csv');experiments=json.loads((ROOT/'legacy/knime_support/diagnostic_experiments.json').read_text())
    need(len(native_auc)==100,'95 learned validation fits plus five baseline evaluations')
    for (name,experiment),rows in oof.groupby(['model','experiment']):
        need(len(rows)==len(train) and rows.customerID.is_unique and set(rows.customerID)==set(train),f'OOF coverage {name}/{experiment}')
        need(set(rows.customerID).isdisjoint(test),'No held-out rows in diagnostics')
        need(np.array_equal(rows.actual,raw.loc[rows.customerID,'Churn'].eq('Yes').astype(int)),f'OOF labels {name}/{experiment}')
        for fold,part in rows.groupby('fold'):
            need(set(part.customerID)=={i for i in train if foldmap[i]==fold},'Saved fold coverage')
            check=native_auc[(native_auc.model==name)&(native_auc.experiment==experiment)&(native_auc.fold==fold)]
            need(len(check)==1 and near(roc_auc_score(part.actual,part.churn_probability),check['Area Under Curve'].iloc[0]),'Native diagnostic AUC arithmetic')
    # Audit actual native perturbation predictions, independently recomputing every ROC-AUC.
    perm=pd.read_csv(core/'permutation_predictions.csv');repeats=pd.read_csv(core/'permutation_repeats.csv');importance=pd.read_csv(core/'native_permutation_importance.csv')
    manifest=json.loads((ROOT/'legacy/knime_support/auxiliary_inputs/permutation_manifest.json').read_text())
    need(hashlib.sha256((ROOT/'legacy/knime_support/auxiliary_inputs/permutation_inputs.csv').read_bytes()).hexdigest()==manifest['auxiliary_sha256'],'Perturbation input fingerprint')
    need(hashlib.sha256((ROOT/'legacy/knime_support/auxiliary_inputs/encoded_test_reference.csv').read_bytes()).hexdigest()==manifest['native_reference_sha256'],'Native encoded auxiliary-reference fingerprint')
    need(len(repeats)==241 and len(perm)==241*len(test),'All 241 perturbation/baseline groups')
    rf=final[final.model.eq('random_forest')].set_index('customerID')
    for (feature,repeat),r in perm.groupby(['feature','repeat']):
        need(len(r)==len(test) and r.customerID.is_unique and set(r.customerID)==set(test),'Permutation group identities')
        need(r.Churn.tolist()==raw.loc[r.customerID,'Churn'].tolist(),'Permutation targets unchanged')
        auc=roc_auc_score(r.Churn.eq('Yes').astype(int),r['P (Churn=Yes)'])
        native=repeats[(repeats.feature==feature)&(repeats['repeat']==repeat)]
        need(len(native)==1 and near(auc,native.permuted_auc.iloc[0]),'Native permutation AUC')
        if feature=='__baseline__':need(near(r.set_index('customerID').loc[test,'P (Churn=Yes)'],rf.loc[test,'churn_probability']),'Frozen model / unmodified input agreement')
    for feature,r in repeats[~repeats.feature.eq('__baseline__')].groupby('feature'):
        need(len(r)==10,'Ten repeats per block');row=importance[importance.feature==feature].iloc[0]
        need(near(row.mean_auc_drop,r.auc_drop.mean()) and near(row.std_auc_drop,r.auc_drop.std(ddof=0)),'Native importance aggregation')
    # Verify the input perturbations move whole original-variable blocks together.
    baseline=pd.read_csv(ROOT/'legacy/knime_support/auxiliary_inputs/encoded_test_reference.csv').set_index('customerID');ids=baseline.index.to_numpy()
    need(near(baseline.loc[test,features],pd.read_csv(core/'final_test_encoded.csv').set_index('customerID').loc[test,features]),'Auxiliary reference equals native prepared test table')
    prepared=pd.read_csv(ROOT/'legacy/knime_support/auxiliary_inputs/permutation_inputs.csv')
    for (feature,repeat),r in prepared.groupby(['feature','repeat'],sort=False):
        need(r.customerID.tolist()==ids.tolist(),'Auxiliary customer order')
        if feature=='__baseline__':need(near(r[features],baseline[features]),'Unmodified auxiliary baseline');continue
        indices=np.random.default_rng(20261129+int(repeat)).permutation(len(ids));block=manifest['blocks'][feature]
        need(near(r[block],baseline.iloc[indices][block]),'Joint permutation within original block')
        untouched=[f for f in features if f not in block];need(near(r[untouched],baseline[untouched]),'Other predictor blocks unchanged')
    coefficients=pd.read_csv(core/'logistic_coefficients.csv').set_index('Variable')['Coeff.'];mapping=pd.read_csv(ROOT/'legacy/knime_support/auxiliary_inputs/coefficient_mapping.csv');contrasts=pd.read_csv(core/'native_logistic_contrasts.csv').set_index(['predictor','comparison'])
    need(len(contrasts)==len(mapping),'Native coefficient contrast coverage')
    for r in mapping.itertuples():
        value=coefficients[r.variable] if r.is_numeric else coefficients[r.variable]-coefficients[r.reference_variable]
        result=contrasts.loc[(r.predictor,r.comparison)];need(near(result.log_odds_contrast,value) and near(result.odds_ratio,np.exp(value)),'Native conditional contrast arithmetic')
    learned=0
    if archives:
        ns={'n':'http://www.knime.org/2008/09/XMLConfig'}
        for file,expected_count in [('Telco-Churn-Core.knwf',188),('Telco-Training-Diagnostics.knwf',1564)]:
            with zipfile.ZipFile(ROOT/'knime'/file) as z:
                need(z.testzip() is None,'Archive CRC');configs=[n for n in z.namelist() if n.endswith('/settings.xml')];need(len(configs)==expected_count,'Native node count')
                for n in configs:
                    text=z.read(n);need(b'/Users/milek' not in text and b'/private/tmp' not in text,'Portable native settings')
                    r=ET.fromstring(text);factory=r.find('n:entry[@key="factory"]',ns)
                    if factory is None:continue
                    fac=factory.get('value');need('python' not in fac.lower() and 'h2o' not in fac.lower(),'Native-only model workflow')
                    if 'LogRegLearnerNodeFactory4' not in fac and 'RandomForestClassificationLearnerNodeFactory2' not in fac:continue
                    learned+=1;k='column-filter' if 'LogReg' in fac else 'columnFilterConfig'
                    inc=r.find(f'n:config[@key="model"]/n:config[@key="{k}"]/n:config[@key="included_names"]',ns)
                    use=[e.get('value') for e in inc if e.get('key')!='array-size'];need(set(use)<=set(features),'No metadata/target predictors')
                    textentry=r.find('n:config[@key="nodeAnnotation"]/n:entry[@key="text"]',ns)
                    annotation=textentry.get('value') if textentry is not None else ''
                    match=re.search(r'fold(\d+) candidate(\d+)',annotation)
                    if match:need(use==experiments[int(match[2])]['features'],'Correct feature subset for diagnostic model')
                    else:need(use==features,'Primary model feature set')
        need(learned==97,'Two primary plus 95 diagnostic learned models')
    restored={}
    if python_models:
        import joblib
        env=json.loads((ROOT/'outputs/python_reference/final/environment.json').read_text());py=pd.read_csv(ROOT/'outputs/python_reference/final/test_predictions.csv')
        X=raw.loc[test,numeric+list(cats)]
        for name,rows in py.groupby('model',sort=False):
            path=ROOT/'outputs/python_reference/final/models'/f'{name}.joblib';need(hashlib.sha256(path.read_bytes()).hexdigest()==env['model_sha256'][path.name],'Archived fitted model fingerprint')
            model=joblib.load(path);prob=model.predict_proba(X)[:,list(model.classes_).index(1)]
            need(near(prob,rows.churn_probability),'Restored Python model predictions')
            restored[name]=float(np.max(np.abs(prob-rows.churn_probability.to_numpy())))
    result={'passed':True,'primary_customers':len(test),'training_customers':len(train),'primary_native_nodes':188,'diagnostic_native_nodes':1564,
            'learned_native_models_audited':learned,'native_permutation_groups':241,'preparation_scopes_checked':11,
            'max_absolute_scaled_value_error':max_error,'restored_python_max_probability_error':restored,
            'checks':['Original source fingerprint and fixed disjoint partitions','Training-only preparation for primary and all ten diagnostic scopes',
            'Exact OOF coverage and no test rows in diagnostics','Native metric arithmetic and positive class',
            'All native permutation AUCs and joint-block perturbations','Native coefficient contrasts',
            'Portable archives and exact predictor subsets','Archived Python fitted-model restoration']}
    return result
if __name__=='__main__':
    result=audit();out=ROOT/'outputs/validation';out.mkdir(parents=True,exist_ok=True)
    (out/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
