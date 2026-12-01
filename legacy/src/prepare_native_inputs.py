"""Create deterministic perturbation inputs; no model is fitted or selected here."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def prepare_inputs(native_reference=None):
    native_reference=Path(native_reference) if native_reference else ROOT/'legacy/knime_support/auxiliary_inputs/encoded_test_reference.csv'
    source=ROOT/'data/Telco-Customer-Churn.csv'
    settings=json.loads((ROOT/'outputs/python_reference/settings.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==settings['source_sha256']
    with native_reference.open() as f:rows=list(csv.DictReader(f))
    features=[r['feature'] for r in csv.DictReader((ROOT/'outputs/python_reference/encoded_features.csv').open())]
    categories=settings['training_preprocessing']['categories'];numeric=settings['numeric_predictors']
    blocks={n:['numeric__'+n] for n in numeric}
    blocks.update({n:['categorical__'+n+'_'+str(v) for v in vs] for n,vs in categories.items()})
    demographics=['gender','SeniorCitizen','Partner','Dependents']
    subscriptions=['tenure','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges']
    services=[n for n in blocks if n not in demographics+subscriptions]
    grouped={'GROUP_demographics':demographics,'GROUP_subscriptions':subscriptions,'GROUP_services':services,
             'GROUP_tenure_and_total_charges':['tenure','TotalCharges'],
             'GROUP_internet_and_addons':['InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']}
    for name,cols in grouped.items():blocks[name]=[v for c in cols for v in blocks[c]]
    out=ROOT/'legacy/knime_support/auxiliary_inputs';out.mkdir(parents=True,exist_ok=True)
    fieldnames=features+['customerID','Churn','feature','repeat']
    path=out/'permutation_inputs.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader()
        for r in rows:writer.writerow({**{k:r[k] for k in features+['customerID','Churn']},'feature':'__baseline__','repeat':0})
        for name,cols in blocks.items():
            for repeat in range(1,11):
                permutation=np.random.default_rng(20261129+repeat).permutation(len(rows))
                for index,r in enumerate(rows):
                    values={k:r[k] for k in features+['customerID','Churn']}
                    for c in cols:values[c]=rows[int(permutation[index])][c]
                    writer.writerow({**values,'feature':name,'repeat':repeat})
    # The native workflow verifies baseline perturbation predictions against its own unmodified test predictions.
    metadata={'source_sha256':settings['source_sha256'],'native_reference_sha256':hashlib.sha256(native_reference.read_bytes()).hexdigest(),
              'auxiliary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'test_customers':len(rows),
              'blocks':blocks,'repeats':10,'baseline_groups':1,'permutation_groups':len(blocks)*10,
              'seed_rule':'numpy default_rng(20261129 + repeat), same customer permutation across blocks for each repeat',
              'purpose':'Deterministic perturbation data only. Native frozen KNIME forest supplies all probabilities; native ROC nodes compute all AUCs. No fitting or feature selection uses these test perturbations.'}
    (out/'permutation_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    mappings=[]
    for n in numeric:mappings.append({'predictor':n,'comparison':'One training standard deviation increase','variable':'numeric__'+n,'reference_variable':'numeric__'+n,'is_numeric':1,'interpretation':'Correlated conditional association; not a causal effect'})
    for n,vs in categories.items():
        for v in vs[1:]:
            caution=str(v) in ['No internet service','No phone service'] or (n=='InternetService' and str(v)=='No') or n=='PhoneService'
            mappings.append({'predictor':n,'comparison':f'{v} versus {vs[0]}','variable':'categorical__'+n+'_'+str(v),'reference_variable':'categorical__'+n+'_'+str(vs[0]),'is_numeric':0,
                             'interpretation':'Structural dependency: do not interpret as an isolated feasible change' if caution else 'Regularized conditional association; no significance or causal claim'})
    with (out/'coefficient_mapping.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(mappings[0]));w.writeheader();w.writerows(mappings)
    print(f'Prepared {len(blocks)*10+1} native permutation groups ({len(rows)*(len(blocks)*10+1):,} rows)')
    return metadata
if __name__=='__main__':prepare_inputs()
