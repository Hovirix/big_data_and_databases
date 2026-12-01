"""Create evidence tables and figures from native KNIME exports; never fit models."""
from pathlib import Path
import argparse,hashlib,json,math,statistics
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,
                            confusion_matrix,roc_curve,precision_recall_curve,brier_score_loss)
ROOT=Path(__file__).resolve().parents[2]
FAMILIES=['logistic_regression','random_forest']
LABELS={'logistic_regression':'Logistic regression','random_forest':'Random forest','majority_baseline':'Majority baseline'}
COLORS={'logistic_regression':'#176b87','random_forest':'#cf6b32','majority_baseline':'#707070'}

def summary(actual,probability):
    y=np.asarray(actual,dtype=int);p=np.asarray(probability,dtype=float);hard=p>0.5
    tn,fp,fn,tp=confusion_matrix(y,hard,labels=[0,1]).ravel()
    return {'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),
            'precision':precision_score(y,hard,zero_division=0),'recall':recall_score(y,hard,zero_division=0),
            'f1':f1_score(y,hard,zero_division=0),'accuracy':float((y==hard).mean()),
            'specificity':tn/(tn+fp),'brier':brier_score_loss(y,p),
            'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'customers':len(y)}

def capacity_counts(rows,fraction):
    k=math.floor(len(rows)*fraction)
    ranked=rows.sort_values(['churn_probability','customerID'],ascending=[False,True],kind='stable').head(k)
    tp=int(ranked.actual.sum());total=int(rows.actual.sum());prevalence=rows.actual.mean()
    return {'contacts':k,'true_churners_contacted':tp,'precision':tp/k if k else 0,'recall':tp/total,
            'lift':(tp/k)/prevalence if k else 0,'customer_fraction':k/len(rows)}

def create(core,diagnostics,output,replicates=2000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    output.mkdir(parents=True,exist_ok=True);figures=output/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=220);fig.savefig(figures/(name+'.svg'));plt.close(fig)
    test=pd.read_csv(core/'test_predictions.csv',dtype={'customerID':str})
    oof=pd.read_csv(diagnostics/'diagnostic_oof_predictions.csv',dtype={'customerID':str})
    if not set(oof.experiment).issuperset({'all_19','without_total_charges','zero_total_charges'}):raise ValueError('Missing diagnostics')
    metrics=pd.DataFrame([{'model':name,**summary(r.actual,r.churn_probability)} for name,r in test.groupby('model',sort=False)])
    metrics.to_csv(output/'test_metrics_extended.csv',index=False)
    foldrows=[]
    for (name,experiment,fold),r in oof.groupby(['model','experiment','fold'],sort=False):
        foldrows.append({'model':name,'experiment':experiment,'fold':int(fold),**summary(r.actual,r.churn_probability)})
    foldmetrics=pd.DataFrame(foldrows);foldmetrics.to_csv(output/'diagnostic_fold_metrics.csv',index=False)
    diagnostic=[]
    for (name,experiment),r in foldmetrics.groupby(['model','experiment'],sort=False):
        if len(r)!=5:raise ValueError('Each experiment must have five validation folds')
        diagnostic.append({'model':name,'experiment':experiment,
          **{'mean_cv_'+m:r[m].mean() for m in ['roc_auc','average_precision','precision','recall','f1','accuracy']},
          'std_cv_roc_auc':r.roc_auc.std(ddof=0),'oof_customers':int(r.customers.sum())})
    diagnostic=pd.DataFrame(diagnostic)
    for family in diagnostic.model.unique():
        base=float(diagnostic.loc[(diagnostic.model==family)&(diagnostic.experiment=='all_19'),'mean_cv_roc_auc'].iloc[0])
        diagnostic.loc[diagnostic.model==family,'delta_auc_vs_all_19']=diagnostic.loc[diagnostic.model==family,'mean_cv_roc_auc']-base
    diagnostic.to_csv(output/'feature_and_missing_sensitivity.csv',index=False)
    # Native AUC values are independently checked, rather than copied into a narrative.
    native=pd.read_csv(diagnostics/'diagnostic_fold_auc.csv')
    for row in native.to_dict(orient='records'):
        selected=foldmetrics[(foldmetrics.model==row['model'])&(foldmetrics.experiment==row['experiment'])&(foldmetrics.fold==row['fold'])]
        if len(selected)!=1 or not math.isclose(float(selected.roc_auc.iloc[0]),float(row['Area Under Curve']),abs_tol=1e-10):
            raise ValueError('Native validation AUC mismatch')
    # Paired, class-stratified fixed-test-model bootstrap; no training or model selection.
    lr=test[test.model==FAMILIES[0]].sort_values('customerID');rf=test[test.model==FAMILIES[1]].sort_values('customerID')
    if lr.customerID.tolist()!=rf.customerID.tolist():raise ValueError('Unpaired test models')
    y=lr.actual.to_numpy();p={FAMILIES[0]:lr.churn_probability.to_numpy(),FAMILIES[1]:rf.churn_probability.to_numpy()}
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);rng=np.random.default_rng(20261129)
    samples={name:{m:[] for m in ['roc_auc','average_precision','precision','recall','f1']} for name in FAMILIES}
    for _ in range(replicates):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        for name in FAMILIES:
            values=summary(y[ix],p[name][ix])
            for m in samples[name]:samples[name][m].append(values[m])
    intervals=[]
    for name in FAMILIES:
        for m,values in samples[name].items():
            lo,hi=np.quantile(values,[.025,.975]);point=float(metrics.loc[metrics.model==name,m].iloc[0])
            intervals.append({'model':name,'metric':m,'estimate':point,'lower_95_percentile':lo,'upper_95_percentile':hi})
    intervals=pd.DataFrame(intervals);intervals.to_csv(output/'test_bootstrap_intervals.csv',index=False)
    diffs=[]
    for m in samples[FAMILIES[0]]:
        values=np.array(samples[FAMILIES[1]][m])-np.array(samples[FAMILIES[0]][m]);lo,hi=np.quantile(values,[.025,.975])
        diffs.append({'comparison':'random_forest_minus_logistic_regression','metric':m,
                      'estimate':float(metrics.loc[metrics.model==FAMILIES[1],m].iloc[0]-metrics.loc[metrics.model==FAMILIES[0],m].iloc[0]),
                      'lower_95_percentile':lo,'upper_95_percentile':hi})
    pd.DataFrame(diffs).to_csv(output/'paired_model_differences.csv',index=False)
    # Prespecified capacity policies. Test policies are descriptive diagnostics, never optimised on the test data.
    capacity=[];scenario=[]
    for scope,data in [('training_oof',oof[oof.experiment=='all_19']),('test_diagnostic',test)]:
        for family in FAMILIES:
            rows=data[data.model==family]
            for fraction in [.05,.10,.20]:
                values=capacity_counts(rows,fraction)
                capacity.append({'scope':scope,'model':family,'nominal_capacity':fraction,**values,'cohort_customers':len(rows)})
                for cost in [5,10,20]:
                    for margin in [100,200,400]:
                        for prevention in [.05,.10,.20]:
                            benefit=values['true_churners_contacted']*prevention*margin
                            scenario.append({'scope':scope,'model':family,'nominal_capacity':fraction,
                              'contact_cost':cost,'margin_per_retained_customer':margin,'assumed_causal_prevention_probability':prevention,
                              'contacts':values['contacts'],'observed_churners_in_contact_group':values['true_churners_contacted'],
                              'hypothetical_prevented_churns':values['true_churners_contacted']*prevention,
                              'hypothetical_net_contribution':benefit-values['contacts']*cost,
                              'break_even_absolute_churn_reduction':cost/margin})
        # Equal-capacity random outreach is an expectation, not an observed treatment group.
        base=data[data.model==FAMILIES[0]];rate=base.actual.mean()
        for fraction in [.05,.10,.20]:
            k=math.floor(len(base)*fraction)
            capacity.append({'scope':scope,'model':'random_outreach_expectation','nominal_capacity':fraction,
              'contacts':k,'true_churners_contacted':k*rate,'precision':rate,'recall':k/len(base),'lift':1.,'customer_fraction':k/len(base),'cohort_customers':len(base)})
    capacity=pd.DataFrame(capacity);capacity.to_csv(output/'capacity_policy.csv',index=False)
    candidates=capacity[(capacity.scope=='training_oof')&(capacity.nominal_capacity==.10)&capacity.model.isin(FAMILIES)]
    choice=candidates.sort_values(['true_churners_contacted','model'],ascending=[False,True]).iloc[0]
    policy_choice={'candidate_for_pilot':choice['model'],'capacity_fraction':.10,'capacity_rounding':'floor',
      'tie_breaking':'customerID ascending','selection_information':'Training OOF outcomes only, frozen learner settings',
      'training_contacts':int(choice['contacts']),'training_churners_covered':int(choice['true_churners_contacted']),
      'training_precision':float(choice['precision']),'training_recall':float(choice['recall']),
      'claim':'Development-stage pilot candidate, not a statistically proven superior model or a proven treatment policy. Existing test has already been inspected.'}
    (output/'policy_choice.json').write_text(json.dumps(policy_choice,indent=2)+'\n')

    scenario=pd.DataFrame(scenario);scenario.to_csv(output/'business_assumption_sensitivity.csv',index=False)
    # Probability quality is diagnosed, not corrected using test labels.
    trainrate=float(oof[(oof.model==FAMILIES[0])&(oof.experiment=='all_19')].actual.mean())
    calrows=[]
    for family in FAMILIES:
        r=test[test.model==family].sort_values(['churn_probability','customerID'])
        for binno,indices in enumerate(np.array_split(np.arange(len(r)),10),start=1):
            b=r.iloc[indices];calrows.append({'model':family,'bin':binno,'customers':len(b),
              'mean_predicted_probability':b.churn_probability.mean(),'observed_churn_rate':b.actual.mean()})
    calibration=pd.DataFrame(calrows);calibration.to_csv(output/'calibration_bins.csv',index=False)
    probability_baseline=pd.DataFrame([{'model':'training_prevalence_probability_baseline','training_probability':trainrate,
                                       'test_brier':brier_score_loss(y,np.full(len(y),trainrate)),'test_average_precision':y.mean()}])
    probability_baseline.to_csv(output/'probability_baseline.csv',index=False)
    # All figures below are generated from native probabilities/tables.
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in FAMILIES:
        yy,pp=y,p[name];fpr,tpr,_=roc_curve(yy,pp);pr,re,_=precision_recall_curve(yy,pp)
        auc=roc_auc_score(yy,pp);ap=average_precision_score(yy,pp)
        axes[0].plot(fpr,tpr,color=COLORS[name],label=f'{LABELS[name]} (AUC {auc:.3f})')
        axes[1].plot(re,pr,color=COLORS[name],label=f'{LABELS[name]} (AP {ap:.3f})')
    axes[0].plot([0,1],[0,1],ls='--',color='#999');axes[1].axhline(y.mean(),ls='--',color='#999',label=f'Prevalence {y.mean():.3f}')
    axes[0].set(xlabel='False-positive rate',ylabel='True-positive rate',title='Native KNIME ROC curves',xlim=(0,1),ylim=(0,1))
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall curves',xlim=(0,1),ylim=(0,1))
    for ax in axes:ax.legend(loc='lower left',fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,'01_native_roc_pr')
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for ax,name in zip(axes,FAMILIES):
        cm=confusion_matrix(y,p[name]>.5,labels=[0,1]);ax.imshow(cm,cmap='Blues',vmin=0,vmax=cm.max())
        for (i,j),v in np.ndenumerate(cm):ax.text(j,i,f'{v:,}',ha='center',va='center',color='white' if v>cm.max()*.5 else '#182632',fontsize=14)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No','Yes'],yticklabels=['No','Yes'],xlabel='Predicted churn',ylabel='Actual churn',title=LABELS[name])
    fig.suptitle('Native test confusion matrices | probability > 0.5');fig.tight_layout();save(fig,'02_native_confusion_matrices')
    importance=pd.read_csv(core/'native_permutation_importance.csv')
    for grouped,name in [(False,'03_native_individual_importance'),(True,'04_native_grouped_importance')]:
        r=importance[importance.feature.str.startswith('GROUP_')==grouped].sort_values('mean_auc_drop').tail(12)
        fig,ax=plt.subplots(figsize=(8,max(3,len(r)*.35)))
        labels=r.feature.str.replace('GROUP_','',regex=False).str.replace('_',' ',regex=False)
        ax.barh(labels,r.mean_auc_drop,xerr=r.std_auc_drop,color='#176b87',error_kw={'elinewidth':1,'capsize':2})
        ax.axvline(0,color='#444',lw=.8);ax.set(xlabel='Mean decrease in ROC-AUC after permutation',title='Native frozen forest: '+('grouped predictors' if grouped else 'top 12 individual predictors'))
        fig.text(.01,.005,'Error bars: permutation SD over 10 repeats, not confidence intervals.',fontsize=8);fig.tight_layout();save(fig,name)
    variants=['all_19','without_total_charges','without_demographics','demographics_only','subscriptions_only','services_only','zero_total_charges']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,name in zip(axes,FAMILIES):
        r=diagnostic[diagnostic.model==name].set_index('experiment').loc[variants]
        ax.errorbar(r.mean_cv_roc_auc,np.arange(len(r)),xerr=r.std_cv_roc_auc,fmt='o',color=COLORS[name],capsize=3)
        ax.set(yticks=np.arange(len(r)),yticklabels=[('blank charges set to 0' if v=='zero_total_charges' else v.replace('_',' ')) for v in variants],xlabel='Mean validation ROC-AUC',title=LABELS[name],xlim=(.45,.95));ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis();fig.suptitle('Training-only sensitivity | error bars show fold SD, not CI');fig.tight_layout();save(fig,'05_training_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(scope,data) in zip(axes,[('Training out-of-fold',oof[oof.experiment=='all_19']),('Test diagnostic',test)]):
        for name in FAMILIES:
            r=data[data.model==name].sort_values(['churn_probability','customerID'],ascending=[False,True]);xx=np.arange(1,len(r)+1)/len(r);yy=r.actual.cumsum()/r.actual.sum()
            ax.plot(np.r_[0,xx],np.r_[0,yy],color=COLORS[name],label=LABELS[name])
        ax.plot([0,1],[0,1],ls='--',color='#999',label='Random ordering');ax.axvline(.1,ls=':',color='#777')
        ax.set(xlabel='Fraction of customers contacted',ylabel='Fraction of churners covered',title=scope,xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,'06_capacity_gain_curves')
    fig,ax=plt.subplots(figsize=(5.5,4.5));ax.plot([0,1],[0,1],ls='--',color='#999',label='Perfect calibration')
    for name,r in calibration.groupby('model'):
        ax.plot(r.mean_predicted_probability,r.observed_churn_rate,'o-',color=COLORS[name],label=LABELS[name])
    ax.set(xlabel='Mean predicted churn probability',ylabel='Observed churn fraction',title='Test calibration diagnostic | 10 equal-sized bins',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);ax.grid(alpha=.15);fig.tight_layout();save(fig,'07_calibration_diagnostic')
    fig,ax=plt.subplots(figsize=(7,3.5))
    r=intervals[intervals.metric=='roc_auc'].set_index('model').loc[FAMILIES]
    for i,(name,row) in enumerate(r.iterrows()):ax.errorbar(row.estimate,i,xerr=[[row.estimate-row.lower_95_percentile],[row.upper_95_percentile-row.estimate]],fmt='o',capsize=4,color=COLORS[name])
    ax.set(yticks=[0,1],yticklabels=[LABELS[n] for n in FAMILIES],xlabel='ROC-AUC',title='Fixed-test-model bootstrap | 95% percentile intervals');ax.grid(axis='x',alpha=.15);fig.tight_layout();save(fig,'08_auc_uncertainty')
    # Planning assumptions for a future randomised pilot, not claims about measured uplift.
    z=statistics.NormalDist();za=z.inv_cdf(.975);zb=z.inv_cdf(.8);p0=.30;p1=.22;delta=p0-p1;hurdle=10/200;pbar=(p0+p1)/2
    n_detect=math.ceil((za*math.sqrt(2*pbar*(1-pbar))+zb*math.sqrt(p0*(1-p0)+p1*(1-p1)))**2/delta**2)
    nullp1=p0-hurdle
    n_profit=math.ceil((za*math.sqrt(p0*(1-p0)+nullp1*(1-nullp1))+zb*math.sqrt(p0*(1-p0)+p1*(1-p1)))**2/(delta-hurdle)**2)
    pilot={'assumed_control_churn':p0,'assumed_treatment_churn':p1,'assumed_absolute_reduction':delta,'assumed_cost':10,'assumed_margin':200,
           'break_even_absolute_reduction':hurdle,'alpha_two_sided':.05,'power':.8,'normal_approximate_n_per_arm_detect_vs_zero':n_detect,
           'normal_approximate_n_per_arm_profit_hurdle':n_profit,'profit_hurdle_n_per_arm_with_10pct_loss':math.ceil(n_profit/.9),
           'limitation':'Illustrative normal-approximation planning. Rates, margin, costs and intervention benefit are assumptions requiring business validation; this is not an exact trial calculation.'}
    (output/'pilot_planning_assumptions.json').write_text(json.dumps(pilot,indent=2)+'\n')
    hashes={(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name):hashlib.sha256(path.read_bytes()).hexdigest() for path in [core/'test_predictions.csv',diagnostics/'diagnostic_oof_predictions.csv',core/'native_permutation_importance.csv',ROOT/'analysis_plan.json',ROOT/'legacy/src/report_analysis.py',ROOT/'legacy/src/prepare_native_inputs.py']}
    (output/'analysis_manifest.json').write_text(json.dumps({'native_input_sha256':hashes,'bootstrap_replicates':replicates,'bootstrap_seed':20261129,
       'model_fitting_performed':False,'claims':'Retrospective benchmark and sensitivity analysis; no causal retention effect or untouched prospective test is claimed.'},indent=2)+'\n')
    print('Created report evidence:',output,'figures',len(list(figures.glob('*.png'))),flush=True)
    return metrics,diagnostic,capacity,pilot
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--core',type=Path,default=ROOT/'outputs/native/core');ap.add_argument('--diagnostics',type=Path,default=ROOT/'outputs/native/diagnostics');ap.add_argument('--output',type=Path,default=ROOT/'outputs/report_assets');ap.add_argument('--bootstrap',type=int,default=2000)
    args=ap.parse_args();create(args.core,args.diagnostics,args.output,args.bootstrap)
