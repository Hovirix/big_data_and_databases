"""Write report-planning notes from verified native evidence tables, not a PDF report."""
from pathlib import Path
import json,pandas as pd
ROOT=Path(__file__).resolve().parents[2]

def table(df,columns=None,precision=4):
    if columns is not None:df=df[columns]
    def fmt(x):
        if isinstance(x,float):return f'{x:.{precision}f}'
        return str(x)
    lines=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
    return '\n'.join(lines+['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])

def create():
    A=ROOT/'outputs/report_assets';C=ROOT/'outputs/native/core'
    test=pd.read_csv(A/'test_metrics_extended.csv');diag=pd.read_csv(A/'feature_and_missing_sensitivity.csv');imp=pd.read_csv(C/'native_permutation_importance.csv');capacity=pd.read_csv(A/'capacity_policy.csv')
    intervals=pd.read_csv(A/'paired_model_differences.csv');pilot=json.loads((A/'pilot_planning_assumptions.json').read_text());choice=json.loads((A/'policy_choice.json').read_text())
    scenarios=pd.read_csv(A/'business_assumption_sensitivity.csv')
    primary=scenarios[(scenarios.scope=='training_oof')&(scenarios.model==choice['candidate_for_pilot'])&(scenarios.nominal_capacity==.1)&(scenarios.contact_cost==10)&(scenarios.margin_per_retained_customer==200)&(scenarios.assumed_causal_prevention_probability==.2)].iloc[0]
    selected=diag[diag.experiment.isin(['all_19','without_total_charges','without_demographics','demographics_only','subscriptions_only','services_only','zero_total_charges'])]
    aucdiff=intervals[intervals.metric=='roc_auc'].iloc[0]
    individual=imp[~imp.feature.str.startswith('GROUP_')].sort_values('mean_auc_drop',ascending=False)
    findings=f'''# Evidence for writing the report

This is an analysis handoff, not the course PDF report. Use native KNIME numbers below consistently.

## Research question and scope

**To what extent can customer demographics, subscription characteristics, and subscribed services predict customer churn, and which factors are most strongly associated with churn?**

The original title, Predicting Customer Churn in Telecommunications, remains appropriate.
The source records subscriptions, not measured service-use intensity. This is a retrospective
classification benchmark on a snapshot. The CSV does not establish the prediction date,
feature availability before churn or a future forecast horizon. Do not claim a validated
next-month operational forecast.

## Dataset and preparation

The unchanged IBM source has 7,043 customers and 21 columns: identifier, target and
19 candidate predictors. Churn is Yes for 1,869 customers (26.54%). The fixed split
contains 5,634 training and 1,409 test customers. All 11 blank TotalCharges values
belong to zero-tenure customers. They are converted to missing numerical cells.
Identifiers are retained for tracing and excluded from learners. SeniorCitizen is
categorical; absence-of-service categories remain meaningful values.

The primary benchmark retains all 19 original predictors, giving three numerical
columns and 43 dummy columns. Medians, means and population SDs are learned only
on fitting rows, including within each validation fold. Only logistic regression
uses numerical scaling. No invalid negative numerical values or duplicate IDs were
found. Observed ranges were plausible for this benchmark; valid high charges were
not automatically deleted merely for crossing an IQR rule.

## Native model performance

{table(test,['model','roc_auc','average_precision','precision','recall','f1','accuracy'])}

ROC-AUC uses Yes probabilities. Precision, recall and F1 use probability >0.5;
exact ties predict No. A majority-only classification already achieves about 73.5%
accuracy but identifies no churners. Average precision is the step-weighted PR
summary, not ROC-AUC and not trapezoidal PR area.

Native tuning uses the original five saved training folds. The logistic Gaussian
prior grid is 0.1, 1 and 10; native mean AUC favours variance 10. The forest grid
combines unlimited/depth-10 trees and child sizes 1/5; native mean AUC favours depth
10 and child size 5, with 300 trees, Gini, bootstrap and sqrt feature sampling.
These are native choices supported by native validation, not an assertion that
Gaussian prior variance and scikit-learn C are mathematically interchangeable.

The final frozen benchmark settings were retained. Validation scores used for
parameter comparison are development estimates and can be optimistic after selection.
Earlier full-dataset exploration included the eventual test customers. All extensions
are retrospective sensitivity/interpretation; no new untouched confirmation is claimed.

## Feature decisions and robustness

{table(selected,['model','experiment','mean_cv_roc_auc','delta_auc_vs_all_19'])}

The six domain-based feature sets were specified before the new diagnostic results
were inspected. Every comparison uses the same training folds and frozen family
settings; the separate subsets were not each given a larger bespoke tuning search.
Dropping demographics changes validation performance very little. Demographics alone
perform substantially worse. Subscription characteristics carry most of the available
predictive signal; services add complementary information.

Dropping TotalCharges slightly lowers mean AUC in both families, although the change
is small compared with fold variability. Its strong correlation with tenure means
its coefficient and individual permutation importance require caution. The process
therefore documents feature screening and retains the full benchmark for transparent
comparison. A 15-predictor candidate without demographics is a reasonable simpler
operational candidate for prospective validation; no held-out result was used to
promote it into the primary benchmark. Feature retention is a justified decision,
not a claim that every retained field has a distinct causal effect.

Setting only blank TotalCharges to zero barely changes validation AUC. The benchmark
keeps training-median imputation for consistency and to avoid asserting unverified
billing semantics. Zero is a plausible structural alternative for new customers,
not a proven fact. The numerical sensitivity check shows that this small missing
subset is not driving the main result. No test performance selected this policy.

## Interpretation of the actual KNIME models

Top individual native forest predictors:

{table(individual.head(5))}

Grouped native importance:

{table(imp[imp.feature.str.startswith('GROUP_')].sort_values('mean_auc_drop',ascending=False))}

These are decreases in native test ROC-AUC after shuffling an original variable's
whole encoded block, or a prespecified domain/correlation block. The same frozen
forest supplies every prediction. Ten repeats describe permutation variability;
SD is not a confidence interval. Importance is model-dependent, affected by related
predictors and the size/content of groups, and is not a causal ranking. Grouped
permutations help inspect shared signal but do not solve every dependence issue.

`native_logistic_contrasts.csv` contains conditional odds ratios computed from native
coefficients. Numeric effects refer to one training SD. Category effects use coefficient
differences against a reference category. Entries involving structural service
absence are marked explicitly; they must not be interpreted as isolated feasible
changes. The negative conditional MonthlyCharges coefficient does not establish that
raising prices prevents churn. No p-values or statistical-significance claims are made.

## Uncertainty and choosing a model

The forest-minus-logistic test AUC difference is {aucdiff.estimate:.4f}. Its paired,
class-stratified 2,000-replicate percentile interval is
[{aucdiff.lower_95_percentile:.4f}, {aucdiff.upper_95_percentile:.4f}]. It includes zero.
The bootstrap conditions on the fitted models and this split; it does not capture
training variability or validate future-time performance. Report the trade-off:
forest has higher observed average precision, whereas logistic regression has higher
observed recall and F1 at 0.5. Do not call either universally superior.

Calibration and Brier tables diagnose the frozen probabilities; no calibration
transformation was fitted using test labels. The proper constant-probability Brier
reference uses training prevalence, separately from the original majority classifier's
zero Yes probability. This avoids overstating probabilistic improvement against an
artificially poor zero-probability comparator.

## Capacity policy and managerial value

The primary operating constraint is a hypothetical capacity of at most 10% of
customers, rounded down, with customerID ascending as a deterministic score-tie rule.
The pilot candidate is selected using training OOF outcomes only:
**{choice['candidate_for_pilot']}** covers {choice['training_churners_covered']} churners
among {choice['training_contacts']} contacts, precision {choice['training_precision']:.2%}
and recall {choice['training_recall']:.2%}. The small difference between policies is not
claimed statistically conclusive. The 5% and 20% budgets are sensitivities, not test-tuned
alternatives. The 0.5 threshold remains the common classification benchmark.

{table(capacity[(capacity.scope=='training_oof')&(capacity.nominal_capacity==.1)],['model','contacts','true_churners_contacted','precision','recall','lift'])}

An illustrative all-in contact/offer cost of 10 units, incremental margin of 200 units
per retained account, and causal prevention probability of 20% among would-be churners
would give {primary.hypothetical_net_contribution:,.0f} units of net contribution on the
training OOF contact cohort. These assumptions are not measured in the dataset. A lower
intervention benefit or higher cost can make the same policy lose money, as the
sensitivity table and figure show. This is not evidence that these savings occurred.
The simple formula is TP × prevention probability × margin − contacts × all-in cost.
It assumes no spillovers and a constant response probability within the chosen cohort.

Propose an onboarding/support or voluntary-contract-value pilot targeted by risk,
then randomise eligible customers between outreach and usual service. Do not infer
which intervention works from feature importance. Measure incremental retention,
contact/offer costs and net contribution over a prespecified horizon. At the primary
cost/margin assumptions, the break-even absolute churn reduction is 5 percentage points.
Require evidence of positive incremental net contribution, not merely high model AUC.

## What cannot be concluded

No prospective accuracy, causal churn drivers, actual treatment uplift, realised savings,
representativeness of another company or guaranteed grade is established. There is no
new independent external dataset. These are explicit limits of the evidence, not gaps
that can be repaired by adding a third algorithm. The PDF still needs the group's
names/IDs, clear explanations, selected figures, references and conclusions.
'''
    (A/'FINDINGS.md').write_text(findings)
    (A/'PILOT_DESIGN.md').write_text(f'''# Proposed retention pilot — not an executed experiment

1. Collect a fresh, dated cohort with features fixed before the outcome window.
   Verify predictor availability, target definition and eligibility before scoring.
2. Use the training-OOF-selected logistic risk ranking and a predefined 10% contact
   capacity. Freeze the policy, offer, tie rule and exclusion rules before enrolling.
3. Randomise eligible high-risk customers 1:1 to the chosen outreach offer or usual
   service, with optional contract/tenure stratification. Record assignment and analyse
   intention-to-treat; do not compare voluntary responders with nonresponders.
4. Define the primary outcome in advance, for example churn over a proposed 90-day
   pilot window. That is a future study design choice, not a horizon validated by this CSV.
5. Record delivery, uptake, all-in costs and contribution margin. Estimate the control
   minus treatment churn rate and its uncertainty. Net contribution per eligible
   customer is margin × absolute churn reduction − all-in treatment cost.
6. Under illustrative cost 10 and margin 200, break-even is 0.05 absolute reduction.
   A useful success criterion is a confidence bound supporting benefit above this
   hurdle, rather than only a significance test against zero effect. Monitor customer
   complaints, offer uptake and operational capacity alongside the primary outcome.

## Illustrative sample planning

This planning scenario is independent of the 20% prevention assumption used in one
utility scenario; neither assumption is an empirical treatment-effect estimate.

The planning JSON assumes control churn {pilot['assumed_control_churn']:.0%}, treatment
churn {pilot['assumed_treatment_churn']:.0%}, two-sided alpha 5% and 80% power. A normal
approximation gives about **{pilot['normal_approximate_n_per_arm_detect_vs_zero']:,} per arm**
for detecting the assumed 8-point difference against zero. That sample size does not
establish profitability above the 5-point economic hurdle.

A separate approximate calculation for the assumed effect above the economic hurdle
gives about **{pilot['normal_approximate_n_per_arm_profit_hurdle']:,} per arm**, or
**{pilot['profit_hurdle_n_per_arm_with_10pct_loss']:,} per arm** allowing 10% loss.
These are illustrative planning calculations, not exact trial recommendations or
facts inferred from the benchmark. Re-estimate control rates, costs, valuation horizon
and feasible sample size with the business before deciding on a live pilot.

Sensitivity results deliberately include losing scenarios. No measured response or
causal uplift is available, and predicted churn risk is not an estimate of who will
benefit from an intervention.
''')
    (A/'FIGURE_GUIDE.md').write_text('''# Figures available for the report

All files have PNG and editable vector SVG versions in `figures/`.

| File prefix | Evidence | Suggested use |
|---|---|---|
| 01 | Native ROC and precision–recall curves | Evaluation |
| 02 | Native test confusion matrices | Evaluation / appendix |
| 03 | Top 12 individual native permutation importances | Interpretation |
| 04 | Grouped native permutation importance | Related predictors / interpretation |
| 05 | Feature and missing-value sensitivity, training folds only | Preparation and feature decisions |
| 06 | Capacity-constrained gain curves | Managerial implications |
| 07 | Frozen-model probability calibration diagnostic | Evaluation / appendix |
| 08 | Conditional fixed-test-model AUC intervals | Uncertainty |
| 09 | Hypothetical business benefit/cost sensitivity | Managerial implications |
| 10 | Main native workflow topology | Methods overview |
| 11 | Training-diagnostic workflow topology | Methods appendix |

The topology figures are schematics generated from the actual saved workflow,
not screenshots of the desktop interface. Import the `.knwf` if an application
screenshot is desired. Permutation SD and fold SD are not confidence intervals.
Average precision is distinct from ROC-AUC. Business figures show assumptions,
not realised savings. Choose the figures that support the argument; the report
does not need to reproduce every validation CSV or every appendix figure.
''')
    print('Evidence notes and pilot design written')
if __name__=='__main__':create()
