import unittest
import pandas as pd
from legacy.src.report_analysis import capacity_counts,summary

class ReportPolicyTest(unittest.TestCase):
    def test_capacity_cannot_exceed_budget_and_ties_use_id(self):
        data=pd.DataFrame({'customerID':['B','A','D','C','E','F','G','H','I','J','K'],
                           'actual':[0,1,0,0,0,0,0,0,0,0,0],
                           'churn_probability':[.9,.9,.4,.3,.2,.2,.1,.1,.1,.1,.1]})
        result=capacity_counts(data,.1)
        self.assertEqual(result['contacts'],1)
        self.assertEqual(result['true_churners_contacted'],1)
        self.assertLessEqual(result['customer_fraction'],.1)
        self.assertEqual(capacity_counts(data,0)['contacts'],0)

    def test_positive_class_ties_and_baseline_are_explicit(self):
        result=summary([0,1,1,0],[0,.5,.9,.1])
        self.assertEqual((result['TN'],result['FP'],result['FN'],result['TP']),(2,0,1,1))
        baseline=summary([0,1,1,0],[0,0,0,0])
        self.assertEqual((baseline['roc_auc'],baseline['precision'],baseline['recall'],baseline['f1']),(.5,0,0,0))
