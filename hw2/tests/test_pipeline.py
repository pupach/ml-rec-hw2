"""Small invariants independent of the large Zen archive."""
import unittest
import numpy as np
import pandas as pd
from models.data import split_users
from models.pipeline import (PairLists, pair_split, dcg, candidate_order,
                             complete_topk, threshold_candidate_report,
                             evaluate_attraction, Config, rank_percentiles)


class PipelineTests(unittest.TestCase):
    def test_stratified_split(self):
        train={i:int(i%2==0) for i in range(20)}
        users=[('user',train,{999:1})]
        first=split_users(users,42); self.assertEqual(first,split_users(users,42))
        _,h,a,v,test=first[0]
        self.assertEqual(test,{999:1})
        self.assertEqual(h|a|v,train)
        self.assertEqual(len(h)+len(a)+len(v),len(train))
        for d in (h,a,v):self.assertEqual(set(d.values()),{0,1})

    def test_pair_assignment_is_symmetric(self):
        p=pd.DataFrame({'a':[1,2,3,4],'b':[2,1,4,3]})
        fold=pair_split(p,42)
        self.assertEqual(fold[0],fold[1]); self.assertEqual(fold[2],fold[3])

    def test_candidate_filters_seen_and_duplicates(self):
        p=pd.DataFrame({'a':[0,0,1,1],'b':[2,3,2,4],'rel':[.6,.1,.8,.5], 'keep':[True,False,True,True]})
        lists=PairLists(p,5)
        ids,z,starts=lists.candidates({0:1,1:1},{0,1,4})
        self.assertEqual(ids.tolist(),[2]); self.assertEqual(len(z),2)
        self.assertEqual(starts.tolist(),[0])
        raw,_,_=lists.candidates({0:1,1:1},{0,1,4},False)
        self.assertEqual(raw.tolist(),[2,3])

    def test_metric_and_order(self):
        self.assertAlmostEqual(dcg([1,0,1],10),1.5)
        self.assertEqual(candidate_order(np.array([9,2,7]),np.array([.1,.2,.2]),2).tolist(),[2,7])

    def test_fallback_fills_only_missing_slots(self):
        result,n=complete_topk(np.array([4,7]),{1,3},np.array([1,4,3,2,5,7,6]),4)
        self.assertEqual(result.tolist(),[4,7,2,5])
        self.assertEqual(n,2)
        self.assertFalse(set(result)&{1,3})
        self.assertEqual(len(set(result)),4)

    def test_threshold_recall_keeps_missed_targets_in_denominator(self):
        pairs=pd.DataFrame({'a':[0,0,1],'b':[2,3,2],'rel':[.8,.2,.5],'keep':[True]*3})
        lists=PairLists(pairs,5)
        # User one has two eligible targets: 2 retrieved, 4 missed; user two
        # has no liked anchor, but their eligible target still counts.
        data=[('u',{0:1},{1:1},{2:1,4:1}),('v',{0:0},{1:0},{2:1})]
        table=threshold_candidate_report(data,lists,Config(M=2,K=1),[0,.9])
        self.assertAlmostEqual(table.recall_M.iloc[0],.25)
        self.assertEqual(table.recall_M.iloc[1],0.)
        self.assertEqual(table.users.iloc[0],2)
        self.assertEqual(table.no_anchor.iloc[0],1)

    def test_attractiveness_positive_and_mixed_groups(self):
        pairs=pd.DataFrame({'a':[0,0],'b':[1,2],'rel':[.9,.1],'keep':[True,True]})
        lists=PairLists(pairs,3); lists.attr=np.array([.1,.9])
        data=[('mixed',{0:1},{},{1:0,2:1}),
              ('positive',{0:1},{},{1:1,2:1}),
              ('negative',{0:1},{},{1:0,2:0})]
        result=evaluate_attraction(data,lists,Config())
        self.assertEqual(result.positive_groups.iloc[0],2)
        self.assertEqual(result.mixed_groups.iloc[0],1)
        self.assertEqual(result.no_positive_groups.iloc[0],1)
        self.assertAlmostEqual(result['NDCG@10 (positive groups)'].iloc[1],1.)
        self.assertGreater(result['NDCG@10 (mixed groups)'].iloc[1],result['NDCG@10 (mixed groups)'].iloc[0])

    def test_rank_percentiles(self):
        scores=rank_percentiles(np.array([7,2,9]),np.array([.5,.5,.8]))
        self.assertEqual(np.argsort(-scores).tolist(),[2,1,0])


if __name__=='__main__':unittest.main()
