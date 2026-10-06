import unittest
import numpy as np
from comparison_core import nested_predictions,point_metrics,resample_weights,paired_bootstrap
from run_comparison import contrast_summary

class ComparisonTests(unittest.TestCase):
    def test_identical_methods_have_zero_paired_contrasts(self):
        rng=np.random.default_rng(2)
        y=np.array([0,0,1,1,2,2]);pred=rng.integers(0,3,size=(3,4,6,6))
        point=point_metrics(pred,y)[0].mean((0,1))
        boot=paired_bootstrap(pred,y,resample_weights(y,20,9),batch=7)
        result=contrast_summary(np.stack([point,point]),np.stack([boot,boot]))
        self.assertTrue((result[['estimate','ci95_low','ci95_high']].to_numpy()==0).all())

    def test_bootstrap_matches_explicit_patient_resampling(self):
        y=np.array([0,0,1,1,2,2]);rng=np.random.default_rng(4)
        pred=rng.integers(0,3,size=(3,2,6,6));weights=resample_weights(y,11,7)
        actual=paired_bootstrap(pred,y,weights,batch=3)
        expected=[]
        for row in weights:
            ix=np.repeat(np.arange(len(y)),row)
            expected.append(point_metrics(pred[...,ix],y[ix])[0].mean((0,1)))
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)

    def test_baseline_uses_direct_probabilities_and_nested_draws(self):
        rng=np.random.default_rng(8);direct=rng.dirichlet([1,1,1],size=(3,23)).astype(np.float32)
        hier=np.roll(direct,1,axis=-1);groups=[np.arange(3),np.arange(3,23)]
        full=np.stack([direct[:,g].mean(1) for g in groups],axis=1)
        prob,sel=nested_predictions(direct,hier,full,groups,repeats=5,fusion_weights=np.zeros(3))
        other,sel2=nested_predictions(direct,np.zeros_like(hier),full,groups,repeats=5,fusion_weights=np.zeros(3))
        np.testing.assert_array_equal(prob,other);np.testing.assert_array_equal(sel,sel2)
        for r in range(5):
            for i,g in enumerate(groups):
                selected=sel[r,i,:min(16,len(g))]
                self.assertEqual(len(selected),len(set(selected)))
                self.assertTrue(set(selected).issubset(set(g)))
            np.testing.assert_allclose(prob[:,r,2,0],full[:,0],rtol=0,atol=0)
            np.testing.assert_allclose(prob[:,r,0,1],direct[:,sel[r,1,0]],rtol=0,atol=0)

    def test_interaction_is_difference_in_drops(self):
        point=np.zeros((2,6,5));point[0,:,0]=[.7,.75,.8,.85,.89,.9];point[1,:,0]=[.5,.6,.7,.8,.85,.88]
        boot=np.repeat(point[:,None],20,axis=1)
        df=contrast_summary(point,boot)
        row=df[(df.contrast=='difference_in_frame_effect')&(df.budget=='1')&(df.metric=='macro_f1')].iloc[0]
        self.assertAlmostEqual(row.estimate,(.7-.9)-(.5-.88))

if __name__=='__main__':unittest.main()
