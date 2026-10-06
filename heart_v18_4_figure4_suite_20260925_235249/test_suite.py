"""CPU regression checks. Synthetic data never supply paper results.
Run: python -m unittest -v test_suite
"""
from __future__ import annotations
import copy
import gc
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
import torch
from torch import nn
from PIL import Image
import protocol as pr
import engine
from model_core import (FocalCrossEntropy,compute_loss,prediction_components,patient_metrics,
                        MultiTaskHeads,PatientBalancedSampler,FrameRecord,aggregate_frames)
from figure4 import align_predictions,paired_bootstrap,analyze
torch.set_num_threads(2)

def toy_data(root):
    rng=np.random.default_rng(17)
    for split in ('train','val','test'):
        for cls in range(3):
            for patient in range(2):
                d=Path(root)/split/str(cls)/f'{split}-{cls}-{patient}';d.mkdir(parents=True)
                for frame in range(2):Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(d/f'{frame}.png')

def tiny_protocol(root,methods=('full','no_js'),seeds=(42,123),smoke=False):
    data=Path(root)/'data';toy_data(data);suite=Path(root)/'suite'
    pr.initialize(suite,data,['0','1','2'],methods,seeds,dict(mode='disabled',project='test',entity=None,group='test'),
        common=dict(img_size=32,epochs=2,patience=2,batch_size=2,eval_batch_size=3,grad_accum=4,
                    workers=0,frames_per_patient_epoch=2,pretrained=False,bootstrap_repeats=100,smoke_test=smoke))
    return suite

class TinyModel(nn.Module):
    def __init__(self,method,pretrained=False):
        super().__init__();self.encoder=nn.Sequential(nn.Conv2d(3,4,3),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.heads=MultiTaskHeads(4)
    def forward(self,x):return self.heads(self.encoder(x))

class ProtocolTests(unittest.TestCase):
    def test_equal_count_file_change_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite=tiny_protocol(tmp);p,manifest=pr.load_protocol(suite)
            path=Path(p['data_dir'])/manifest['rows'][0]['path'];Image.new('RGB',(32,32),'red').save(path)
            with self.assertRaisesRegex(RuntimeError,'bytes changed'):pr.load_protocol(suite)

    def test_equal_count_label_exchange_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite=tiny_protocol(tmp);p,_=pr.load_protocol(suite);root=Path(p['data_dir'])/'train'
            a=root/'0'/'train-0-0';b=root/'1'/'train-1-0'
            a.rename(root/'1'/'train-0-0');b.rename(root/'0'/'train-1-0')
            with self.assertRaisesRegex(RuntimeError,'labels'):pr.load_protocol(suite)

    def test_review_prefix_patient_leakage_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            toy_data(tmp);(Path(tmp)/'val'/'0'/'val-0-0').rename(Path(tmp)/'val'/'0'/'NS12__train-0-0')
            with self.assertRaisesRegex(ValueError,'Repeated canonical'):pr.scan_manifest(tmp,['0','1','2'])

    def test_exact_duplicate_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            toy_data(tmp);r=Path(tmp)
            (r/'val/0/val-0-0/0.png').write_bytes((r/'train/0/train-0-0/0.png').read_bytes())
            with self.assertRaisesRegex(ValueError,'Byte-identical'):pr.scan_manifest(tmp,['0','1','2'])

    def test_protocol_tamper_and_early_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite=tiny_protocol(tmp)
            with self.assertRaisesRegex(RuntimeError,'must finish'):pr.freeze(suite)
            p=pr.read_json(suite/'protocol.json');p['common']['epochs']=3;pr.write_json(suite/'protocol.json',p)
            with self.assertRaisesRegex(RuntimeError,'protocol has changed'):pr.load_protocol(suite)

class StatisticalTests(unittest.TestCase):
    def test_alignment_and_missing_patient_rejection(self):
        a=dict(patient_ids=np.array(['c','a','b']),patient_y=np.array([2,0,1]),patient_prob=np.eye(3)[[2,0,1]])
        ids,y,p=align_predictions(a);self.assertEqual(list(ids),['a','b','c'])
        b={k:np.array(v,copy=True) for k,v in a.items()};b['patient_ids'][0]='d'
        with self.assertRaisesRegex(ValueError,'identical patients'):align_predictions(b,(ids,y))

    def test_paired_interval_identity_sign_and_estimand(self):
        y=np.tile([0,1,2],20);good=y.copy();bad=np.roll(y,1)
        pred=np.array([[good,good],[good,good],[bad,good]])
        rows=paired_bootstrap(y,pred,['full','same','worse'],200,17)
        for k in ['delta_macro_f1','ci95_low','ci95_high']:self.assertEqual(rows[0][k],0)
        self.assertAlmostEqual(rows[1]['delta_macro_f1'],.5)
        self.assertGreater(rows[1]['ci95_low'],0)
        expected=np.mean([patient_metrics(y,np.eye(3)[a])['macro_f1']-patient_metrics(y,np.eye(3)[b])['macro_f1'] for a,b in zip(pred[0],pred[2])])
        self.assertAlmostEqual(rows[1]['delta_macro_f1'],expected)

    def test_nontrivial_bootstrap_matches_sklearn(self):
        rng=np.random.default_rng(18);y=np.repeat([0,1,2],[9,10,8]);pred=rng.integers(0,3,(2,3,len(y)))
        rows=paired_bootstrap(y,pred,['full','comp'],200,9)
        scores=[[patient_metrics(y,np.eye(3)[x])['macro_f1'] for x in method] for method in pred]
        self.assertAlmostEqual(rows[0]['delta_macro_f1'],np.mean(scores[0])-np.mean(scores[1]))

class ModelTests(unittest.TestCase):
    def test_ablation_axes_and_ce_definition(self):
        base=pr.METHODS['full']
        for name,changed in [('no_cbam',{'cbam'}),('no_js',{'js'}),('ce_control',{'loss'}),('no_hierarchy',{'hierarchy','js'})]:
            self.assertEqual({k for k in base if base[k]!=pr.METHODS[name][k]}-{'label'},changed)
        x=torch.tensor([[.2,.5,-.1],[.1,.3,.7]],requires_grad=True);y=torch.tensor([0,2]);alpha=torch.tensor([1.,1.05,1.05])
        ce=FocalCrossEntropy(alpha,0,.05)(x,y)
        expected=(nn.functional.cross_entropy(x,y,reduction='none',label_smoothing=.05)*alpha[y]).mean()
        torch.testing.assert_close(ce,expected)

    def test_hierarchy_loss_and_normal_only_batch(self):
        criterion=FocalCrossEntropy(torch.ones(3),1,.05)
        for y in [torch.tensor([0,0]),torch.tensor([1,2])]:
            output={'logits':torch.randn(2,3,requires_grad=True),'chd_logits':torch.randn(2,requires_grad=True),
                    'complexity_logits':torch.randn(2,2,requires_grad=True)}
            loss=compute_loss(output,y,criterion,True,.2,[1.,1.1],.05);loss.backward();self.assertTrue(torch.isfinite(loss))
            d,h=prediction_components(output,True);torch.testing.assert_close(h.sum(1),torch.ones(2))
            torch.testing.assert_close(compute_loss(output,y,criterion,False,.2,[1.,1.1],.05),criterion(output['logits'],y))

    def test_patient_sampler_and_mean_aggregation(self):
        records=[FrameRecord(str(i),i//3,f'p{i//3}') for i in range(9)]
        sampler=PatientBalancedSampler(records,4,42);indices=list(sampler)
        self.assertEqual([sum(records[i].patient_id==f'p{j}' for i in indices) for j in range(3)],[4,4,4])
        ids,y,p=aggregate_frames([0,0,1],['a','a','b'],[[.8,.1,.1],[.6,.3,.1],[.1,.8,.1]])
        np.testing.assert_allclose(p[0],[.7,.2,.1])

    def test_actual_backbone_forward_cpu(self):
        from models import make_model
        for name in ['full','convnext_baseline','resnet50_baseline','swin_t_baseline']:
            model=make_model(pr.METHODS[name],pretrained=False).eval()
            with torch.no_grad():output=model(torch.randn(2,3,64,64))
            self.assertEqual(output['logits'].shape,(2,3));self.assertTrue(torch.isfinite(output['logits']).all())
            if name.endswith('baseline'):self.assertEqual(set(output),{'logits'})
            del model,output;gc.collect()

class EndToEndTests(unittest.TestCase):
    @patch('engine.make_model',side_effect=TinyModel)
    def test_train_freeze_cached_test_and_tamper(self,_mock):
        with tempfile.TemporaryDirectory() as tmp:
            suite=tiny_protocol(tmp)
            for name in ['full','no_js']:
                for seed in [42,123]:engine.train_one(suite,name,seed,'cpu')
            p,_=pr.load_protocol(suite);before=pr.sha256(pr.run_dir(suite,'full',42)/'best.pt')
            engine.train_one(suite,'full',42,'cpu',True)
            self.assertEqual(before,pr.sha256(pr.run_dir(suite,'full',42)/'best.pt'))
            pr.freeze(suite)
            with self.assertRaisesRegex(RuntimeError,'Suite frozen'):engine.train_one(suite,'full',42,'cpu',True)
            engine.test_one(suite,'full',42,'cpu')
            with patch('engine.make_model',side_effect=AssertionError('Cache reran inference')):engine.test_one(suite,'full',42,'cpu')
            d=pr.run_dir(suite,'full',42);(d/'test_predictions.npz').write_bytes(b'tamper')
            with self.assertRaisesRegex(RuntimeError,'cache was modified'):engine.test_one(suite,'full',42,'cpu')

    @patch('engine.make_model',side_effect=TinyModel)
    def test_resume_after_interruption(self,_mock):
        with tempfile.TemporaryDirectory() as left,tempfile.TemporaryDirectory() as right:
            a=tiny_protocol(left);b=tiny_protocol(right)
            engine.train_one(a,'full',42,'cpu')
            real_epoch=engine.train_epoch;counter=[0]
            def interrupt(*args,**kwargs):
                counter[0]+=1
                if counter[0]==2:raise RuntimeError('simulated interruption')
                return real_epoch(*args,**kwargs)
            with patch('engine.train_epoch',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):engine.train_one(b,'full',42,'cpu')
            engine.train_one(b,'full',42,'cpu',True)
            ca=torch.load(pr.run_dir(a,'full',42)/'last.pt',weights_only=False)
            cb=torch.load(pr.run_dir(b,'full',42)/'last.pt',weights_only=False)
            for k in ca['model']:torch.testing.assert_close(ca['model'][k],cb['model'][k],rtol=0,atol=0)

    @patch('engine.make_model',side_effect=TinyModel)
    def test_synthetic_figure_and_final_test_guard(self,_mock):
        with tempfile.TemporaryDirectory() as tmp:
            suite=tiny_protocol(tmp,smoke=True)
            with self.assertRaisesRegex(RuntimeError,'Incomplete'):analyze(suite,'val',False)
            for name in ['full','no_js']:
                for seed in [42,123]:engine.train_one(suite,name,seed,'cpu')
            directory=analyze(suite,'val',upload=False)
            for ext in ['png','pdf','svg']:self.assertGreater((directory/f'figure4.{ext}').stat().st_size,1000)
            self.assertIn('SYNTHETIC SOFTWARE TEST',(directory/'caption.txt').read_text())
            pr.freeze(suite)
            with self.assertRaisesRegex(RuntimeError,'Synthetic/smoke'):engine.test_one(suite,'full',42,'cpu')

class UploadContractTests(unittest.TestCase):
    def test_offline_never_waits_or_claims_upload(self):
        import wandb_support as wb
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'metrics.csv';f.write_text('metric,value\nf1,0.5\n')
            run=MagicMock();run.settings.mode='offline'
            with patch.dict(sys.modules,{'wandb':MagicMock()}):wb.finish(run,tmp,[f],'test-artifact')
            run.log_artifact.return_value.wait.assert_not_called()
            status=pr.read_json(Path(tmp)/'wandb_status.json')
            self.assertFalse(status['upload_completed']);self.assertTrue(status['offline_requires_sync'])

    def test_patient_predictions_cannot_be_uploaded(self):
        import wandb_support as wb
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'test_predictions.npz';f.write_bytes(b'private')
            run=MagicMock();run.settings.mode='online'
            with patch.dict(sys.modules,{'wandb':MagicMock()}):wb.finish(run,tmp,[f],'test-artifact')
            run.log_artifact.assert_not_called()
            self.assertTrue((Path(tmp)/'wandb_upload_failure.json').exists())

if __name__=='__main__':unittest.main(verbosity=2)
