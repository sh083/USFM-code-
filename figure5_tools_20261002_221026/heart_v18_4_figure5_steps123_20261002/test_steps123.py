"""Local verification only; synthetic fixtures are never study frame predictions."""
from pathlib import Path
import argparse,importlib,sys,tempfile,unittest
import numpy as np
import figure5_steps123 as f

class Checks(unittest.TestCase):
    def test_all_real_reference_metrics_and_identity(self):
        for seed in f.SEEDS:
            with np.load(REF/f'seed_{seed}.npz',allow_pickle=False) as a:original={k:a[k] for k in a.files}
            self.assertEqual(f.sha(REF/f'seed_{seed}.npz'),f.read(f.ROOT/'figure4_reference.json')['prediction_hashes'][f'full/{seed}'])
            # One probability row per patient is only a test fixture, not recovered frame data.
            fixture={'frame_y':original['patient_y'],'patient_ids':original['patient_ids'],'frame_direct_prob':original['patient_direct_prob'],'frame_hierarchical_prob':original['patient_hierarchical_prob'],'frame_prob':original['patient_prob']}
            got,mean=f.aggregate_export(fixture,f.WEIGHTS[seed],core.aggregate_frames)
            report=f.compare_patients(got,original,core.patient_metrics)
            self.assertTrue(report['passed']);self.assertEqual(report['argmax_mismatches'],0)
            self.assertTrue(np.allclose(mean,got['patient_prob'],atol=1e-7,rtol=0))

    def test_negative_changed_probability(self):
        with np.load(REF/'seed_42.npz',allow_pickle=False) as a:ref={k:a[k] for k in a.files}
        got={k:v.copy() for k,v in ref.items()}
        got['patient_prob'][0]=np.roll(got['patient_prob'][0],1)
        self.assertFalse(f.compare_patients(got,ref,core.patient_metrics)['passed'])

    def test_negative_changed_patient_label_and_order(self):
        with np.load(REF/'seed_42.npz',allow_pickle=False) as a:ref={k:a[k] for k in a.files}
        got={k:v.copy() for k,v in ref.items()};got['patient_y'][0]=(got['patient_y'][0]+1)%3
        self.assertFalse(f.compare_patients(got,ref,core.patient_metrics)['passed'])
        got={k:v.copy() for k,v in ref.items()};got['patient_ids'][[0,1]]=got['patient_ids'][[1,0]]
        self.assertFalse(f.compare_patients(got,ref,core.patient_metrics)['passed'])

    def test_multi_frame_mean_not_vote(self):
        # Unequal frames; verify correct grouping and linearity against hand calculation.
        d=np.array([[.8,.1,.1],[.1,.7,.2],[.3,.2,.5]],dtype=np.float32)
        h=np.array([[.6,.2,.2],[.2,.5,.3],[.1,.1,.8]],dtype=np.float32)
        a=dict(frame_y=np.array([0,1,0]),patient_ids=np.array(['a','b','a']),frame_direct_prob=d,frame_hierarchical_prob=h,frame_prob=.9*d+.1*h)
        got,mean=f.aggregate_export(a,.1,core.aggregate_frames)
        expected=np.stack([(.9*d+.1*h)[[0,2]].mean(0),(.9*d+.1*h)[1]])
        np.testing.assert_allclose(got['patient_prob'],expected,atol=1e-7,rtol=0)
        np.testing.assert_allclose(got['patient_prob'],mean,atol=1e-7,rtol=0)
        a['frame_y'][2]=2
        with self.assertRaises(RuntimeError):f.aggregate_export(a,.1,core.aggregate_frames)

    def test_frame_membership_and_fusion_guard(self):
        rows=[dict(path='a.png',patient_id='a',label=0),dict(path='b.png',patient_id='b',label=1)]
        p=np.array([[.8,.1,.1],[.1,.8,.1]],dtype=np.float32)
        a=dict(frame_ids=np.array([f.frame_id(r['path']) for r in rows]),patient_ids=np.array(['a','b']),frame_y=np.array([0,1]),frame_direct_prob=p.copy(),frame_hierarchical_prob=p.copy(),frame_prob=p.copy())
        f.validate_frames(a,rows,.1)
        a['frame_ids'][1]=a['frame_ids'][0]
        with self.assertRaises(RuntimeError):f.validate_frames(a,rows,.1)
        a['frame_ids'][1]=f.frame_id('b.png');a['frame_prob'][0]=[.1,.1,.8]
        with self.assertRaises(RuntimeError):f.validate_frames(a,rows,.1)

    def test_cpu_export_and_reproduction_integration(self):
        # End-to-end inference on synthetic images only; not a clinical validation.
        import torch
        from PIL import Image
        from types import SimpleNamespace
        from unittest.mock import patch
        engine=importlib.import_module('engine');models=importlib.import_module('models')
        class Tiny(torch.nn.Module):
            def forward(self,x):
                v=x.mean((2,3))
                return {'logits':v,'chd_logits':v[:,1],'complexity_logits':v[:,1:]}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'images';data.mkdir();out=root/'export';out.mkdir();suite=root/'original';suite.mkdir()
            rd=suite/'seed_42';rd.mkdir();rows=[]
            for c in range(3):
                for j in range(2):
                    name=f'{c}_{j}.png';pixels=np.full((20,20,3),20+j,dtype=np.uint8);pixels[:,:,c]=200+j
                    Image.fromarray(pixels).save(data/name)
                    rows.append(dict(path=name,patient_id=f'fixture_{c}',label=c,split='test'))
            p={'data_dir':str(data),'common':{'img_size':32,'batch_size':2,'eval_batch_size':2,'workers':0},'methods':{'full':{'hierarchy':True}}}
            model=Tiny();original,metrics=engine.evaluate(model,engine.loader_for(p,{'rows':rows},'test',42),torch.device('cpu'),True,.1)
            f.save_npz(rd/'test_predictions.npz',**original);f.write(rd/'test_metrics.json',core.json_ready(metrics))
            torch.save({'identity':{'protocol_sha256':f.oh(p),'method':'full','seed':42},'model':model.state_dict()},rd/'best.pt')
            pro=SimpleNamespace(run_dir=lambda suite,method,seed:rd)
            plan={'synthetic_fixture_only':True};a=SimpleNamespace(out=out,suite=suite,device='cpu',seeds=[42])
            with patch.object(f,'load_plan',return_value=(plan,pro,p,rows)),patch.object(models,'make_model',return_value=Tiny()):
                f.export(a)
                f.export(a) # Successful cached run is checked, not rerun.
            report=f.read(out/'seed_42/reproduction_report.json')
            self.assertTrue(report['passed']);self.assertEqual(report['n_patients'],3)
            with np.load(out/'seed_42/frame_predictions.npz',allow_pickle=False) as cache:
                self.assertEqual(cache['frame_prob'].shape,(6,3));self.assertEqual(len(set(cache['frame_ids'])),6)

    def test_manifest_escape_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):f.path_in(Path(d),'../outside.png')

    def test_atomic_outputs_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);f.write(root/'a.json',{'ok':True});self.assertEqual(f.read(root/'a.json'),{'ok':True})
            f.save_npz(root/'a.npz',x=np.arange(3))
            with np.load(root/'a.npz',allow_pickle=False) as a:np.testing.assert_array_equal(a['x'],np.arange(3))
            with f.lock(root/'a.lock'):
                with self.assertRaises(BlockingIOError):
                    with f.lock(root/'a.lock'):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--reference-dir',type=Path,required=True)
    args=parser.parse_args();REF=args.reference_dir
    sys.path.insert(0,str(args.source.resolve()));core=importlib.import_module('model_core')
    unittest.main(argv=[sys.argv[0]],verbosity=2)
