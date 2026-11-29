import copy,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from zhixun.gas_anchor_logistic import anchored_loss_gradient
from zhixun.c_robust_single_head import engine_tail_derivatives
from zhixun.gas_affine_augmentation import fit_affine_augmentation
from zhixun.gas_position_ablation import fit_position_ablation
from zhixun.stage_calibration import fit_gas_calibration
from zhixun.vendor.model import Model

ROOT=Path(__file__).resolve().parents[1]
class Phase7MathTests(unittest.TestCase):
    def test_anchored_cross_entropy_gradient_matches_finite_difference(self):
        rng=np.random.default_rng(87);design=rng.normal(size=(9,4));target=np.arange(9)%6;weights=np.ones(9)/9;reference=rng.normal(size=(4,6));w=reference.ravel()+rng.normal(0,.1,24)
        loss,g=anchored_loss_gradient(w,design,target,weights,reference,.02,.05)
        for k in (0,5,10,23):
            a=w.copy();b=w.copy();a[k]+=1e-6;b[k]-=1e-6
            fd=(anchored_loss_gradient(a,design,target,weights,reference,.02,.05)[0]-anchored_loss_gradient(b,design,target,weights,reference,.02,.05)[0])/2e-6
            self.assertAlmostEqual(g[k],fd,places=6)
    def test_engine_tail_gradient_and_diagonal_hessian(self):
        error=np.array([-8.,2.,17.,-30.,6.,21.]);groups=np.array([0,0,1,1,2,2]);g,h=engine_tail_derivatives(error,groups,3)
        def loss(a):
            e=np.where(a>0,a/10,-a/13)
            return sum(np.log(np.exp(e[groups==k]).sum()) for k in range(3))*len(a)/3
        for k in range(len(error)):
            a=error.copy();b=error.copy();a[k]+=1e-4;b[k]-=1e-4
            self.assertAlmostEqual(g[k],(loss(a)-loss(b))/2e-4,places=7)
            self.assertAlmostEqual(h[k],(engine_tail_derivatives(a,groups,3)[0][k]-engine_tail_derivatives(b,groups,3)[0][k])/2e-4,places=7)
    def test_zero_offset_and_no_ablation_are_exact_controls(self):
        x=np.random.default_rng(62).normal(2,1,(120,128));y=np.tile(np.arange(6),20);m=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],x,y,hidden=8);m.meta['profile']='A';base=fit_gas_calibration(m,x,y,noise=.04,share=.85,toluene_penalty=1.)[0]
        for candidate in (fit_affine_augmentation(base,x,y,offset_noise=0)[0],fit_position_ablation(base,x,y,drop_positions=())[0]):np.testing.assert_array_equal(candidate.predict(x),base.predict(x))
        dropped=fit_position_ablation(base,x,y,drop_positions=(0,))[0];changed=x.copy();changed[:,::8]*=1e8;np.testing.assert_allclose(dropped.gas_readout.logits(x),dropped.gas_readout.logits(changed),atol=1e-10)

class Phase7LocalCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from zhixun.contest_next_runtime import load_model
        path=ROOT/'artifacts/c-study-health-route-20261129T020030/C-binary-health-mask0-public/checkpoint.npz'
        if not path.exists():raise unittest.SkipTest('Authorized local training evidence not in source checkout')
        cls.route=load_model(path);cls.x=np.tile(cls.route.mean,(8,1));col=cls.route.meta['paths'].index('[["key","settings"],["index",0]]');cls.x[:,col]=[0,10,20,25,35,42,10,99]
    def test_roundtrip_native_and_minimal_prediction_loaders_match(self):
        from zhixun.contest_next_runtime import load_model
        from zhixun.prediction_runtime import load_prediction_model
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.npz';self.route.save(p);np.testing.assert_array_equal(self.route.predict(self.x),load_model(p).predict(self.x));np.testing.assert_array_equal(self.route.predict(self.x),load_prediction_model(p).predict(self.x))
    def test_each_row_executes_exactly_one_final_head(self):
        m=copy.deepcopy(self.route)
        with patch.object(m.generalization_booster,'predict',wraps=m.generalization_booster.predict) as old,patch.object(m.health_booster,'predict',wraps=m.health_booster.predict) as new:
            m.predict(self.x);self.assertEqual(len(old.call_args.args[0]),5);self.assertEqual(len(new.call_args.args[0]),3)
        with patch.object(m.generalization_booster,'predict',wraps=m.generalization_booster.predict) as old,patch.object(m.health_booster,'predict',wraps=m.health_booster.predict) as new:
            m.predict(self.x[-1:]);old.assert_called_once();new.assert_not_called()
    def test_empty_route_exactly_restores_old_head(self):
        from zhixun.c_health_route import attach_health_route
        from zhixun.generalization_readout import GeneralizationReadoutModel
        a=attach_health_route(self.route,[]);np.testing.assert_array_equal(a.predict(self.x),GeneralizationReadoutModel.predict(self.route,self.x))
    def test_bad_routes_or_health_state_fail_at_load(self):
        from zhixun.c_health_route import KEY,enable_health_route
        from zhixun.c_health_projection import KEY as HEALTH
        for mutate in (lambda m:m.meta[KEY].update(new_head_conditions=[20,20]),lambda m:m.meta[HEALTH]['head'].update(sha256='0'*64)):
            m=copy.deepcopy(self.route);mutate(m)
            with self.assertRaises(ValueError):enable_health_route(m)
    def test_prefix_removes_all_inference_extensions(self):
        from zhixun.c_shadow import prefix
        m=prefix(self.route);self.assertNotIn('dg_c_health_projection_v1',m.meta);self.assertNotIn('dg_c_binary_health_route_v1',m.meta);self.assertFalse(hasattr(m,'health_booster'));self.assertIs(type(m),Model)
        for field in ('params','first','second'):
            for k,v in getattr(self.route,field).items():np.testing.assert_array_equal(v,getattr(m,field)[k])
    def test_deadline_never_mutates_confirmed_parent(self):
        from zhixun.contest_next_runtime import load_model
        from zhixun.c_health_projection import fit_health_projection
        p=ROOT/'artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture/checkpoint.npz';m=load_model(p);before=m.predict(self.x)
        with self.assertRaises(TimeoutError):fit_health_projection(m,self.x,np.ones(len(self.x))*50,np.arange(len(self.x)),deadline=0)
        np.testing.assert_array_equal(m.predict(self.x),before)
    def test_runtime_cache_groups_timeout_and_flag_separation(self):
        from zhixun import c_generalization_runtime as runtime
        from zhixun.contest_next_runtime import load_model
        from zhixun.c_shadow import prefix
        from zhixun.data import Dataset
        parent=load_model(ROOT/'artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture/checkpoint.npz');raw=prefix(parent);data=Dataset(('fd001_train_u0001_c00001','fd001_train_u0001_c00002','fd002_train_u0002_c00001'),self.x[:3],np.ones(3)*50,frozenset())
        with tempfile.TemporaryDirectory() as d,patch.object(runtime,'fit_bounded_boost',side_effect=lambda m,x,y,deadline:(m,{})),patch.object(runtime,'risk_calibrate',return_value={}),patch.object(runtime,'fit_readout',side_effect=lambda *a,**k:(copy.deepcopy(parent),{})) as fitter,patch('zhixun.c_health_projection.fit_health_projection',side_effect=TimeoutError) as health:
            state=Path(d)
            with patch.dict('os.environ',{'DRIFTGUARD_C_HEALTH_ROUTE':'1'}):
                a,report=runtime.complete_candidate(copy.deepcopy(raw),data,10,time.monotonic()+30,state=state,raw_sha='fixed');self.assertEqual(report['health_route']['result'],'deadline_retained_completed_base');self.assertEqual(health.call_args.args[3].tolist(),['FD001/1','FD001/1','FD002/2'])
                b,report=runtime.complete_candidate(copy.deepcopy(raw),data,10,time.monotonic()+30,state=state,raw_sha='fixed');self.assertTrue(report['cache_hit']);self.assertEqual(fitter.call_count,1)
            with patch.dict('os.environ',{'DRIFTGUARD_C_HEALTH_ROUTE':'0'}):runtime.complete_candidate(copy.deepcopy(raw),data,10,time.monotonic()+30,state=state,raw_sha='fixed');self.assertEqual(fitter.call_count,2)
    def test_same_round_guard_keeps_verified_Linux_health_model(self):
        from zhixun.c_health_guard import choose_health_or_complete_base
        from zhixun.contest_next_runtime import measurements
        from zhixun.data import load_dataset
        panel=load_dataset(ROOT/'data/C/validation.jsonl',self.route,'C')
        with patch.dict('os.environ',{'DRIFTGUARD_C_GENERALIZATION_READOUT':'1'}):chosen,report=choose_health_or_complete_base(self.route,panel,measurements)
        self.assertIs(chosen,self.route);self.assertEqual(report['result'],'new_health_selected');self.assertTrue(all(report['checks'].values()))
    def test_same_round_guard_rejects_measured_Windows_near_P95_regression(self):
        from zhixun.c_health_guard import choose_health_or_complete_base
        from zhixun.contest_next_runtime import load_model,measurements
        from zhixun.generalization_readout import GeneralizationReadoutModel
        from zhixun.data import load_dataset
        m=load_model(ROOT/'artifacts/c-study-sdk-20261129T021248-2487/C-sampler/checkpoint.npz');panel=load_dataset(ROOT/'data/C/validation.jsonl',m,'C')
        with patch.dict('os.environ',{'DRIFTGUARD_C_GENERALIZATION_READOUT':'1'}):chosen,report=choose_health_or_complete_base(m,panel,measurements)
        self.assertEqual(report['result'],'complete_base_retained');self.assertFalse(report['checks']['near_overestimate_p95']);self.assertNotIn('dg_c_binary_health_route_v1',chosen.meta);np.testing.assert_array_equal(chosen.predict(panel.x),GeneralizationReadoutModel.predict(m,panel.x))
    def test_opaque_ids_keep_the_validated_base(self):
        from zhixun import c_generalization_runtime as runtime
        from zhixun.contest_next_runtime import load_model
        from zhixun.c_shadow import prefix
        from zhixun.data import Dataset
        parent=load_model(ROOT/'artifacts/c-study-sdk-20261126T144713-2d80/C-docker-fixture/checkpoint.npz');data=Dataset(('opaque',),self.x[:1],np.array([50.]),frozenset())
        with patch.dict('os.environ',{'DRIFTGUARD_C_HEALTH_ROUTE':'1'}),patch.object(runtime,'fit_bounded_boost',side_effect=lambda m,x,y,deadline:(m,{})),patch.object(runtime,'risk_calibrate',return_value={}),patch.object(runtime,'fit_readout',side_effect=lambda *a,**k:(copy.deepcopy(parent),{})),patch('zhixun.c_health_projection.fit_health_projection') as health:
            m,report=runtime.complete_candidate(prefix(parent),data,10,time.monotonic()+30);self.assertEqual(report['health_route']['result'],'unsupported_training_group_ids_retained_base');health.assert_not_called()
