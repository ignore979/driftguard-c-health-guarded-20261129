"""Mathematical checks against independent refits and finite differences."""
import unittest,numpy as np
from zhixun.gas_block_press import block_deleted_residual
from zhixun.b_group_minimax import group_objective

class Phase8Objectives(unittest.TestCase):
    def test_block_press_equals_literal_deleted_refit(self):
        rng=np.random.default_rng(17);z=np.c_[rng.normal(size=(24,4)),np.ones(24)];target=rng.normal(size=(24,3));w=rng.uniform(.2,2,24);groups=np.tile(np.arange(8),3);penalty=np.eye(5)*.3
        got=block_deleted_residual(z,target,w,penalty,groups)
        for k in range(8):
            fit=groups!=k;held=~fit;coef=np.linalg.solve((z[fit].T*w[fit])@z[fit]+penalty,(z[fit].T*w[fit])@target[fit])
            np.testing.assert_allclose(got[held],target[held]-z[held]@coef,rtol=1e-10,atol=1e-10)
    def test_minimax_actual_safety_gradient(self):
        rng=np.random.default_rng(31);z=np.c_[rng.normal(size=(18,4)),np.ones(18)];raw=np.linspace(-1,3,18);y=np.linspace(20,150,18);risk=np.linspace(0,.75,18);group=np.repeat(np.arange(3),6);args=(z,raw,y,100.,80.,risk,group,np.array([.1,.3,.6]),4.,16.,np.full(5,.2));delta=rng.normal(0,.001,5)
        value,gradient=group_objective(delta,*args);finite=[]
        for j in range(5):
            step=np.zeros(5);step[j]=1e-6;finite.append((group_objective(delta+step,*args)[0]-group_objective(delta-step,*args)[0])/2e-6)
        self.assertTrue(np.isfinite(value));np.testing.assert_allclose(gradient,finite,rtol=1e-5,atol=1e-6)

if __name__=='__main__':unittest.main()
