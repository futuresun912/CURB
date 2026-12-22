"""CURB+: the learned coordinate is receiver-local and leaves the policy unchanged at gate 0."""
import torch

from curb.learned_basis import HPred
from curb.tests.test_s01_model import make


def test_learned_coordinate_is_receiver_local_and_inert_at_zero():
    pol, team, S = make("tarmac", N=4)
    pol.virtual_basis = 3
    pol.h_pred = HPred(pol.d_e, pol.d_m, pol.N).double()
    obs = torch.as_tensor(S.obs[:64], dtype=torch.float64)
    psi, aux, _ = pol.psi(obs)
    vp = pol.virtual_psi(obs, aux)
    obs2 = obs.clone()
    obs2[:, 1, :] = float('nan')                # poison agent 1 entirely
    psi2, aux2, _ = pol.psi(obs2)
    vp2 = pol.virtual_psi(obs2, aux2)
    for i in (0, 2, 3):
        assert torch.equal(vp[:, i], vp2[:, i]), i
    assert torch.isnan(vp2[:, 1]).any()
    # with every virtual gate at 0 the policy is unchanged
    gv = torch.zeros(pol.N, 3, dtype=torch.float64)
    assert torch.allclose(pol(obs, None, gv), pol(obs))
