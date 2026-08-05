from functools import partial
from src.stats.kernels import Maps
from src.stats.distributions import Gaussian


def _mlp_residual(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.residual_neural_map, layers=hidden, slope=act, out_dim=out_dim)


def _mlp(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.neural_map, layers=hidden, slope=act, out_dim=out_dim)


def build_nn_hmm(state_dim: int, obs_dim: int, hidden=(32, 32), act="tanh",
                  num_particles=128, num_smooth_particles=16):
    """Nonlinear HMM with neural transition/emission maps, used for the
    real-data (air-quality) experiment where the generative model isn't known."""

    trans_def = {
        "map": {"map_type": "nonlinear",
                "map_info": {"homogeneous": True},
                "map": _mlp_residual(state_dim, hidden, act="tanh")},
        "noise_dist": Gaussian,
    }

    emis_def = {
        "map": {"map_type": "nonlinear",
                "map_info": {"homogeneous": True},
                "map": _mlp(obs_dim, hidden, act)},
        "noise_dist": Gaussian,
    }

    from src.stats.hmm import NonLinearHMM
    return NonLinearHMM(state_dim, obs_dim, trans_def, emis_def,
                        prior_dist=Gaussian,
                        num_particles=num_particles,
                        num_smooth_particles=num_smooth_particles)
