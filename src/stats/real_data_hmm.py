from functools import partial
from src.stats.kernels import Maps
from src.stats.distributions import Gaussian


def _mlp_residual(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.residual_neural_map, layers=hidden, slope=act, out_dim=out_dim)


def _mlp(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.neural_map, layers=hidden, slope=act, out_dim=out_dim)


def build_nn_hmm(state_dim: int, obs_dim: int, hidden=(32, 32), act="tanh",
                  num_particles=128, num_smooth_particles=16, ar_emission=False,
                  hidden_transition=None, hidden_emission=None):
    """Nonlinear HMM with neural transition/emission maps, used for the
    real-data (air-quality) experiment where the generative model isn't known.

    ar_emission=True makes the emission map autoregressive, p(y_t | x_t, y_{t-1})
    instead of p(y_t | x_t): a state-only emission from a low-dimensional latent
    is too weak to track this dataset's short-horizon dynamics on its own.

    hidden_transition/hidden_emission let the transition and emission networks
    use different capacity (e.g. a bigger transition net so the latent state can
    encode short-horizon persistence itself, without an autoregressive emission);
    each falls back to `hidden` when not given."""

    hidden_transition = hidden if hidden_transition is None else hidden_transition
    hidden_emission = hidden if hidden_emission is None else hidden_emission

    trans_def = {
        "map": {"map_type": "nonlinear",
                "map_info": {"homogeneous": True},
                "map": _mlp_residual(state_dim, hidden_transition, act="tanh")},
        "noise_dist": Gaussian,
    }

    emis_def = {
        "map": {"map_type": "nonlinear",
                "map_info": {"homogeneous": True},
                "map": _mlp(obs_dim, hidden_emission, act)},
        "noise_dist": Gaussian,
    }

    from src.stats.hmm import NonLinearHMM
    return NonLinearHMM(state_dim, obs_dim, trans_def, emis_def,
                        prior_dist=Gaussian,
                        num_particles=num_particles,
                        num_smooth_particles=num_smooth_particles,
                        ar_emission=ar_emission)
