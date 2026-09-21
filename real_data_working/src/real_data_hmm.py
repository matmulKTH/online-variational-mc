import haiku as hk
from functools import partial
from src.stats.kernels       import Maps
from src.stats.distributions import IsotropicStudent,Gaussian
import jax.numpy as jnp

def _mlp_residual(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.residual_neural_map,
                   layers=hidden,
                   slope=act,
                   out_dim=out_dim)

def _mlp_with_skip(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.linear_skip_map,  
                   layers=hidden,
                   slope=act,
                   out_dim=out_dim)
                   
def _mlp(out_dim, hidden=(32, 32), act="tanh"):
    return partial(Maps.neural_map,  # <--- Standard neural_map in kernels.py
                   layers=hidden,
                   slope=act,
                   out_dim=out_dim)
def _mlp_ar_residual(out_dim, hidden=(32, 32), act="relu"):

    return partial(Maps.ar_residual_neural_map, # <--- Use the new function above
                   layers=hidden,
                   slope=act,
                   out_dim=out_dim)
def build_nn_hmm(state_dim: int, obs_dim: int, hidden=(32, 32), act="tanh", 
                 homogeneous=True, num_particles=128, num_smooth_particles=16,ar_emission=False):
    

    trans_def = {
        "map": {
            "map_type": "nonlinear", 
            "map_info": {"homogeneous": True}, # Back to True
            "map": _mlp_residual(state_dim, hidden, act="tanh") 
        },
        "noise_dist": Gaussian,
    }

    emission_map = _mlp(obs_dim, hidden, act)
    #emission_map = _mlp_ar_residual(obs_dim, hidden=(32, 32), act="relu")
    emis_def  = {
        "map"        : {"map_type": "nonlinear",
                        "map_info": {"homogeneous": True},
                        "map"      : emission_map}, 
        "noise_dist": Gaussian, 
    }
    
    from src.stats.hmm import NonLinearHMM
    return NonLinearHMM(state_dim, obs_dim, trans_def, emis_def,
                        prior_dist=Gaussian,
                        num_particles=num_particles,
                        num_smooth_particles=num_smooth_particles,
                        ar_emission=ar_emission)



def build_video_hmm(state_dim, obs_dim, hidden=(64, 64), act="tanh", 
                    num_particles=32, num_smooth_particles=16, ar_emission=False):
    """
    Constructs a Video HMM with correctly formatted kernel definitions and lambda signatures.
    """
    # 1. Transition p(x_t | x_{t-1})
    trans_def = {
        "map": {
            "map_type": "nonlinear", 
            "map": _mlp_residual(state_dim, hidden, act),
            "map_info": {"homogeneous": True}  
        },
        "noise_dist": Gaussian
    }
    
    # 2. Emission p(y_t | x_t)
    emis_def = {
        "map": {
            "map_type": "nonlinear", 
            # FIX: Accept both 'x' and 'out_dim' directly in a single lambda
            "map": lambda x, out_dim: Maps.conv_decoder_map(x, obs_dim),
            "map_info": {"homogeneous": True} 
        },
        "noise_dist": Gaussian
    }
    
    from src.stats.hmm import NonLinearHMM
    return NonLinearHMM(
        state_dim, obs_dim, trans_def, emis_def,
        prior_dist=Gaussian,
        num_particles=num_particles,
        num_smooth_particles=num_smooth_particles,
        ar_emission=ar_emission
    )





