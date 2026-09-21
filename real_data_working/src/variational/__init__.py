from src.stats.hmm import LinearGaussianHMM
from src.variational.sequential_models import NeuralBackwardSmoother, JohnsonBackward, NonAmortizedBackwardSmoother, ConjugateForward
import jax 
import jax.numpy as jnp
import haiku as hk
from functools import partial
import math 
# Core statistical and model dependencies needed for the Video Smoother
from src.stats.distributions import Gaussian
from src.stats.kernels import ParametricKernel
from src.stats import BackwardSmoother
import src.variational.inference_nets as inference_nets

# This is custom for video data in case we wanna have a different backward smoother
class VideoBackwardSmoother(NeuralBackwardSmoother):
    def __init__(self, state_dim, obs_dim, backwd_layers=(8,8), update_layers=(64,64), conjugate=True):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.transition_kernel = None
        self.update_layers = update_layers
        self.backwd_layers = backwd_layers
        d = self.state_dim
        
        # --- 1. THE BACKWARD MAP (LATENT SPACE ONLY) ---
        # Reverts to the standard MLP because it maps 16D -> 16D potentials.
        def _backwd_map(aux, x_1, state_dim):
            filt_params_0 = aux[0]
            eta1_filt, eta2_filt = aux[0].eta1, aux[0].eta2
            
            # Use the standard vector-based MLP here
            eta1_potential, eta2_potential = inference_nets.backwd_net(
                filt_params_0.vec, x_1, backwd_layers, state_dim
            )
            
            eta1_backwd, eta2_backwd = eta1_filt + eta1_potential, eta2_filt + eta2_potential 
            out_params = Gaussian.Params(eta1=eta1_backwd, eta2=eta2_backwd)
            return (out_params.mean, out_params.scale), (eta1_potential, eta2_potential)

        dummy_gaussian_params = Gaussian.Params(eta1=jnp.empty((self.state_dim,)),
                                                eta2=jnp.eye(self.state_dim))
        
        backwd_kernel_def = {
            'map_type':'nonlinear',
            'map_info' : {
                'homogeneous': False, 
                'dummy_varying_params': (dummy_gaussian_params, dummy_gaussian_params)
            },
            'map': _backwd_map
        }
        
        def _log_fwd_potential(x_0, x_1, backwd_params):
            params, aux = backwd_params
            _ , (eta1, eta2) = self.backwd_kernel.nonlinear_map_apply(params, aux, x_1)
            return x_0.T @ eta2 @ x_0 + eta1.T @ x_0
        
        def backwd_params_from_filt_params(filt_params_0, filt_params_1, params):
            return params.backwd, (filt_params_0, filt_params_1)

        BackwardSmoother.__init__(
            self, 
            filt_dist=Gaussian,
            backwd_kernel=ParametricKernel(state_dim, state_dim, backwd_kernel_def)
        )
            
        self._log_fwd_potential =  _log_fwd_potential
        self._backwd_params_from_filt_params = backwd_params_from_filt_params
            
 
        def cnn_deep_gru(obs, state, layers):
            total_elements = obs.shape[0] 
            spatial_dim = int(math.sqrt(total_elements // 3))
            
            # Reshape flat observation to image dynamically (e.g., 64, 64, 3)
            obs_img = jnp.reshape(obs, (spatial_dim, spatial_dim, 3))
            
            encoder = hk.Sequential([
                hk.Conv2D(32, kernel_shape=3, stride=2), jax.nn.relu,
                hk.Conv2D(64, kernel_shape=3, stride=2), jax.nn.relu,
                hk.Conv2D(128, kernel_shape=3, stride=2), jax.nn.relu,
                # FIX: Force total flattening of the 3D tensor into a 1D vector
                lambda x: jnp.reshape(x, (-1,)), 
                hk.Linear(256), jax.nn.relu
            ])
            features = encoder(obs_img)
            
            return inference_nets.deep_gru(features, state, layers)
             
        self._state_net = hk.without_apply_rng(hk.transform(
            partial(cnn_deep_gru, layers=self.update_layers)
        ))
        
        self._filt_net = hk.without_apply_rng(hk.transform(
            partial(inference_nets.gaussian_proj, d=d)
        ))




def get_variational_model(args, p=None, key_for_random_params=None):

    if args.model == 'linear':
        q = LinearGaussianHMM(
                state_dim=args.state_dim, 
                obs_dim=args.obs_dim,
                transition_matrix_conditionning=args.transition_matrix_conditionning,
                range_transition_map_params=args.range_transition_map_params,
                transition_bias=args.transition_bias, 
                emission_bias=args.emission_bias)

    elif 'neural_backward' in args.model:
        if 'explicit_transition' in args.model:
              q = NeuralBackwardSmoother.with_linear_gaussian_transition_kernel(args)
        else:
              
              q = NeuralBackwardSmoother(
                state_dim=args.state_dim, 
                obs_dim=args.obs_dim,
                transition_kernel=None,
                backwd_layers=args.backwd_layers,
                update_layers=args.update_layers)

    elif 'johnson_backward' in args.model:
        q = JohnsonBackward.from_args(args)

    elif 'conjugate_forward' in args.model:
        q = ConjugateForward(args.state_dim, 
                             args.obs_dim, 
                             args.transition_matrix_conditionning,
                             args.range_transition_map_params,
                             args.transition_bias,
                             args.update_layers, 
                             args.anisotropic)

    elif 'nonamortized' in args.model:
        q = NonAmortizedBackwardSmoother(args.state_dim, args.obs_dim, args.backwd_layers)
    
    elif 'video_backward' in args.model:
        # We don't try to pass 'backwd_net' as a keyword argument anymore.
        # The class itself knows to use the CNN.
        q = VideoBackwardSmoother(
            state_dim=args.state_dim, 
            obs_dim=args.obs_dim, # This will be the 12288 integer
            backwd_layers=args.update_layers, # Pass dummy layers if needed
            update_layers=args.update_layers
        )

    if key_for_random_params is not None:
        phi = q.get_random_params(key_for_random_params, args)
        return q, phi
    else:
        return q