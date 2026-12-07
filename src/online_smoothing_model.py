import jax
from jax import vmap, lax, numpy as jnp
from jax.flatten_util import ravel_pytree as ravel
from .stats.hmm import *
from .utils.misc import *
from src.stats import BackwardSmoother
from src.variational import NeuralBackwardSmoother
vmap_ravel = jax.vmap(lambda x: ravel_pytree(x)[0])
import blackjax


def value_and_jac(fun, argnums=0, has_aux=False):
    if has_aux:
        return lambda *args: (fun(*args), jax.jacobian(fun, argnums=argnums, has_aux=True)(*args)[0])
    else: 
        return lambda *args: (fun(*args), jax.jacobian(fun, argnums=argnums, has_aux=False)(*args))


class OnlineVariationalAdditiveSmoothing:
    """Base class to compute expectations of addtive state functionals via our online algorithm"""
    def __init__(self, 
                p:HMM, 
                q:BackwardSmoother, 
                additive_functional, 
                init_carry_fn,
                init_fn, 
                update_fn, 
                preprocess_fn,
                postprocess_fn,
                **options):

        self.p = p
        self.q = q

        self.additive_functional:AdditiveFunctional = additive_functional(p,q)

        self.options = options


        self._preprocess_fn = preprocess_fn
        self._init_carry_fn = init_carry_fn
        self._init_fn = init_fn
        self._update_fn = update_fn
        self._postprocess_fn = postprocess_fn

    def _init(self, carry, input):
        return self._init_fn(carry, input, 
                             p=self.p, 
                             q=self.q, 
                             h=self.additive_functional.init, 
                             **self.options)
        
    def _update(self, carry, input):
        return self._update_fn(carry, input, 
                               p=self.p,
                               q=self.q, 
                               h=self.additive_functional.update, 
                               **self.options)
    
    def init_carry(self, params,params_model):

        return self._init_carry_fn(params, 
                                   params_model,
                                   p=self.p,
                                   q=self.q,
                                   h=self.additive_functional, 
                                   **self.options)
    
    def step(self, carry, input):

        # carry, output = lax.cond(input['t'] != 0, 
        #                 self._update, 
        #                 self._init,
        #                 carry, input)
        
        carry, output = lax.cond((input['t'] != 0),
                             self._update,
                             self._init,
                             carry, input)
        
        return carry, output
    
    
    
    def preprocess(self, obs_seq, **kwargs):
        return self._preprocess_fn(obs_seq, **kwargs, **self.options)

    def batch_compute(self, key, strided_obs_seq, theta_true, phi,theta):
        """Utility member function to compute the expectation on a sequence of fixed length, processing all data at once."""


        T = len(strided_obs_seq) - 1 # T + 1 observations

        keys = jax.random.split(key, T+1) # T+1 keys 
        timesteps = jnp.arange(0, T+1) # [0:T]

        
        def _step(carry, x):
            t, key_t, strided_ys = x
            input_t = {'t':t, 
                       'key':key_t, 
                       'T': T, 
                       'ys_bptt':strided_ys, 
                       'phi':phi,
                       'theta':theta}            
            carry['theta_true'] = theta_true

            carry_t, output_t = self.step(carry, input_t)
            return carry_t, output_t
        

        carry_m1 = self.init_carry(phi,theta)

    
        return lax.scan(_step, 
                        init=carry_m1,
                        xs=(timesteps, keys, strided_obs_seq))
    
    def postprocess(self, carry, **kwargs):
        return self._postprocess_fn(carry, **kwargs, **self.options)








def init_carry(unformatted_params, **kwargs):


    num_samples = kwargs['num_samples']
    out_shape = kwargs['h'].out_shape
    state_dim = kwargs['p'].state_dim
    dummy_state = kwargs['q'].empty_state()

    dummy_tau = jnp.empty((num_samples, *out_shape))
    dummy_x = jnp.empty((num_samples, state_dim)) 
    dummy_log_q_x = jnp.empty((num_samples,))


    return {'state':dummy_state, 
            'log_q_x':dummy_log_q_x, 
            'x':dummy_x, 
            'stats':{'tau':dummy_tau}}

def init_PaRIS(
        carry_m1, 
        input_0, 
        **kwargs):


    y_0 = input_0['ys_bptt']
    key_0, unformatted_phi_0 = input_0['key'], input_0['phi']

    p:HMM = kwargs['p']
    q:BackwardSmoother = kwargs['q']
    num_samples = kwargs['num_samples']
    h_0 = kwargs['h']

    phi_0 = q.format_params(unformatted_phi_0)

    state_0 = q.init_state(y_0, phi_0)

    filt_params = q.filt_params_from_state(state_0, phi_0)
    x_0, log_q_x_0 = samples_and_log_probs(q.filt_dist, 
                                            key_0, 
                                            filt_params, 
                                            num_samples)
    
    data_0 = {'x':x_0,
            'log_q_x':log_q_x_0,
            'state':state_0,
            'y':y_0}

    data = {'tm1': carry_m1, 't':data_0}

    tau_0 = named_vmap(partial(h_0, models={'p':p, 'q':q}), 
                    axes_names={'t':{'x':0,'log_q_x':0}}, 
                    input_dict=data)

    carry = {'x':x_0,
            'log_q_x':log_q_x_0,
            'state':state_0,
            'stats':{'tau': tau_0}}

    
    return carry, 0.0

def update_PaRIS(
        carry_tm1, 
        input_t:HMM, 
        **kwargs):

    p:HMM = kwargs['p']
    q:BackwardSmoother = kwargs['q']
    num_samples = kwargs['num_samples']
    normalizer = kwargs['normalizer']
    h = kwargs['h']

    state_tm1 = carry_tm1['state']


    t, key_t, y_t, unformatted_phi_t = input_t['t'], input_t['key'], input_t['ys_bptt'], input_t['phi']

    phi_t = q.format_params(unformatted_phi_t)
    state_t = q.new_state(y_t, state_tm1, phi_t)


    filt_params_tm1 = q.filt_params_from_state(state_tm1, phi_t)
    filt_params_t = q.filt_params_from_state(state_t, phi_t)

    x_t, log_q_t_x_t = samples_and_log_probs(q.filt_dist, 
                                            key_t, 
                                            filt_params_t,
                                            num_samples)


    states = (state_tm1, state_t)
    params_q_tm1_t = q.backwd_params_from_states(states, phi_t)


    h = partial(h, models={'p':p, 'q':q})

    tau_tm1 = carry_tm1['stats']['tau']
    x_tm1 = carry_tm1['x']
    log_q_tm1_x_tm1 = carry_tm1['log_q_x']

    def update(x_t, log_q_t_x_t):

        data_t = {'x':x_t,'log_q_x':log_q_t_x_t, 'y':y_t}

        def log_weights(x_tm1):
            # return q.log_transition_function(x_tm1, x_t, params_q_tm1_t)

            return q.backwd_kernel.logpdf(x_tm1, x_t, params_q_tm1_t) \
                - q.filt_dist.logpdf(x_tm1, filt_params_tm1)#, eta1, eta2
        
        def _h(x_tm1, log_q_tm1_x_tm1):
            data_tm1 = {'x':x_tm1, 
                        'log_q_x':log_q_tm1_x_tm1, 
                        'log_q_backwd_x': q.backwd_kernel.logpdf(x_tm1, x_t, params_q_tm1_t), 
                        'theta':carry_tm1['theta']}
            data = {'t':data_t, 'tm1':data_tm1}
            return h(data)
        
        log_w_tm1_t = jax.vmap(log_weights)(x_tm1)

        w_tm1_t = normalizer(log_w_tm1_t)

        h_tm1_t = jax.vmap(_h)(x_tm1, log_q_tm1_x_tm1)

        return w_tm1_t @ (tau_tm1 + h_tm1_t)
    


    tau_t = jax.vmap(update)(x_t, log_q_t_x_t)

    carry_t = {'state':state_t, 
            'x':x_t, 
            'stats': {'tau':tau_t},
            'log_q_x':log_q_t_x_t}
    
    return carry_t, 0.0

def postprocess_PaRIS(carry, **kwargs):
    T = kwargs['T']
    return -jnp.mean(carry['stats']['tau'], axis=0) / (T + 1)

def preprocess_for_bptt(obs_seq, bptt_depth, **kwargs):
    padded_ys = jnp.concatenate([jnp.empty((bptt_depth-1, obs_seq.shape[1])), obs_seq])
    strided_ys = tree_get_strides(bptt_depth, padded_ys)
    return strided_ys 
    
#def preprocess_for_bptt(obs_seq, bptt_depth, **kwargs):
#    # CHANGE jnp.empty TO jnp.zeros
#    padded_ys = jnp.concatenate([jnp.zeros((bptt_depth-1, obs_seq.shape[1])), 
#                                 obs_seq])
#    strided_ys = tree_get_strides(bptt_depth, padded_ys)
#    return strided_ys
    

    
def init_carry_elbo_score_gradients(unformatted_params,params_model,**kwargs):
#    print(f"unformat params = {unformatted_params}")

    num_samples = kwargs['num_samples']
    state_dim = kwargs['p'].state_dim
    dummy_state = kwargs['q'].empty_state()
    out_shape = kwargs['h'].out_shape
    dummy_x = jnp.zeros((num_samples, state_dim))
    dummy_H = jnp.zeros((num_samples, *out_shape))
    
    
    dummy_F = jax.jacrev(lambda phi:dummy_H)(unformatted_params)
    #dummy_G = jax.jacrev(lambda theta:dummy_H)(params_model)
    dummy_G = jnp.zeros((int(num_samples), *out_shape))
    dummy_G = jax.jacrev(lambda theta: dummy_G,allow_int = True)(params_model)
    
    # s are the latent states
    carry = {'base_s': dummy_state, 
             's':dummy_state,
            'x':dummy_x, 
            'log_q':jnp.zeros((num_samples,)),
            'stats':{'H':dummy_H, 
                    'F':dummy_F,
                    'G':dummy_G},
            'grad_log_q':dummy_F}
    
    return carry
"""
def init_elbo_score_gradients(carry_m1, input_0, **kwargs):

    y_0 = input_0['ys_bptt'][-1]
    key_0, unformatted_phi_0,unformatted_theta_0 = input_0['key'], input_0['phi'],input_0['theta']

    bptt_depth = kwargs['bptt_depth']
    p:HMM = kwargs['p']
    q:BackwardSmoother = kwargs['q']
    num_samples = kwargs['num_samples']

    def get_state(phi):
        if bptt_depth == 1:
            s_t = q.init_state(y_0, phi)
            return s_t, s_t
        # s are the latent states
        base_s, (_, s_0) = q.get_states(0, 
                            carry_m1['base_s'],
                            input_0['ys_bptt'], 
                            phi)
        
        return base_s, s_0
    
    def _log_q_0(unformatted_phi, key):
        phi = q.format_params(unformatted_phi)

        base_s, s_0 = get_state(phi)
        params_q_t = q.filt_params_from_state(s_0, phi)
        x_t = q.filt_dist.sample(key, params_q_t)
        x_t = jax.lax.stop_gradient(x_t)
        return q.filt_dist.logpdf(x_t, params_q_t), (x_t, base_s, s_0, params_q_t)
    
    
        

    (log_q_0, (x_0, base_s, s_0, params_q_0)), grad_log_q_0 = jax.vmap(jax.value_and_grad(_log_q_0, argnums=0, has_aux=True), 
                            in_axes=(None,0))(unformatted_phi_0, 
                                                jax.random.split(key_0, num_samples))
                                              
    
    base_s, s_0, params_q_0 = tree_get_idx(0, (base_s, s_0, params_q_0))
    

#    theta:HMM.Params = carry_m1['theta_true']

    theta:HMM.Params = p.format_params(jax.lax.stop_gradient(unformatted_theta_0),precompute=['prec'])

    
    def _log_l_0(x_0,unformatted_model_params):
        # This is with the learned model params
        model_params = p.format_params(unformatted_model_params)
        
        return p.prior_dist.logpdf(x_0, model_params.prior) \
            + p.emission_kernel.logpdf(y_0, x_0, model_params.emission)
    
    
    
        
    # _, (x_0_theta, _, _, _) = jax.vmap(_log_q_0,in_axes=(None, 0))(unformatted_phi_0,
    #                                                                                jax.random.split(key_0, num_samples*10))


    grad_log_l_0 = jax.vmap(jax.grad(_log_l_0, argnums=1), in_axes=(0, None))(x_0, unformatted_theta_0)
   
    
    
    
    def _h(x_0):
        # This is with the true model params
        return p.prior_dist.logpdf(x_0, theta.prior) \
            + p.emission_kernel.logpdf(y_0, x_0, theta.emission)
    
    H_0 = jax.vmap(_h)(x_0)

    F_0 = tree_map(lambda x: jnp.zeros_like(x), 
                   carry_m1['stats']['F'])
    # G_0 = tree_map(lambda x: jnp.zeros_like(x),
    #                 carry_m1['stats']['G'])
    
    G_0 = tree_map(lambda x: x, grad_log_l_0)
    # G_0 = tree_map(jax.lax.stop_gradient,grad_log_l_0)
    

    
    carry = {'stats':{'F':F_0, 
                      'H':H_0,
                      'G':G_0},
            's':s_0,
            'base_s':base_s, 
            'x':x_0,
            'log_q':log_q_0,
            'grad_log_q':grad_log_q_0}
    
    
    dummy_nll = 0.0
    
    
    return carry, (params_q_0, q.backwd_params_from_states((s_0, s_0), q.format_params(unformatted_phi_0)),dummy_nll)
"""

def _emission_logpdf(kernel, y, x, params, mask):
    # Keep the existing likelihood for callers that supply a legacy row mask.
    if mask.size == 1:
        return kernel.logpdf(y, x, params)

    observed = mask.astype(bool)

    def marginal_logpdf(_):
        distribution = kernel.map(x, params)
        residual = jnp.where(observed, y - distribution.mean, 0)
        covariance = distribution.scale.cov

        # Embed the observed marginal in a fixed-size covariance for JAX.
        # Each missing dimension contributes a standard normal at zero.
        identity = jnp.eye(covariance.shape[0], dtype=covariance.dtype)
        keep = observed[:, None] & observed[None, :]
        covariance = jnp.where(keep, covariance + 1e-4 * identity, identity)
        logpdf = jax.scipy.stats.multivariate_normal.logpdf(residual, jnp.zeros_like(residual), covariance)
        return logpdf + 0.5 * jnp.sum(~observed) * jnp.log(2 * jnp.pi)

    return lax.cond(jnp.all(observed), lambda _: kernel.logpdf(y, x, params), marginal_logpdf, None)


def init_elbo_score_gradients(carry_m1, input_0, **kwargs):
    
    y_0 = input_0['ys_bptt'][-1]
    mask_0 = input_0['mask'][-1]
    key_0, unformatted_phi_0, unformatted_theta_0 = input_0['key'], input_0['phi'], input_0['theta']

    bptt_depth = kwargs['bptt_depth']
    p:HMM = kwargs['p']
    q:BackwardSmoother = kwargs['q']
    num_samples = kwargs['num_samples']

    # --- 1. PREPARE ZERO-INIT FOR AR ---
    # At t=0, there is no previous y. We use zeros.
    # We use y_0 to determine the shape/dtype.
    y_minus_1 = jnp.zeros_like(y_0) 
    # -----------------------------------

    def get_state(phi):
        if bptt_depth == 1:
            s_t = q.init_state(y_0, phi)
            return s_t, s_t
        base_s, (_, s_0) = q.get_states(0, 
                            carry_m1['base_s'],
                            input_0['ys_bptt'], 
                            phi)
        return base_s, s_0
    
    def _log_q_0(unformatted_phi, key):
        phi = q.format_params(unformatted_phi)
        base_s, s_0 = get_state(phi)
        params_q_t = q.filt_params_from_state(s_0, phi)
        x_t = q.filt_dist.sample(key, params_q_t)
        x_t = jax.lax.stop_gradient(x_t)
        return q.filt_dist.logpdf(x_t, params_q_t), (x_t, base_s, s_0, params_q_t)

    (log_q_0, (x_0, base_s, s_0, params_q_0)), grad_log_q_0 = jax.vmap(jax.value_and_grad(_log_q_0, argnums=0, has_aux=True), 
                            in_axes=(None,0))(unformatted_phi_0, 
                                                jax.random.split(key_0, num_samples))
                                              
    base_s, s_0, params_q_0 = tree_get_idx(0, (base_s, s_0, params_q_0))
    theta:HMM.Params = p.format_params(jax.lax.stop_gradient(unformatted_theta_0), precompute=['prec'])


    def _log_l_0(x_0, unformatted_model_params):
        model_params = p.format_params(unformatted_model_params)
        
        # AR Logic for t=0
        if hasattr(p, 'ar_emission') and p.ar_emission:
            emit_input = jnp.concatenate([x_0, y_minus_1], axis=-1)
        else:
            emit_input = x_0

        return p.prior_dist.logpdf(x_0, model_params.prior) \
            + _emission_logpdf(p.emission_kernel, y_0, emit_input, model_params.emission, mask_0)


    grad_log_l_0 = jax.vmap(jax.grad(_log_l_0, argnums=1), in_axes=(0, None))(x_0, unformatted_theta_0)
   

    def _h(x_0):

        if hasattr(p, 'ar_emission') and p.ar_emission:
            emit_input = jnp.concatenate([x_0, y_minus_1], axis=-1)
        else:
            emit_input = x_0

        return p.prior_dist.logpdf(x_0, theta.prior) \
            + _emission_logpdf(p.emission_kernel, y_0, emit_input, theta.emission, mask_0)


    H_0 = jax.vmap(_h)(x_0)

    F_0 = tree_map(lambda x: jnp.zeros_like(x), carry_m1['stats']['F'])
    G_0 = tree_map(lambda x: x, grad_log_l_0)
    
    carry = {'stats':{'F':F_0, 
                      'H':H_0,
                      'G':G_0},
            's':s_0,
            'base_s':base_s, 
            'x':x_0,
            'log_q':log_q_0,
            'grad_log_q':grad_log_q_0}
    
    dummy_nll = 0.0
    dummy_ess = jnp.full((num_samples,), float(num_samples))
    return carry, (params_q_0, q.backwd_params_from_states((s_0, s_0), q.format_params(unformatted_phi_0)), dummy_ess)

def compute_one_step_predictive_nll(rng_key, p_hmm, theta, x_tm1, y_true, y_tm1=None): # <--- 1. Add y_tm1
    """
    Computes -log p(y_t | y_{1:t-1}) using the particles x_{t-1}.
    If AR-HMM is enabled, it conditions on y_{t-1} as well.
    """
    N = x_tm1.shape[0]

    # 1. Sample particles for next step (Transition)
    # x_tm1 -> x_t
    keys = jax.random.split(rng_key, N)
    x_t_prior = jax.vmap(lambda k, x: p_hmm.transition_kernel.sample(k, x, theta.transition))(
        keys, x_tm1
    )
    
    # 2. Define the Log-Prob function (Emission)
    def log_prob_fn(x_particle):
        # Check if we need to concatenate y_{t-1}
        if hasattr(p_hmm, 'ar_emission') and p_hmm.ar_emission and (y_tm1 is not None):
            # Concatenate State (5,) + Prev Obs (8,) -> Input (13,)
            emit_input = jnp.concatenate([x_particle, y_tm1], axis=-1)
        else:
            emit_input = x_particle
            
        return p_hmm.emission_kernel.logpdf(y_true, emit_input, theta.emission)

    # 3. Compute weights for all particles
    log_weights = jax.vmap(log_prob_fn)(x_t_prior)
    
    # 4. Aggregate (Log-Sum-Exp)
    # log p(y) = logsumexp(log_weights) - log(N)
    log_pred_density = jax.scipy.special.logsumexp(log_weights) - jnp.log(N)
    
    return -log_pred_density








def update_elbo_score_gradients(carry_tm1, input_t, **kwargs):
    
    # Main update function

    p:HMM = kwargs['p']
    q:BackwardSmoother = kwargs['q']
    num_samples = kwargs['num_samples']
    resampling = kwargs['resampling']
    bptt_depth = kwargs['bptt_depth']
    mcmc = kwargs['mcmc']
    normalizer = kwargs['normalizer']

    t, T, key_t, unformatted_phi_t,unformatted_theta_t = input_t['t'], input_t['T'], input_t['key'], input_t['phi'],input_t['theta']
    
    
    key_nll, key_t = jax.random.split(key_t, 2)
    
    ys_for_bptt = input_t['ys_bptt']
    y_t = ys_for_bptt[-1]
    
    y_tm1 = ys_for_bptt[-2]
    
    
    mask_t = input_t['mask'][-1]
    # This theta is the true value of theta
    x_tm1, base_s_tm1, s_tm1, stats_tm1, theta_true = carry_tm1['x'], carry_tm1['base_s'], carry_tm1['s'], carry_tm1['stats'], carry_tm1['theta_true']
    

    theta:HMM.Params = p.format_params(jax.lax.stop_gradient(unformatted_theta_t),precompute=['prec'])
    
    
    raw_nll = compute_one_step_predictive_nll(key_nll,p,theta,
        x_tm1,
        y_t,
        y_tm1
    )
    
    
    
    
    log_q_tm1 = carry_tm1['log_q']
    
   
    # # #Model stat
    H_tm1 =  stats_tm1['H']
    F_tm1 = stats_tm1['F']
    G_tm1 = stats_tm1['G']
    
    

    def get_states(phi):
        if bptt_depth == 1:
            s_t = q.new_state(y_t, s_tm1, phi)
            return s_t, (s_tm1, s_t)
        
        return q.get_states(t, 
                            base_s_tm1,
                            ys_for_bptt, 
                            phi)


    def _log_q_tm1_t(unformatted_phi, x_tm1, x_t):
        phi = q.format_params(unformatted_phi)
        
        _, (s_tm1, s_t) = get_states(phi)
        params_q_tm1_t = q.backwd_params_from_states((s_tm1, s_t), phi)

        log_q_tm1_t = q.backwd_kernel.logpdf(x_tm1, 
                                             x_t, 
                                             params_q_tm1_t)
        return log_q_tm1_t, params_q_tm1_t
    
    def _log_q_t(unformatted_phi, key):
        phi = q.format_params(unformatted_phi)
        base_s_t, (_ , s_t) = get_states(phi)
        
        params_q_t = q.filt_params_from_state(s_t, phi)
        x_t = q.filt_dist.sample(key, params_q_t)
        x_t = jax.lax.stop_gradient(x_t)
        return q.filt_dist.logpdf(x_t, params_q_t), (x_t, base_s_t, s_t, params_q_t)
    
    def _log_q_t_and_dummy_grad(unformatted_phi, key):
        log_q_t, (x_t, base_s_t, s_t, params_q_t) = _log_q_t(unformatted_phi, key)
        dummy_grad = tree_map(lambda x: jnp.zeros_like(x[0]), carry_tm1['grad_log_q'])
        return (log_q_t, (x_t, base_s_t, s_t, params_q_t)), dummy_grad
    
    def _log_q_t_and_grad(unformatted_phi, key):
        return jax.value_and_grad(_log_q_t, has_aux=True)(
                                                        unformatted_phi, 
                                                        key)
    
    #def _log_l_t(unformatted_theta, x_tm1, x_t):
    #    theta_current = p.format_params(unformatted_theta)
    #    log_p_trans = p.transition_kernel.logpdf(x_t, x_tm1, theta_current.transition)
    #    log_p_emit  = p.emission_kernel.logpdf(y_t, x_t, theta_current.emission)
    #    return log_p_trans + (log_p_emit)
        
    def _log_l_t(unformatted_theta, x_tm1, x_t):
        theta_current = p.format_params(unformatted_theta)
        log_p_trans = p.transition_kernel.logpdf(x_t, x_tm1, theta_current.transition)

        if hasattr(p, 'ar_emission') and p.ar_emission:
            # Concatenate state and previous observation
            emit_input = jnp.concatenate([x_t, y_tm1], axis=-1)
        else:
            emit_input = x_t
            
        log_p_emit = _emission_logpdf(p.emission_kernel, y_t, emit_input, theta_current.emission, mask_t)

        
        return log_p_trans + log_p_emit
        
    def update(key_t):
    
        if resampling:
            key_new_sample, key_resampling = jax.random.split(key_t, 2)
        else: 
            key_new_sample = key_t
        

        (log_q_t, (x_t, base_s_t, s_t, params_q_t)), grad_log_q_t = lax.cond(t == T, 
                                                _log_q_t_and_grad,
                                                _log_q_t_and_dummy_grad, 
                                                unformatted_phi_t, 
                                                key_new_sample)
        
        
        
        
        
        """
        def _h(x_tm1, log_q_tm1_t):
            log_p_trans = p.transition_kernel.logpdf(x_t, x_tm1, theta.transition)
            log_p_emit = p.emission_kernel.logpdf(y_t, x_t, theta.emission)
            #return (log_p_trans + log_p_emit)*mask_t - log_q_tm1_t
            return log_p_trans + (log_p_emit) - log_q_tm1_t """
            
        def _h(x_tm1, log_q_tm1_t):
            # --- FIX: Concatenate y_tm1 for the Control Variate too ---
            if hasattr(p, 'ar_emission') and p.ar_emission:
                # Input must be [State, Prev_Obs] -> Size 13
                emit_input = jnp.concatenate([x_t, y_tm1], axis=-1)
            else:
                emit_input = x_t
            # ----------------------------------------------------------
    
            log_p_trans = p.transition_kernel.logpdf(x_t, x_tm1, theta.transition)
            
            # USE emit_input HERE instead of x_t
            log_p_emit = _emission_logpdf(p.emission_kernel, y_t, emit_input, theta.emission, mask_t)
            
            return log_p_trans + log_p_emit - log_q_tm1_t
        
        
        _vmaped_h = jax.vmap(_h, in_axes=(0,0))
        

        if not resampling: 
            #IS
            log_q_tm1_t, params_q_tm1_t = jax.vmap(_log_q_tm1_t,
                                in_axes=(None,0,None))(unformatted_phi_t, 
                                                       x_tm1, 
                                                       x_t)
            
            # 2. Weights (Unnormalized for Standard IS)
            log_w_t = log_q_tm1_t - log_q_tm1
            w_t = jnp.exp(log_w_t)
            
            # 3. Control Variate & H_t
            h_t = _vmaped_h(x_tm1, log_q_tm1_t)
            
            # The accumulated return for each particle
            current_return = H_tm1 + h_t
            
            # Variance Reduction: Calculate Weighted Mean
            sum_w = jnp.sum(w_t) + 1e-10
            weighted_mean = jnp.sum(w_t * current_return) / sum_w
            
            # --- THE FIX: Define H_t ---
            # In your architecture, H_t is passed to the next step as the global baseline.
            # It matches the 'jnp.sum' behavior from the resampling block.
            H_t = weighted_mean
            
            # The Control Variate is this same mean (stopped gradient)
            control_variate = jax.lax.stop_gradient(weighted_mean)
            
            # The centered signal for each particle
            signal_t = current_return - control_variate

            # 4. Gradients
            sub_grad_log_q_tm1_t, _ = jax.vmap(jax.grad(_log_q_tm1_t, has_aux=True),
                                    in_axes=(None,0,None))(unformatted_phi_t, 
                                                           x_tm1, 
                                                           x_t)
            
            sub_grad_log_l_t = jax.vmap(jax.grad(_log_l_t, has_aux=False, allow_int=True),
                                    in_axes=(None,0,None))(unformatted_theta_t, 
                                                           x_tm1, 
                                                           x_t)

            # 5. Update F and G (Using vmap for broadcasting)
            
            # Update F: w * (F + grad * signal)
            F_t = tree_map(lambda F, grad: jax.vmap(lambda w, F, sig, g: w * (F + g * sig))(
                                                    w_t, 
                                                    F, 
                                                    signal_t, 
                                                    grad), 
                           F_tm1, 
                           sub_grad_log_q_tm1_t)

            # Update G: w * (G + grad_log_l)
            G_t = tree_map(lambda G, grad: jax.vmap(lambda w, G, g: w * (G + g))(
                                                    w_t, 
                                                    G, 
                                                    grad), 
                           G_tm1, 
                           sub_grad_log_l_t)

            # 6. Average Results (Standard IS 1/N sum)
            F_t = tree_map(lambda x: jnp.mean(x, axis=0), F_t)
            G_t = tree_map(lambda x: jnp.mean(x, axis=0), G_t)
            
            
            #SNIS without bckwrd sampling
            """
            (log_q_tm1_t, params_q_tm1_t), grad_log_q_tm1_t = jax.vmap(jax.value_and_grad(_log_q_tm1_t, has_aux=True),
                                                    in_axes=(None,0,None))(unformatted_phi_t, 
                                                                        x_tm1, 
                                                                        x_t)
                                                                           
                                                                           
            grad_log_l_t =  jax.vmap(jax.grad(_log_l_t, has_aux=False,allow_int = True),
                                        in_axes=(None,0,None))(unformatted_theta_t, 
                                                            x_tm1, 
                                                            x_t)   
                                                               
                                                               
                                                

            h_t = _vmaped_h(x_tm1, log_q_tm1_t)
            
            log_w_t = log_q_tm1_t - log_q_tm1
            w_t = normalizer(log_w_t)
            
            log_w_theta_t = h_t
            w_theta_t = normalizer(log_w_theta_t)
            
            H_t = jax.vmap(lambda w, H, h: w * (H+h))(w_t, H_tm1, h_t)
            H_t = jnp.sum(H_t, axis=0)

            control_variate = H_t
            control_variate = jax.lax.stop_gradient(H_t)
            

            # log_w_t = jax.vmap(q.log_fwd_potential, 
            #                    in_axes=(0,None,None))(x_tm1, 
            #                                           x_t, 
            #                                           q.format_params(unformatted_phi_t))


            F_t = tree_map(lambda F, grad_log_backwd: jax.vmap(lambda w, F, H, h, grad_log_backwd: w*(F + grad_log_backwd*(H+h-control_variate)))(
                                                        w_t, 
                                                        F, 
                                                        H_tm1,
                                                        h_t, 
                                                        grad_log_backwd), 
                                                        F_tm1, 
                                                        grad_log_q_tm1_t)
            
            F_t = tree_map(lambda x: jnp.sum(x, axis=0), F_t)
            
    
            
            G_t = tree_map(lambda G,grad_log_l: jax.vmap(lambda w,G,grad_log_l: w*(G + grad_log_l))(
                                                            w_theta_t,
                                                            G,
                                                            grad_log_l),
                                                            G_tm1,
                                                            grad_log_l_t)
            
            
            G_t = tree_map(lambda x: jnp.sum(x, axis=0), G_t)
            """
 
        else: 
            log_q_tm1_t, params_q_tm1_t = jax.vmap(_log_q_tm1_t,
                                in_axes=(None,0,None))(unformatted_phi_t, 
                                                    x_tm1, 
                                                    x_t)
                                                       
            # log_l_t = jax.vmap(_log_l_t,
            #                    in_axes =(None,0,None))(unformatted_theta_t,
            #                                            x_tm1,x_t)
                               
            

            log_w_t = log_q_tm1_t - log_q_tm1
            
            
            
            h_t = _vmaped_h(x_tm1, log_q_tm1_t)
            
            if mcmc:

                # new version of blackjax
                backwd_sampler = blackjax.irmh(
                    lambda i: log_w_t[i],
                    lambda key: jax.random.choice(key, a=num_samples)
                )
            
                def _backwd_sample_step(state, x):
                    step_nb, key = x
            
                    def _init(state, key):
                        return backwd_sampler.init(jax.random.choice(key, a=num_samples))
                    
                    def _step(state, key):
                        return backwd_sampler.step(key, state)[0]
                    
                    new_state = jax.lax.cond(step_nb > 0, _step, _init, state, key)
                    return new_state, new_state.position
            
                n_mcmc_steps = 20  # <-- you set how many steps you want here
                K = 10  # <-- you set how many backward samples you want
            
                # Run MCMC
                all_positions = jax.lax.scan(
                    _backwd_sample_step,
                    init=backwd_sampler.init(0),
                    xs=(jnp.arange(n_mcmc_steps), jax.random.split(key_resampling, n_mcmc_steps))
                )[1]
            
                # Skip the init step (position[0]) and take n_backsamples
                backwd_indices = all_positions[1:1+K]
                
            else:
                # Backwards samples
                K = 2
                
                w_t = normalize(log_w_t)
                

                ess = 1.0 / jnp.sum(jnp.square(w_t))
                
                backwd_indices = jax.random.choice(key_resampling, 
                                                   a=num_samples, 
                                                   p=w_t, 
                                                   shape=(K,))
            
            
            # Particles and H with backwards indices
            # Shape : backwdxdim
            sub_x_tm1 = x_tm1[backwd_indices]
            sub_x_tm1_theta = x_tm1[backwd_indices]
            
            sub_H_tm1 = H_tm1[backwd_indices]
            sub_log_q_tm1_t = log_q_tm1_t[backwd_indices]
            sub_x_t = x_t[backwd_indices]
            # Joint density l_t dim: 
            sub_h_t = _vmaped_h(sub_x_tm1, 
                                sub_log_q_tm1_t)
            

            
            
            

            H_t = jnp.mean(sub_H_tm1 + sub_h_t, axis=0)
            
            # Old cv
            control_variate = H_t
            control_variate = jax.lax.stop_gradient(H_t)
            #New cv 
            cv = lax.stop_gradient(jnp.mean(H_t))
            
            
            # grad for Parameter of var distribution dim: 
            sub_grad_log_q_tm1_t, _ = jax.vmap(jax.grad(_log_q_tm1_t, has_aux=True),
                                        in_axes=(None,0,None))(unformatted_phi_t, 
                                                            sub_x_tm1, 
                                                            x_t)
                                                               
            sub_grad_log_l_t =  jax.vmap(jax.grad(_log_l_t, has_aux=False,allow_int = True),
                                        in_axes=(None,0,None))(unformatted_theta_t, 
                                                            sub_x_tm1_theta, 
                                                            x_t)    
            F_t = tree_map(lambda F, sub_grad_log_backwd: jax.vmap(lambda F, H, h, grad_log_backwd: F + grad_log_backwd*(H+h-control_variate))(
                                                                    F[backwd_indices], 
                                                                    sub_H_tm1,
                                                                    sub_h_t, 
                                                                    sub_grad_log_backwd), 
                                                                    F_tm1, 
                                                                    sub_grad_log_q_tm1_t)
            
        
            
            G_t = tree_map(lambda G,sub_grad_log_l: jax.vmap(lambda G,grad_log_l: G + grad_log_l)(
                                                            G[backwd_indices],
                                                            sub_grad_log_l),
                                                            G_tm1,
                                                            sub_grad_log_l_t)


            
            F_t = tree_map(lambda x: jnp.mean(x, axis=0), F_t)
            G_t = tree_map(lambda x: jnp.mean(x, axis=0), G_t)
            

            
        return F_t, H_t,G_t, x_t, log_q_t, grad_log_q_t, base_s_t, s_t, params_q_t, tree_get_idx(0,params_q_tm1_t),ess

    F_t, H_t,G_t, x_t, log_q_t, grad_log_q_t, base_s_t, s_t, params_q_t, params_q_tm1_t,ess_t = jax.vmap(update)(jax.random.split(key_t, num_samples))

    # same_structure = tree_util.tree_structure(F_t) == tree_util.tree_structure(G_t)
    # print(f"same in update= {same_structure}")
#    print(f"update G = {G_t}")
    carry_t = {'stats':{'F':F_t, 'H':H_t,'G':G_t},
            'base_s':tree_get_idx(0, base_s_t), 
            's':tree_get_idx(0, s_t),
            'x':x_t,
            'log_q':log_q_t,
            'grad_log_q':grad_log_q_t}
    
    

    return carry_t, (tree_get_idx(0,params_q_t), tree_get_idx(0, params_q_tm1_t),ess_t)

def postprocess_elbo_score_gradients(carry, 
                                     **kwargs):

        H_T = carry['stats']['H']
        log_q_T = carry['log_q']
        F_T = carry['stats']['F']
        G_T = carry['stats']['G']
        
        grad_log_q_T = carry['grad_log_q']
        
        elbo = jnp.mean(H_T - log_q_T, axis=0)


        moving_average_H = jax.lax.stop_gradient(elbo)
#        moving_average_H = jax.lax.stop_gradient(jnp.mean(H_T, axis=0))
        # I think we need this line to ensure unbiase 
        
#        moving_average_H = jax.lax.stop_gradient(elbo)



        
        grad = tree_map(lambda grad_log_q, F: \
                        jnp.mean(jax.vmap(lambda a,b,c: (a-moving_average_H)*b + c)
                                (H_T, grad_log_q, F), 
                                axis=0), grad_log_q_T, F_T)
            
        grad_model = tree_map(lambda G: jnp.mean(G,axis=0),G_T)
        
        # grad_model_B = tree_map(lambda B: jnp.mean(B,axis=0),B_T)
        # grad_model_diff = tree_map(lambda A,B: A - B,
        #                           grad_model, 
        #                           grad_model_B)

        return elbo, grad,grad_model




OnlineELBO = lambda p, q, num_samples, **options: OnlineVariationalAdditiveSmoothing(          
                                                    p, 
                                                    q,
                                                    online_elbo_functional,
                                                    init_carry_fn=init_carry,
                                                    init_fn=init_PaRIS,
                                                    update_fn=update_PaRIS,
                                                    preprocess_fn=lambda x, **kwargs:x,
                                                    postprocess_fn=postprocess_PaRIS,
                                                    num_samples=num_samples,
                                                    **options)

OnlineELBOScoreGradients = lambda p, q, num_samples, **options: OnlineVariationalAdditiveSmoothing(
                                                                p, 
                                                                q, 
                                                                online_elbo_functional,
                                                                init_carry_fn=init_carry_elbo_score_gradients, 
                                                                init_fn=init_elbo_score_gradients,
                                                                update_fn=update_elbo_score_gradients,
                                                                preprocess_fn=preprocess_for_bptt,
                                                                postprocess_fn=postprocess_elbo_score_gradients,
                                                                num_samples=num_samples, 
                                                                **options)
