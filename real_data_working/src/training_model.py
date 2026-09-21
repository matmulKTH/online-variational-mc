from src.offline_smoothing import *
from src.online_smoothing_model import *
from src.stats.hmm import * 
from src.variational.sequential_models import *

# import tensorflow as tf 
from jax.tree_util import tree_flatten
import jax
from jax import vmap, value_and_grad, numpy as jnp
import multiprocessing
import optax 
from time import time
from jax_tqdm import scan_tqdm
from jax.tree_util import tree_map_with_path,FlattenedIndexKey

def define_frozen_tree(key, frozen_params, q, theta_star):

    # key_theta, key_phi = random.split(key, 2)

    frozen_phi = q.get_random_params(key)
    frozen_phi = tree_map(lambda x: '', frozen_phi)

    if 'prior' in frozen_params:
        if isinstance(q, LinearGaussianHMM) or isinstance(q, JohnsonSmoother):
            frozen_phi.prior = theta_star.prior
        elif isinstance(q, NeuralBackwardSmoother):
            raise NotImplementedError


    if 'covariances' in frozen_params: 
        frozen_phi.transition.noise.scale = theta_star.transition.noise.scale
    
    return frozen_phi



def freeze_hmm_params(params: HMM.Params,
                      params_true: HMM.Params,
                      freeze_keys: list[str],
                      delay_keys: list[str] = None): # <--- NEW ARGUMENT
    """
    Returns:
      new_params: parameters with stop_gradient applied where frozen
      label_tree: tree of strings ('train', 'frozen', 'delayed') for optax
    """
    if delay_keys is None:
        delay_keys = []

    # Helper to determine label for a leaf
    def get_label(is_frozen, is_delayed):
        if is_frozen: return 'frozen'
        if is_delayed: return 'delayed'
        return 'train'

    # 1. Parse Flags
    # Frozen flags
    fz_prior    = "prior"            in freeze_keys
    fz_t_map    = "transition.map"   in freeze_keys or "transition" in freeze_keys
    fz_t_noise  = "transition.noise" in freeze_keys or "transition" in freeze_keys
    fz_e_map    = "emission.map"     in freeze_keys or "emission"   in freeze_keys
    fz_e_noise  = "emission.noise"   in freeze_keys or "emission"   in freeze_keys

    # Delayed flags (New!)
    dl_prior    = "prior"            in delay_keys
    dl_t_map    = "transition.map"   in delay_keys or "transition" in delay_keys
    dl_t_noise  = "transition.noise" in delay_keys or "transition" in delay_keys
    dl_e_map    = "emission.map"     in delay_keys or "emission"   in delay_keys
    dl_e_noise  = "emission.noise"   in delay_keys or "emission"   in delay_keys

    # 2. Build the Label Tree
    label_prior    = jax.tree.map(lambda _: get_label(fz_prior, dl_prior), params.prior)
    label_t_map    = jax.tree.map(lambda _: get_label(fz_t_map, dl_t_map), params.transition.map)
    label_t_noise  = jax.tree.map(lambda _: get_label(fz_t_noise, dl_t_noise), params.transition.noise)
    label_e_map    = jax.tree.map(lambda _: get_label(fz_e_map, dl_e_map), params.emission.map)
    label_e_noise  = jax.tree.map(lambda _: get_label(fz_e_noise, dl_e_noise), params.emission.noise)

    # Reconstruct the tree structure
    label_transition = type(params.transition)(map=label_t_map, noise=label_t_noise)
    label_emission   = type(params.emission)(map=label_e_map, noise=label_e_noise)
    
    label_tree = type(params)(
        prior      = label_prior,
        transition = label_transition,
        emission   = label_emission
    )

    # 3. Build new_params (Stop gradients only for 'frozen')
    # We reuse the boolean logic just for stop_gradient application
    # Note: We do NOT stop gradients for 'delayed' params here. Optax handles the zeroing.
    
    def apply_stop(p, label):
        if label == 'frozen':
            return lax.stop_gradient(p) # Or replace with params_true
        return p

    # If you want to swap in params_true for frozen ones:
    def swap_and_stop(p, p_true, label):
        if label == 'frozen':
            return lax.stop_gradient(p_true)
        return p

    new_params = jax.tree.map(swap_and_stop, params, params_true, label_tree)

    return new_params, label_tree





def stop_grads_on_mask(params, mask):
    def maybe_stop(p, m):
        if not m:
            # Convert Python int/float to JAX float so autodiff won't crash
            if isinstance(p, (int, float)):
                p = jnp.asarray(p, dtype=jnp.float32)
            elif isinstance(p, jax.Array) and jnp.issubdtype(p.dtype, jnp.integer):
                p = p.astype(jnp.float32)
            return lax.stop_gradient(p)
        return p
    return jax.tree.map(maybe_stop, params, mask)

def rmse_pytree(true_params, guess_params,mask):
    """
    Compute RMSE between two parameter PyTrees, but **only** over the leaves
    where mask == True.  Assumes all three pytrees have the identical structure.
    """
    # 1) squared error at every leaf
    def squared_error(x, y):
        return jnp.mean((x - y) ** 2)

    se_tree = jax.tree.map(squared_error, true_params, guess_params)

    se_leaves,   _ = tree_flatten(se_tree)
    mask_leaves, _ = tree_flatten(mask)

    selected = [se for se, m in zip(se_leaves, mask_leaves) if m]
    if len(selected) == 0:
        return 0.0

    return jnp.sqrt(jnp.mean(jnp.stack(selected)))


def mae_pytree(true_params, guess_params, mask):

    # 1) absolute error at every leaf
    def abs_error(x, y):
        return jnp.mean(jnp.abs(x - y))

    transition_error = jax.tree.map(abs_error,true_params.transition.map,guess_params.transition.map)
    emission_error = jax.tree.map(abs_error,true_params.emission.map,guess_params.emission.map)

    

    # 4) average across all selected leaves
    return (transition_error,emission_error)



    
class SVITrainer:

    def __init__(self, 
                p:HMM, 
                theta_star,
                theta_init,
                q:BackwardSmoother, 
                optimizer, 
                lr,
                lr_model,
                optim_options,
                num_epochs, 
                seq_length,
                num_samples=1, 
                frozen_params='',
                num_seqs=1,
                training_mode='offline',
                elbo_mode='autodiff_on_batch'):
        
        self.num_epochs = num_epochs
        self.q = q 
        self.seq_length = seq_length
        self.q.print_num_params()
        self.p = p

        self.theta_star = theta_star
        
        delay_params = []
        theta_init,label_tree = freeze_hmm_params(theta_init,theta_star, frozen_params,delay_params)
        
        
        self.theta_init = theta_init

        self.theta_mask = label_tree
        if theta_star is not None:
            self.formatted_theta_star = self.p.format_params(theta_star,precompute=['prec'])
        else:
            self.formatted_theta_star = theta_star
        
        self.formatted_theta_init = self.p.format_params(theta_init, precompute=['prec'])
        self.frozen_params = frozen_params

        self.num_seqs = num_seqs
        self.elbo_mode = elbo_mode
        self.training_mode = training_mode

        if 'share_params' in elbo_mode:
            print('Using transition and prior from true model.')
            if isinstance(q, LinearGaussianHMM):
                def build_params(params):
                    return HMM.Params(
                                    prior=theta_star.prior,
                                    transition=theta_star.transition,
                                    emission=params) 
                def extract_params(params):
                    return params.emission
            elif isinstance(q, JohnsonSmoother):
                def build_params(params):
                    return JohnsonParams(prior=theta_star.prior,
                                         transition=theta_star.transition,
                                         net=params)
                def extract_params(params):
                    return params.net
            elif isinstance(q, NeuralBackwardSmoother):
                def build_params(params):
                    return NeuralBackwardSmoother.Params(prior=params[0], 
                                                         backwd=theta_star.transition,
                                                         state=params[1],
                                                         filt=params[2])
                def extract_params(params):
                    return params.prior, params.state, params.filt
        else:
            def build_params(params):
                return params 
            def extract_params(params):
                return params
            
        self._build_params = build_params
        self._extract_params = extract_params

        if isinstance(p, LinearGaussianHMM) and isinstance(q, LinearGaussianHMM):
            print('Monitor ELBO is analytical.')
            monitor_elbo = LinearGaussianELBO(p, q)
            self.monitor_elbo = lambda _ , obs_seq, compute_up_to, theta, phi: monitor_elbo(obs_seq, 
                                                                                            compute_up_to,
                                                                                            theta, 
                                                                                            phi)
        
        else: 
            self.monitor_elbo = None
            print('Not monitoring the ELBO.')

        if 'streaming' in training_mode:
            self.online_difference = 'difference' in training_mode
            self.num_grad_steps = int(training_mode.split(',')[1])
            streaming = True
            if 'recompute' in training_mode:
                self.online_batch_size = 2
            else: 
                self.online_batch_size = 1
            self.reset = False
                
        else: 
            streaming = False
            self.online_batch_size, self.num_grad_steps = int(training_mode.split(',')[1]), \
                                                int(training_mode.split(',')[2])
            self.reset = 'reset' in training_mode
        

        self.streaming = streaming
        self.monitor = 'monitor' in elbo_mode

        if not self.training_mode == 'closed_form':
            self.elbo_options = {}
            if 'score' in elbo_mode: 
                for option in ['resampling', 'mcmc']:
                    self.elbo_options[option] = True if option in elbo_mode else False

                if 'bptt_depth' in elbo_mode: 
                    self.elbo_options['bptt_depth'] = int(elbo_mode.split('bptt_depth')[1].split('_')[1])
                
                if 'unnormalized' in elbo_mode:
                    self.elbo_options['normalizer'] = lambda x: jnp.exp(x) / x
                else:
                    self.elbo_options['normalizer'] = exp_and_normalize

                self.elbo_options['streaming'] = True if self.streaming else False
        
        def optimizer_update_fn(params, updates):
            new_params = optax.apply_updates(params, updates)
            return new_params
        
        self.optimizer_update_fn = optimizer_update_fn


        self.trainable_params = tree_map(lambda x: x == '', self.frozen_params)

        
        
        #%% Learning schedule
        if   'linear_sched'  in optim_options:
            lr_schedule = optax.linear_schedule(
                init_value=base_lr * tiny_factor,
                end_value=base_lr,
                transition_steps=warmup_steps,
            )
        elif 'warmup_cosine' in optim_options:
            lr_schedule = optax.warmup_cosine_decay_schedule(
                init_value=base_lr/10,
                peak_value=base_lr,
                warmup_steps=10,
                decay_steps=100,
                end_value=base_lr/10,
            )
        elif 'gamma'         in optim_options:
            gamma = float(optim_options.split(',')[-1].split('_')[1])
            lr_schedule = lambda step: (step+1)**(-gamma)
        else:
            lr_schedule = lr
            
        
        

        total_steps     = seq_length
        
        
        
        
        
        def make_robbins_monroe_schedule(base_lr, gamma=0.5, offset=1):
            """
            base_lr * (step + offset)^(-gamma)
            e.g. gamma = 0.5 gives 1/sqrt(t), gamma=1.0 gives 1/t decay.
            """
            def schedule(step):
                # ensure float
                t = step + offset
                return base_lr * (t ** ( - gamma ))
            return schedule
        
        def make_delayed_schedule(target_lr, delay_steps):
            """
            Returns 0.0 for the first 'delay_steps', then follows 'target_schedule'.
            """
            def schedule(step):
                # If step < delay: LR = 0.0
                # If step >= delay: LR = target_schedule(step - delay)
                # (We shift step so the decay starts fresh after the delay)
                return jnp.where(step < delay_steps, 0.0, target_lr)
            return schedule
        
        
        # choose your decay exponent and offset
        gamma_phi   = 0.1     # 1/sqrt(t) decay
        gamma_theta = 0.2    # a bit faster decay for model params?
        offset       = 40000
        
        # build the schedules
        phi_schedule   = make_robbins_monroe_schedule(lr,       gamma=gamma_phi,   offset=offset)
        theta_schedule = make_robbins_monroe_schedule(lr_model, gamma=gamma_theta, offset=offset)
        
        # plug into Optax
        opt_phi = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(learning_rate = lr)
        )
        self.optimizer = optax.apply_if_finite(opt_phi, max_consecutive_errors=10)
        
        #opt_theta = optax.chain(
        #    optax.clip_by_global_norm(1.0),
        #    optax.adamw(learning_rate=lr_model, weight_decay=1e-4)
        #)
        opt_theta = optax.chain(
                    optax.clip_by_global_norm(1.0),
                    optax.adam(learning_rate=lr_model) 
                )
                
        optimizer_theta_safe = optax.apply_if_finite(opt_theta, max_consecutive_errors=10)
                
        noise_schedule = make_delayed_schedule(lr_model,delay_steps= int(0.0*total_steps))
        opt_theta_delayed = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(learning_rate=noise_schedule))

        # 3. Define the Transforms Map
        txs = {
            'train':   optimizer_theta_safe,      # Use the normal wrapper
            'delayed': optax.apply_if_finite(opt_theta_delayed, max_consecutive_errors=10), # New!
            'frozen':  optax.set_to_zero(),
        }
        
        self.optimizer_model = optax.multi_transform(txs, label_tree)
        
        

        
        
        

        




        if isinstance(self.q, ConjugateForward):
            self.elbo = GeneralForwardELBO(self.p, 
                                           self.q, 
                                           num_samples)
            print('USING AUTODIFF ON FORWARD BATCH ELBO.')

            def elbo_and_grads_batch(key, ys, params):
                def f(params):
                    elbo, aux = self.elbo(key, 
                                            ys, 
                                            len(ys)-1, 
                                            self.formatted_theta_star, 
                                            q.format_params(params))
                    return -elbo / len(ys), aux 
                (neg_elbo, aux), neg_grad = jax.value_and_grad(f, has_aux=True)(params)
                return (-neg_elbo, neg_grad), aux                

        elif 'closed_form' in self.elbo_mode: 
            print('USING ANALYTICAL ELBO.')
            self.elbo = LinearGaussianELBO(self.p, self.q)
            def elbo_and_grads_batch(key, ys, params):
                def f(params):
                    elbo, aux = self.elbo(ys, 
                                        len(ys)-1, 
                                        self.formatted_theta_star, 
                                        q.format_params(params))
                    return -elbo / len(ys), aux 
                (neg_elbo, aux), neg_grad = jax.value_and_grad(f, has_aux=True)(params)
                return (-neg_elbo, neg_grad), aux
            self.elbo_step = None
            
        elif 'score' in self.elbo_mode:
            print('USING SCORE ELBO.')
            if 'truncated' in self.elbo_mode: 
                print('Using truncated gradients.')
                self.elbo = OnlineELBOScoreTruncatedGradients(
                                                self.p, 
                                                self.q, 
                                                num_samples=num_samples, 
                                                **self.elbo_options)
            else: 
                print('Using full gradients.')
                self.elbo = OnlineELBOScoreGradients(
                                                self.p, 
                                                self.q, 
                                                num_samples=num_samples, 
                                                **self.elbo_options)
                
                    
            def elbo_and_grads_batch(key, ys, params,params_model):
                carry, aux = self.elbo.batch_compute(
                                            key, 
                                            ys, 
                                            self.formatted_theta_star, 
                                            params,params_model)
                
                elbo, grad,grad_model = self.elbo.postprocess(carry)
                T = len(ys) - 1 
                elbo = elbo / (T+1)
                neg_grad = tree_map(lambda x: -x / (T+1), grad)
                neg_grad_model = tree_map(lambda x: -x /(T+1), grad_model)
                return (elbo, neg_grad,neg_grad_model), aux
                    
            self.elbo_step = self.elbo.step
            
                
        elif ('autodiff_on_batch' in self.elbo_mode) and self.reset:
            # This needs to be changed for model params as well 
            self.elbo = GeneralBackwardELBO(self.p, self.q, num_samples)
            print('USING AUTODIFF ON BACKWARD BATCH ELBO.')

            def elbo_and_grads_batch(key, ys, params):
                def f(params):
                    elbo, aux = self.elbo(key, 
                                            ys, 
                                            len(ys)-1, 
                                            self.formatted_theta_star, 
                                            q.format_params(params))
                    return -elbo / len(ys), aux 
                (neg_elbo, aux), neg_grad = jax.value_and_grad(f, has_aux=True)(params)
                return (-neg_elbo, neg_grad), aux

        else:
            print('ELBO mode not suitable for gradient accumulation.')
            raise NotImplementedError

        self.elbo_batch = elbo_and_grads_batch
        self.get_montecarlo_keys = get_keys

        if self.reset:
            init_carry = jnp.zeros((self.num_seqs,))
        else: 
            params = self.q.get_random_params(jax.random.PRNGKey(0))
            params = self._extract_params(params)


            # Model params init
            params_model = self.theta_init
            params_model = self._extract_params(params_model)
#            params_model = stop_grads_on_mask(params_model,self.theta_mask)
            
            init_carry = jax.vmap(self.elbo.init_carry, 
                                axis_size=self.num_seqs, in_axes=None)(self._build_params(params),
                                                                        self._build_params(params_model))

        self.init_carry = init_carry

        def update(key, 
                elbo_carry, 
                strided_ys,
                strided_mask,
                timesteps, 
                params,
                params_model):
        
            
            if self.reset:
                (elbo, neg_grad,neg_grad_model), aux = self.elbo_batch(key, strided_ys, params,params_model)

            else: 

                if self.streaming: 

                    def _step(carry, x):
                        key, t, strided_y,mask_slice = x
#                        print(f"usual t = {t}")
                        input_t = {'t':t, 
                                'key': key, 
                                'ys_bptt':strided_y, 
                                'mask': mask_slice,
                                'T':t,
                                'phi':params,
                                'theta':params_model}
                        carry_main = carry.copy()
                        
                        carry_main['theta_true'] = self.formatted_theta_star

                        new_carry, aux = self.elbo.step(carry_main, 
                                                    input_t)
                        
                        
                    
                        

                        return new_carry,(new_carry, aux)
                    
                    if 'recompute' in self.training_mode:
                        keys = jax.random.split(key, len(timesteps))

                        _ , (carries, aux) = jax.lax.scan(_step, 
                                                          init=elbo_carry, 
                                                          xs=(keys, timesteps, strided_ys),
                                                          unroll=len(timesteps))
                        elbo_carry = tree_get_idx(0, carries)
                        new_carry = tree_get_idx(-1, carries)
                    else: 


                        new_carry, (_, aux) = _step(elbo_carry, (key, timesteps[-1], strided_ys[-1],strided_mask[-1]))
                    
#                    print(f"elbo_carry (old carry) for timestep = {timesteps[-1]}, {elbo_carry.keys()}")
#                    print(f"new_carry (after update carry) for timestep = {timesteps[-1]}, {new_carry.keys()}")

                    # This is the new grad ELBO 
                    elbo_t, grad_t,grad_model_t = self.elbo.postprocess(new_carry)
                    

                    # Here we create the quantities for the intermediate step 


                    if self.online_difference:
                       
                        _,grad_tm1,grad_model_tm1 = self.elbo.postprocess(elbo_carry)
                        neg_grad = tree_map(lambda x,y: -(x-y), grad_t, grad_tm1)
                        neg_grad_model = tree_map(lambda x,y: -(x-y), grad_model_t, grad_model_tm1)
                        #neg_grad_model = tree_map(lambda x: -x / (timesteps[-1] + 1), grad_model_t)
                    else: 
                        # Here we take the old step:
                        
#        
                        neg_grad = tree_map(lambda x: -x / (timesteps[-1] + 1), grad_t)
                        neg_grad_model = tree_map(lambda x: -x / (timesteps[-1] + 1), grad_model_t)


                    elbo = elbo_t / (timesteps[-1]+1)
                    if not 'recompute' in self.training_mode:
                        elbo_carry = new_carry
                else: 
                    keys = jax.random.split(key, len(timesteps))
                    def _step(carry, x):
                        key, t, ys_bptt = x
                        input_t = {'t':t, 
                                'key': key, 
                                'ys_bptt':ys_bptt, 
                                'T':timesteps[-1],
                                'phi':params,
                                'theta':params_model}
                        
                        carry['theta_true'] = self.formatted_theta_star
                        carry, aux = self.elbo.step(carry, input_t)
                    
                        
                        return carry, aux
                
                    new_carry, aux = jax.lax.scan(_step, 
                                                init=elbo_carry, 
                                                xs=(keys, 
                                                    timesteps, 
                                                    strided_ys))
                    
                
                    elbo, grad,grad_model = self.elbo.postprocess(new_carry)
                    elbo_old,grad_old,grad_model_old = self.elbo.postprocess(elbo_carry)

                    # Classical gradient step
                    T = timesteps[-1]
                    elbo/=(T+1)
                    neg_grad = tree_map(lambda x: -x / (T+1), grad)
                    neg_grad_model = tree_map(lambda x: -x / (T+1), grad_model)

                    # Difference step 
                    #elbo/=(T+1)
                    #neg_grad = tree_map(lambda x,y: -(x-y), grad,grad_old)
                    #neg_grad_model = tree_map(lambda x,y: -(x-y), grad_model,grad_old_model)


            return elbo,neg_grad,neg_grad_model,elbo_carry,aux

                    
        
        self.update = update

    def timesteps(self, seq_length, key):

        all_timesteps = jnp.arange(0, seq_length)
        if key is None: 
            if self.streaming:
                # I included this here. Might be wrong for now testing 
                cnts = range(0, seq_length, self.online_batch_size)
            else:
                cnts = range(0, seq_length, self.online_batch_size)

        else: 
            cnts = jax.random.permutation(key, jnp.arange(0, seq_length, self.online_batch_size))
        
        for cnt in cnts:
            yield all_timesteps[cnt:cnt+self.online_batch_size]

    def fit(self, 
            key_params, 
            key_montecarlo, 
            data, 
            masks,
            args=None):

        params = self.q.get_random_params(key_params, args)
        params = self._extract_params(params)

        # Init parameter and optimizer for the model params which we wanna learn 
        params_model = self.theta_init
        params_model = self._extract_params(params_model)
        
        opt_state_model = self.optimizer_model.init(params_model)
        opt_state = self.optimizer.init(params)
        
        
        ys = data
        seq_length = self.seq_length
        keys = get_keys(key_montecarlo, 
                        seq_length // self.online_batch_size, 
                        self.num_epochs)
        
        strided_ys = jax.vmap(self.elbo.preprocess)(ys)
        strided_masks = jax.vmap(self.elbo.preprocess)(masks)
        
        def _step(step_carry, x):
            params,params_model, opt_state,opt_state_model, elbo_carry = step_carry                
            key, timesteps = x 



            strided_ys_on_timesteps = strided_ys[:,timesteps]
            strided_masks_on_timesteps = strided_masks[:, timesteps] # <--- NEW

            
            
            
            key, key_params = jax.random.split(key, 2)

            def inner_step(carry, x):
                inner_carry, params,params_model, opt_state,opt_state_model = carry
                key = x


                                # if 'truncated' in self.elbo_mode:
                #     new_filt_mean = self.p.transition_kernel.map(params.filt.mean,  
                #                                                 self.formatted_theta_star.transition).mean
                #     params = NonAmortizedBackwardSmoother.Params(backwd=params.backwd,
                #                                                 filt=Gaussian.Params(mean=new_filt_mean,
                #                                                                     scale=params.filt.scale))
                elbo, neg_grad,neg_grad_model, new_carry, aux = jax.vmap(self.update, in_axes=(0, 0, 0,0, None, None,None))(
                                                            jax.random.split(key, len(strided_ys_on_timesteps)), 
                                                            lax.cond(timesteps[-1] == 0, 
                                                                     lambda x:x, 
                                                                     lambda x:elbo_carry,
                                                                     inner_carry),
                                                            strided_ys_on_timesteps,
                                                            strided_masks_on_timesteps,
                                                            timesteps, 
                                                            self._build_params(params),
                                                            self._build_params(params_model))
                # Updates for var params
                neg_grad = self._extract_params(neg_grad)
                neg_grad = jax.tree.map(jnp.nan_to_num, neg_grad)
                neg_grad = tree_map(partial(jnp.mean, axis=0), neg_grad)

                updates, opt_state = self.optimizer.update(neg_grad, 
                                                            opt_state, 
                                                            params)
                
                new_params = self.optimizer_update_fn(params, updates)
                
                
                # Updates for model params
                neg_grad_model = self._extract_params(neg_grad_model)
                neg_grad_model = jax.tree.map(jnp.nan_to_num, neg_grad_model)
                neg_grad_model = tree_map(partial(jnp.mean,axis=0),neg_grad_model)
                
                
                
                updates_model, opt_state_model = self.optimizer_model.update(neg_grad_model, 
                                                            opt_state_model, 
                                                            params_model)
                
                new_params_model = self.optimizer_update_fn(params_model, updates_model)
                
                if self.theta_star is None:
                    rmse = None 
                else:
                    rmse = mae_pytree(self.theta_star,self._build_params(new_params_model),self.theta_mask)


                return (new_carry, 
                        new_params, 
                        new_params_model,
                        opt_state,opt_state_model), \
                        (jnp.mean(elbo, axis=0), aux,rmse)
            



            (elbo_carry, params,params_model, opt_state,opt_state_model), (elbos, aux,rmse) = jax.lax.scan(inner_step, 
                                                        init=(elbo_carry, params,params_model, opt_state,opt_state_model), 
                                                        xs=jax.random.split(key, 
                                                                            self.num_grad_steps))



            if 'truncated' in self.elbo_mode:

                ## using all the same tricks than Campbell 
                transition_map = lambda x: self.p.transition_kernel.map(x, 
                                                                        self.formatted_theta_star.transition).mean
                new_filt_mean = transition_map(params.filt.mean)
                
                jac_transition_map = jax.jacobian(transition_map)(params.filt.mean)
                transition_cov = self.formatted_theta_star.transition.noise.scale.cov
                new_filt_cov = jac_transition_map @ params.filt.scale.cov @ jac_transition_map.T + transition_cov # impact of this is small but that's what they do
                new_filt_cov_chol = cholesky(new_filt_cov)
                next_step_params = NonAmortizedBackwardSmoother.Params(backwd=params.backwd,
                                                                            filt=Gaussian.Params(mean=new_filt_mean, 
                                                                                                 scale=Scale(cov_chol=jnp.diagonal(new_filt_cov_chol))))
                opt_state = self.optimizer.init(next_step_params)

            else:
                next_step_params = params
                next_step_params_model = params_model
                
            # if not isinstance(self.q, NonAmortizedBackwardSmoother):
            return (next_step_params,next_step_params_model, opt_state,opt_state_model, elbo_carry), (elbos, aux, params,params_model,rmse)
        
        # absolute_step_nb = 0


        if self.monitor: 
            monitor_elbo = lambda key, ys, phi:self.monitor_elbo(
                                                                key, 
                                                                ys, 
                                                                len(ys)-1, 
                                                                self.formatted_theta_star, 
                                                                self.q.format_params(phi))[0] / len(ys)
        else: 
            monitor_elbo = lambda *args: 0.0
            
        elbo_carry = self.init_carry


        if self.streaming:
            all_timesteps = jnp.expand_dims(jnp.arange(0, seq_length), 
                                                axis=-1)
        else: 
            all_timesteps = jnp.array(list(self.timesteps(seq_length, None)))

        # For the new alg
#        all_timesteps = all_timesteps-1

        if self.streaming and self.num_epochs == 1: 

            @scan_tqdm(len(all_timesteps))
            def step(carry, x):
                return _step(carry, x[1:])
        else: 
            def step(carry, x):
                return _step(carry, x[1:])


        # if self.profile: 
        #     with jax.profiler.trace("/tmp/jax-trace", create_perfetto_link=True):
        #         # Run the operations to be profiled
        #         key = jax.random.PRNGKey(0)
                
        

        if self.streaming and self.num_epochs == 1: 
            print('Streaming on a single sequence only once.')
            def _epoch_step(carry, x):
                params,params_model, opt_state,opt_state_model, elbo_carry = carry
                _, keys_epoch = x
                (params,params_model, opt_state,opt_state_model, elbo_carry), (elbos_steps, aux_results, params_steps,params_model_steps,rmse) = jax.lax.scan(step, 
                                                                init=(params,params_model, opt_state,opt_state_model, elbo_carry),
                                                                xs=(jnp.arange(0, len(all_timesteps)),
                                                                    keys_epoch, 
                                                                    all_timesteps))

                return (params,params_model, opt_state,opt_state_model, elbo_carry), (elbos_steps, aux_results, params_steps,params_model_steps,rmse)
            
        else: 
            @scan_tqdm(self.num_epochs)
            def _epoch_step(carry, x):
                params,params_model, opt_state,opt_state_model, elbo_carry = carry
                _, keys_epoch = x
                (params,params_model, opt_state,opt_state_model, elbo_carry), (elbos_steps, aux_results, params_steps,params_model_steps,rmse) = jax.lax.scan(step, 
                                                                init=(params,params_model, opt_state,opt_state_model, elbo_carry),
                                                                xs=(jnp.arange(0, len(all_timesteps)),
                                                                    keys_epoch, 
                                                                    all_timesteps))
                if self.streaming and self.num_epochs > 1:
                    opt_state = self.optimizer.init(params)
                    opt_state_model = self.optimizer_model.init(params_model)
                    elbo_carry = self.init_carry

                monitored_value = monitor_elbo(None, ys[-1], params)
                aux_results = (monitored_value, aux_results)
                return (params,params_model, opt_state,opt_state_model, elbo_carry), (elbos_steps, aux_results, params_steps,params_model_steps,rmse)
            
        (params, params_model,state,state_model, elbo_carry), (elbos_epochs, aux_results, params_epochs,params_model_epochs,rmse_epochs) = jax.lax.scan(_epoch_step, 
                                                init=(params,params_model, opt_state,opt_state_model, elbo_carry), 
                                                xs = (jnp.arange(0, self.num_epochs), keys))
        

        
        return params,params_model, elbos_epochs, aux_results, params_epochs,params_model_epochs,rmse_epochs
    
    def multi_fit(self, 
                  key, 
                  data, 
                  num_fits, 
                  log_dir='',
                  args=None):

        print('Starting training...')
        
        tensorboard_subdir = os.path.join(log_dir, 'tensorboard_logs')
        os.makedirs(tensorboard_subdir, exist_ok=True)
        times = []
        def run_fit(fit_nb, fit_key):

            if self.logging_type == 'tensorboard':
                pass
                # log_writer = tf.summary.create_file_writer(os.path.join(tensorboard_subdir, f'fit_{fit_nb}'))
                # if self.monitor:
                #     log_writer_monitor = tf.summary.create_file_writer(os.path.join(tensorboard_subdir, f'fit_{fit_nb}_monitor'))
                # else:
                #     log_writer_monitor = None
            else:
                log_writer = None 
                log_writer_monitor = None
            print(f'Starting fit {fit_nb}/{num_fits-1}...')

            key_params, key_montecarlo = jax.random.split(fit_key, 2)


            # time0 = time()
            if self.logging_type == 'tensorboard':
                params, elbos, (means_tm1, means_t) = self.fit(
                                                            key_params, 
                                                            key_montecarlo, 
                                                            data, 
                                                            log_writer, 
                                                            args, 
                                                            log_writer_monitor)


                print(elbos)

                burnin = int(0.75*self.num_epochs)

                elbos = {k:v for k,v in elbos.items() if k > burnin}

                best_step_for_fit = max(elbos, key=elbos.get)

                if 'truncated' in self.elbo_mode:
                    jnp.save(os.path.join(log_dir, 'x_tm1.npy'), jnp.array(means_tm1)[1:])
                    jnp.save(os.path.join(log_dir, 'x_t.npy'), jnp.array(means_t))

                best_elbo_for_fit = elbos[best_step_for_fit]
                best_params_for_fit = params[best_step_for_fit]
                print(f'Fit {fit_nb}: best ELBO {best_elbo_for_fit:.3f} at step {best_step_for_fit}')
                return best_params_for_fit, best_elbo_for_fit, jnp.array(times[20:])
        

            else: 
                final_params, final_elbo = self.fit(key_params, 
                                key_montecarlo, 
                                data, 
                                log_writer, 
                                args, 
                                log_writer_monitor)
                print(f'Fit {fit_nb}: final ELBO {final_elbo:.3f}')
                return final_params, final_elbo, jnp.array(times[20:])
                # time0 = time()
                

        
        fit_nbs = range(args.num_fits)
        fit_keys = jax.random.split(key, args.num_fits)
        best_params_per_fit, best_elbos_per_fit = [], []

        all_timings = []
        for fit_nb, fit_key in zip(fit_nbs, fit_keys): 

            best_params_for_fit, best_elbo_for_fit, timings = run_fit(fit_nb, fit_key)
            best_params_per_fit.append(best_params_for_fit)
            best_elbos_per_fit.append(best_elbo_for_fit)
            all_timings.append(timings)


        best_optim = jnp.argmax(jnp.array(best_elbos_per_fit))
        print(f'Best fit is {best_optim}.')
        training_info = dict()
        training_info['avg_time'] = jnp.mean(jnp.concatenate(all_timings)).tolist()
        training_info['best_fit'] = best_optim.tolist()
        save_dict(training_info, 'training_info', log_dir)

        return best_params_per_fit[best_optim], best_params_per_fit

