#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 17 14:47:46 2025

@author: matmul
"""

import pandas as pd
import numpy as np
import jax.numpy as jnp
from sklearn.preprocessing import StandardScaler
from jax.flatten_util import ravel_pytree
import jax
from functools import partial
import matplotlib.pyplot as plt



def load_air_quality_data(
        file_path,
        obs_features,
        target_seq_len='full',
        drop_missing=True,
        normalize=True,
):
    df = pd.read_csv(file_path, sep=';', decimal=',', header=0)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Strip units/whitespace from col names
    df.columns = [col.strip() for col in df.columns]
    df['Time'] = df['Time'].astype(str).str.replace('.', ':', regex=False)
    
    # Create a unified timestamp
    # Note: 'dayfirst=True' is important for DD/MM/YYYY format
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)

    # 3. Calculate "Hour of Day" from the real timestamp
    # This handles start-time offsets and missing rows automatically
    hour_float = df['Datetime'].dt.hour + df['Datetime'].dt.minute / 60.0
    
    # 4. Create Cyclical Features
#    df["sin_day"] = np.sin(2 * np.pi * hour_float / 24.0)
#    df["cos_day"] = np.cos(2 * np.pi * hour_float / 24.0)
    all_features = obs_features #+ ['sin_day']
    # Ensure numeric for selected features
    for col in obs_features:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    
    # Replace sentinel -200 with NaN only in observed features
    df[obs_features] = df[obs_features].replace(-200, np.nan)
    df = df.dropna(subset=obs_features, how='all')
    
    
    is_real = ~np.isnan(df[obs_features].values).any(axis=1)
    mask = is_real.astype(np.float32) # Convert bool to float for math
    mask = mask[None, :, None]
    
    
    if drop_missing:
        df = df.dropna(subset=obs_features, how='any')
        
    else: 
        df[obs_features] = df[obs_features].ffill().bfill()
    

    
    
        


    data = df[all_features].values.astype(np.float64)

    if normalize:

        pollutants = [
            'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)', 
            'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)'
        ]
        
        for i, col_name in enumerate(all_features):
            if col_name in pollutants:
                data[:, i] = np.log1p(np.maximum(data[:, i], 0.0))
        
        mu = np.mean(data, axis=0)
        sigma = np.std(data, axis=0)
        epsilon = 1e-6
        data = (data - mu) / (sigma + epsilon)
        

    # Full vs fixed-length chopping
    if isinstance(target_seq_len, str) and target_seq_len.lower() == "full":
            # OPTION A: Treat the whole dataset as one long sequence
            sequences = data[None, :, :]  # Shape: (1, T, D)
            # Mask is already (1, T, 1), so it matches. No changes needed.
        
    else:
        # OPTION B: Chop into smaller windows (e.g., L=24)
        L = int(target_seq_len)
        num_full_seqs = data.shape[0] // L
        
        # 1. Trim Data
        trimmed_data = data[: num_full_seqs * L]
        # Must use len(all_features) because we added time columns!
        sequences = trimmed_data.reshape(num_full_seqs, L, len(all_features))

        # 2. Trim Mask (CRITICAL FIX)
        # We must reshape the mask to match the data sequences
        # Current mask shape is (1, T, 1). We flatten it first.
        mask_flat = mask[0, :, 0] 
        trimmed_mask = mask_flat[: num_full_seqs * L]
        mask = trimmed_mask.reshape(num_full_seqs, L, 1)

    return jnp.array(sequences), jnp.array(mask)

def reconstruct_pp_mean(trainer, phi_params, theta_params, y_seq, K=32, key=None):
    """
    Posterior predictive mean E[y_t | y_{1:T}] via per-time MC over q(x_t|y).
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    q, p = trainer.q, trainer.p
    m_t, S_t = q.smooth_seq(y_seq, phi_params)      # (T, dx), (T, dx, dx)
    T, dx = m_t.shape

    # Cholesky per time t
    L_t = jax.vmap(jnp.linalg.cholesky)(S_t)        # (T, dx, dx)

    # K standard normals per time t
    # eps: (K, T, dx)
    key_eps = key
    eps = jax.random.normal(key_eps, (K, T, dx))

    # For each time t, do eps[:, t, :] @ L_t[t].T  -> (K, dx)
    def sample_one_time(eps_t, Lt):
        return eps_t @ Lt.T                          # (K, dx)

    # Apply across times: gives (T, K, dx), then swap to (K, T, dx)
    x_noise_TKD = jax.vmap(sample_one_time, in_axes=(1, 0))(eps, L_t)  # (T, K, dx)
    x_noise = jnp.swapaxes(x_noise_TKD, 0, 1)                          # (K, T, dx)

    # Add means (broadcast m_t to (K, T, dx))
    x_samps = m_t[None, :, :] + x_noise                                 # (K, T, dx)

    # Emission mean for each sample
    def em_mean(x_t):
        em = p.emission_kernel.map(x_t, theta_params.emission)
        return em.mean                                                  # (dy,)

    y_means = jax.vmap(jax.vmap(em_mean, in_axes=0), in_axes=0)(x_samps)  # (K, T, dy)
    return y_means.mean(axis=0)

def reconstruct_filtering(trainer, phi_params, theta_params, y_seq):
    """
    Reconstructs using the trained Filtering distribution q(x_t | y_{1:t}).
    Includes parameter formatting to fix AttributeError.
    """
    q = trainer.q
    p = trainer.p
    
    # --- THE FIX: Format the parameters ---
    # Convert raw dicts -> objects with .mean, .prec, etc.
    phi_params = q.format_params(phi_params)
    theta_params = p.format_params(theta_params) 
    
    # 1. Run the Forward Filter Scan
    def step(state_tm1, y_t):
        # Update State (RNN + Combiner)
        state_t = q.new_state(y_t, state_tm1, phi_params)
        
        # Get Mean of q(x_t | y_1:t)
        filt_params = q.filt_params_from_state(state_t, phi_params)
        x_mean = filt_params.mean
        
        return state_t, x_mean

    # Init State
    init_state = q.init_state(y_seq[0], phi_params)
    
    # Scan over sequence
    _, x_hats = jax.lax.scan(step, init_state, y_seq)
    
    # 2. Decode (Emission)
    # Map latent means to observation means
    def decode(x):
        return p.emission_kernel.map(x, theta_params.emission).mean
        
    y_hats = jax.vmap(decode)(x_hats)
    
    return y_hats
    
def reconstruct(trainer,
                phi_params,      
                theta_params,    
                y_seq,          
                use_mean=True):


    """Reconstruct observations for one sequence.
    1) Smooth to get latent path x_hat_0:T with `trainer.q`.
    2) Decode means (or samples) via `trainer.p.emission_kernel`.
    """


    
    q = trainer.q 
    p = trainer.p
    T, D = y_seq.shape

    # 1) smoother
    x_hat = q.smooth_seq(y_seq, phi_params)[0]   # (T, state_dim)


    
    # 2) emission parameters across time
    # get_em_params returns a Gaussian.Params object for one x_t
    def get_em_params(x_t):
        return p.emission_kernel.map(x_t, theta_params.emission)

    em = jax.vmap(get_em_params)(x_hat)
    
    y_mean = em.mean  # (T, D)
    if use_mean:
        y_hat = y_mean
    else:
        sigma = em.scale
        print(sigma)# if shape (D,), will broadcast over T
        eps   = jax.random.normal(jax.random.PRNGKey(0), (T, D))
        y_hat = y_mean + eps * sigma

    
    return y_hat



def generate_sequences(trainer,
                       phi_params,          
                       theta_params,       
                       ys_train,            
                       num_gen=5,           
                       use_vamp=True,       # True → VAMP prior, False →  prior
                       sample_emission=True 
                      ):
    """Generate new observation sequences.
    - If `use_vamp`: pick a training sequence, smooth to get x_hat-path, then decode y.
    - Else: sample an x-path from the prior/transition, then decode.
    Returns (generated_y[ num_gen × T × D ], MSEs to seed if VAMP)."""

    q, p = trainer.q, trainer.p
    key = jax.random.PRNGKey(9)
    N, T, D = ys_train.shape

    # --- format θ once so that .emission has proper noise Params ---
    formatted_theta = p.format_params(theta_params)
    em_params = formatted_theta.emission

    y_gen_list = []
    mses = []

    for _ in range(num_gen):
        key, sub = jax.random.split(key)

        # 1) choose latent path
        if use_vamp:
            idx   = jax.random.randint(sub, (), 0, N)
            y_seq = ys_train[idx]                     # (T, D)
            x_path = q.smooth_seq(y_seq, phi_params)[0]  # (T, d_x)
        else:
            sub1, _ = jax.random.split(sub)
            x_path, _ = p.sample_seq(sub1, theta_params, T)
            y_seq = None

        # 2) decode by emission network
        def decode_one(x_t, k):
            # gp is a Gaussian.Params(mean, scale)
            gp = p.emission_kernel.map(x_t, em_params)
            if sample_emission:
                return p.emission_kernel.sample(k, x_t, em_params)
            else:
                return gp.mean

        keys = jax.random.split(sub, T)
        y_hat = jax.vmap(decode_one)(x_path, keys)  # (T, D)

        # 3) compute MSE to seed
        if use_vamp:
            mse = jnp.mean((y_hat - y_seq)**2)
        else:
            mse = jnp.nan

        y_gen_list.append(y_hat)
        mses.append(mse)

    y_gen_arr = jnp.stack(y_gen_list)  # (num_gen, T, D)
    mses_arr  = jnp.array(mses)

    return y_gen_arr, mses_arr


#%% Regression functions 


def fit_latent_to_co(latents, co_gt, fit_intercept=True):
    N, T, d = latents.shape
    X = latents.reshape(N * T, d)
    y = co_gt.reshape(N * T)

    if fit_intercept:
        X = jnp.hstack([X, jnp.ones((X.shape[0], 1))])

    sol, residuals, rank, s = jnp.linalg.lstsq(X, y, rcond=None)

    if fit_intercept:
        w, b = sol[:-1], float(sol[-1])
    else:
        w, b = sol, 0.0

    return w, b


def predict_co(latents, w, b):
    N, T, d = latents.shape
    X = latents.reshape(N*T, d)
    preds = X @ w + b
    return preds.reshape(N, T)

def eval_co_regression(trainer,
                       phi_params,      
                       theta_params,    
                       ys,              
                       fit_intercept=True):
    q = trainer.q
    N, T, D = ys.shape
    d = trainer.p.state_dim


    latents = jax.vmap(lambda y: q.smooth_seq(y, phi_params)[0])(ys)  # (N, T, d)


    co_gt = ys[:, :, -1]  # (N, T)

    X = latents.reshape(N*T, d)    # (N*T, d)
    y = co_gt.reshape(N*T)         # (N*T,)

    model = LinearRegression(fit_intercept=fit_intercept)
    res   = model.run(X, y)
    w     = res.params["weight"]       # (d,)
    b     = float(res.params.get("intercept", 0.0))

    y_pred = X @ w + b                 # (N*T,)
    mse_all = (y_pred - y)**2
    mse_per_seq = mse_all.reshape(N, T).mean(axis=1)  # (N,)

    mse_mean = float(mse_per_seq.mean())
    mse_std  = float(mse_per_seq.std())

    return w, b, mse_per_seq, mse_mean, mse_std




#%% One step predictions: 
    
    
def fast_one_step_mean(trainer, phi_params, theta_params, y_seq):
    """
    Mean-only one-step-ahead prediction for an entire sequence (super fast).
    For t=0..T-2: predict y_{t+1} from y_{0:t}.
    Returns dict with arrays and MSE stats.
    """
    q, p = trainer.q, trainer.p
    T, D = y_seq.shape

    # format θ once (ensures emission/transition noise objects are ready)
    th = p.format_params(theta_params)

    # single smoothing pass to get latent summaries x_hat_{0:T-1}
    x_hat = q.smooth_seq(y_seq, phi_params)[0]          # (T, d_x)
    x_t   = x_hat[:-1]                                   # (T-1, d_x)

    # mean-only propagation: x_{t+1|t} mean → y_{t+1|t} mean
    def step_mean(x):
        m_x1 = p.transition_kernel.map(x, th.transition).mean
        m_y1 = p.emission_kernel.map(m_x1, th.emission).mean
        return m_y1

    y_pred_mean = jax.vmap(step_mean)(x_t)              # (T-1, D)
    y_true_next = y_seq[1:]                              # (T-1, D)

    mse_per_t   = jnp.mean((y_pred_mean - y_true_next)**2, axis=1)  # (T-1,)
    mse_per_dim = jnp.mean((y_pred_mean - y_true_next)**2, axis=0)  # (D,)
    mse_avg     = jnp.mean(mse_per_t)

    return {
        "y_true_next": y_true_next,
        "y_pred_mean": y_pred_mean,
        "mse_per_t":   mse_per_t,
        "mse_per_dim": mse_per_dim,
        "mse_avg":     mse_avg,
    }

def _rolling_mean(x, window=200):
    """Simple rolling mean with same-length output (NumPy for convenience)."""
    x = np.asarray(x)
    if window <= 1 or window > x.size:
        return x
    kernel = np.ones(window) / window
    out = np.convolve(x, kernel, mode="same")
    return out

def plot_pred_vs_true(y_true_next, y_pred_mean, dim=0, title="One-step prediction"):
    y_true_next = np.asarray(y_true_next)
    y_pred_mean = np.asarray(y_pred_mean)
    assert y_true_next.shape[0] == y_pred_mean.shape[0], "Lengths must match."

    tail = 99
    Tm1 = y_true_next.shape[0]
    t = np.arange(Tm1)[-tail:]

    plt.figure(figsize=(12, 3.2))
    plt.plot(t, y_true_next[-100:-1, dim], label="True $y_{t+1}$", alpha=0.7, lw=1.5)
    plt.plot(t, y_pred_mean[-tail:, dim], label="Pred $\\hat{y}_{t+1|t}$", alpha=0.9, lw=1.5)
    plt.xlabel("t"); plt.ylabel(f"dim {dim}")
    plt.title(title + f" (dim={dim})")
    plt.legend(loc="upper left", fontsize=7, frameon=False, handlelength=1.2, borderpad=0.2)
    plt.tight_layout()
    plt.savefig('y_pred_next.png',dpi=400, bbox_inches="tight")
    plt.show()

def plot_rolling_mse(mse_per_t, window=200, title="Rolling MSE (one-step)"):
    """
    Rolling mean of per-time MSE for a quick stability/quality view.
    """
    m  = np.asarray(mse_per_t)
    mr = _rolling_mean(m, window=window)

    plt.figure(figsize=(12, 2.8))
    plt.plot(m,  label="MSE_t", alpha=0.35)
    plt.plot(mr, label=f"Rolling mean (w={window})", lw=2)
    plt.xlabel("t")
    plt.ylabel("MSE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def run_and_plot_one_step(trainer,
                          phi_params,
                          theta_params,
                          y_seq,                # (T, D)
                          dim_to_plot=0,
                          roll_window=200,
                          title_prefix="OneStep"):
    """
    Convenience wrapper:
      1) runs fast mean-only one-step prediction,
      2) plots true vs pred for one dim,
      3) plots rolling MSE,
      4) returns results dict.
    """
    res = fast_one_step_mean(trainer, phi_params, theta_params, y_seq)
    plot_pred_vs_true(res["y_true_next"], res["y_pred_mean"],
                      dim=dim_to_plot, title=f"{title_prefix}: true vs pred")
    #plot_rolling_mse(res["mse_per_t"], window=roll_window,
    #                 title=f"{title_prefix}: rolling MSE")
    print(f"Average one-step MSE: {float(res['mse_avg']):.5f}")
    print("Per-dimension MSE:", np.asarray(res["mse_per_dim"]))
    return res






