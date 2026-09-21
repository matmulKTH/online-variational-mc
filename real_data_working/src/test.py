#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May  7 12:43:09 2025

@author: matmul
"""

import jax
import jax.numpy as jnp
from jax.scipy.stats import multivariate_normal
from jax.flatten_util import ravel_pytree

# ─── 1) Define a 2D linear–Gaussian SSM and pack θ ─────────────────────────────
D = 2   # state and obs dimension
N = 50  # number of particles

# true model parameters
A = jnp.array([[0.9,  0.1],
               [0.0,  0.95]])
Q = jnp.eye(D) * 0.1
C = jnp.eye(D)
R = jnp.eye(D) * 0.2

theta = {'A': A, 'Q': Q, 'C': C, 'R': R}
flat_theta, unravel = ravel_pytree(theta)

invQ = jnp.linalg.inv(Q)
invR = jnp.linalg.inv(R)

# ─── 2) Simulate one batch of (x_prev, x_cur, y) ───────────────────────────────
key = jax.random.PRNGKey(0)
k1, k2, k3 = jax.random.split(key, 3)

# ancestors x_{t-1} ∼ N(0, I)
x_prev = jax.random.normal(k1, (N, D))

# propagate: x_t = A x_{t-1} + noise
x_cur = (x_prev @ A.T) + jax.random.multivariate_normal(k2, jnp.zeros(D), Q, (N,))

# emit: y_t = C x_t + noise (same obs for all particles)
y0    = (x_cur[0] @ C.T) + jax.random.multivariate_normal(k3, jnp.zeros(D), R)
y     = jnp.tile(y0, (N,1))

# ─── 3) Define the “model‐only” log‐increment ℓ and its grad ──────────────────
def model_log_l(flat_th, x_prev_i, x_cur_i, y_i):
    theta = unravel(flat_th)
    A, Q, C, R = theta['A'], theta['Q'], theta['C'], theta['R']
    lp = multivariate_normal.logpdf(x_cur_i, A @ x_prev_i, Q)
    le = multivariate_normal.logpdf(y_i,     C @ x_cur_i, R)
    return lp + le

grad_model_log_l = jax.vmap(
    jax.grad(model_log_l, argnums=0),
    in_axes=(None, 0, 0, 0)
)

# ─── 4) Build the backward‐smoother weights from the q‐ratio ────────────────────
# here “forward” q_{t-1} is N(0,I), “backward” q_{t-1|t} is the true transition
log_q_prior = jax.vmap(lambda xp: multivariate_normal.logpdf(xp, jnp.zeros(D), jnp.eye(D)))(x_prev)
mean_bwd   = (invQ @ x_cur.T).T
cov_bwd    = invQ @ Q @ invQ.T
log_q_back = jax.vmap(lambda xp, mb: multivariate_normal.logpdf(xp, mb, cov_bwd))(
                   x_prev, mean_bwd)

log_w = log_q_back - log_q_prior
w     = jax.nn.softmax(log_w)  # shape [N]

# ─── 5) Monte‐Carlo estimate of G via your same weights ────────────────────────
scores = grad_model_log_l(flat_theta, x_prev, x_cur, y)  # [N, θ_dim]
G_mc   = jnp.tensordot(w, scores, axes=([0],[0]))        # [θ_dim]

# ─── 6) Analytic Gaussian score for (A, Q, C, R) ─────────────────────────────
# transition diffs
diffT = x_cur - (x_prev @ A.T)          # [N, D]
# emission diffs
diffE = y     - (x_cur @ C.T)           # [N, D]

# analytic grad_A
tempA    = (invQ @ diffT.T) * w        # (D,N)
gradA_an = tempA @ x_prev               # (D,D)

# analytic grad_Q
S_T      = jnp.einsum('n,ni,nj->ij', w, diffT, diffT)
gradQ_an = -0.5*invQ + 0.5*(invQ @ S_T @ invQ)

# analytic grad_C
tempC    = (invR @ diffE.T) * w        # (D,N)
gradC_an = tempC @ x_cur                # (D,D)

# analytic grad_R
S_E      = jnp.einsum('n,ni,nj->ij', w, diffE, diffE)
gradR_an = -0.5*invR + 0.5*(invR @ S_E @ invR)

# flatten analytic into same order as flat_theta
analyt = {'A':gradA_an, 'Q':gradQ_an, 'C':gradC_an, 'R':gradR_an}
flat_an, _ = ravel_pytree(analyt)

# ─── 7) Compare ──────────────────────────────────────────────────────────────
print("||G_mc – G_an|| =", jnp.linalg.norm(G_mc - flat_an))
print("G_mc          =", G_mc)
print("G_analytic    =", flat_an)

