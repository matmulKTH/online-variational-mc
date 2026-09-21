import pandas as pd
import numpy as np
import jax.numpy as jnp
import jax


def load_air_quality_data(
        file_path,
        obs_features,
        target_seq_len='full',
        drop_missing=True,
        normalize=True,
):
    """Load the UCI Air Quality dataset as a single (or chopped) sequence,
    together with a per-timestep mask flagging rows with any missing feature."""

    df = pd.read_csv(file_path, sep=';', decimal=',', header=0)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    df.columns = [col.strip() for col in df.columns]
    df['Time'] = df['Time'].astype(str).str.replace('.', ':', regex=False)
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)

    all_features = obs_features
    for col in obs_features:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Replace sentinel -200 with NaN only in observed features
    df[obs_features] = df[obs_features].replace(-200, np.nan)
    df = df.dropna(subset=obs_features, how='all')

    is_real = ~np.isnan(df[obs_features].values).any(axis=1)
    mask = is_real.astype(np.float32)  # 1 = fully observed row, 0 = has a missing feature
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
        sequences = data[None, :, :]  # (1, T, D); mask is already (1, T, 1)
    else:
        L = int(target_seq_len)
        num_full_seqs = data.shape[0] // L

        trimmed_data = data[: num_full_seqs * L]
        sequences = trimmed_data.reshape(num_full_seqs, L, len(all_features))

        mask_flat = mask[0, :, 0]
        trimmed_mask = mask_flat[: num_full_seqs * L]
        mask = trimmed_mask.reshape(num_full_seqs, L, 1)

    return jnp.array(sequences), jnp.array(mask)


def reconstruct(trainer,
                phi_params,
                theta_params,
                y_seq,
                use_mean=True):
    """Reconstruct one observed sequence: smooth to get the latent path with
    `trainer.q`, then decode means (or samples) via `trainer.p.emission_kernel`."""

    q = trainer.q
    p = trainer.p
    T, D = y_seq.shape

    x_hat = q.smooth_seq(y_seq, phi_params)[0]   # (T, state_dim)

    def get_em_params(x_t):
        return p.emission_kernel.map(x_t, theta_params.emission)

    em = jax.vmap(get_em_params)(x_hat)

    y_mean = em.mean  # (T, D)
    if use_mean:
        y_hat = y_mean
    else:
        sigma = em.scale
        eps = jax.random.normal(jax.random.PRNGKey(0), (T, D))
        y_hat = y_mean + eps * sigma

    return y_hat


def generate_sequences(trainer,
                       phi_params,
                       theta_params,
                       ys_train,
                       num_gen=5,
                       use_vamp=True,       # True -> VAMP prior, False -> prior
                       sample_emission=True
                      ):
    """Generate new observation sequences.
    - If `use_vamp`: pick a training sequence, smooth to get x_hat-path, then decode y.
    - Else: sample an x-path from the prior/transition, then decode.
    Returns (generated_y[num_gen x T x D], MSEs to seed if VAMP)."""

    q, p = trainer.q, trainer.p
    key = jax.random.PRNGKey(9)
    N, T, D = ys_train.shape

    formatted_theta = p.format_params(theta_params)
    em_params = formatted_theta.emission
    ar_emission = getattr(p, 'ar_emission', False)

    y_gen_list = []
    mses = []

    for _ in range(num_gen):
        key, sub = jax.random.split(key)

        if use_vamp:
            idx = jax.random.randint(sub, (), 0, N)
            y_seq = ys_train[idx]                     # (T, D)
            x_path = q.smooth_seq(y_seq, phi_params)[0]  # (T, d_x)
        else:
            sub1, _ = jax.random.split(sub)
            x_path, _ = p.sample_seq(sub1, theta_params, T)
            y_seq = None

        keys = jax.random.split(sub, T)

        if not ar_emission:
            def decode_one(x_t, k):
                gp = p.emission_kernel.map(x_t, em_params)
                if sample_emission:
                    return p.emission_kernel.sample(k, x_t, em_params)
                else:
                    return gp.mean

            y_hat = jax.vmap(decode_one)(x_path, keys)  # (T, D)

        elif use_vamp:
            # Teacher forcing: condition each step on the true previous
            # observation, since y_seq is fully known here.
            y_prev_seq = jnp.concatenate([jnp.zeros_like(y_seq[:1]), y_seq[:-1]], axis=0)

            def decode_one(x_t, y_prev, k):
                emit_input = jnp.concatenate([x_t, y_prev], axis=-1)
                gp = p.emission_kernel.map(emit_input, em_params)
                if sample_emission:
                    return p.emission_kernel.sample(k, emit_input, em_params)
                else:
                    return gp.mean

            y_hat = jax.vmap(decode_one)(x_path, y_prev_seq, keys)  # (T, D)

        else:
            # No ground truth to condition on: generate autoregressively,
            # feeding each generated y_t back in as y_{t-1} for the next step.
            def step(y_prev, inputs):
                x_t, k = inputs
                emit_input = jnp.concatenate([x_t, y_prev], axis=-1)
                if sample_emission:
                    y_t = p.emission_kernel.sample(k, emit_input, em_params)
                else:
                    y_t = p.emission_kernel.map(emit_input, em_params).mean
                return y_t, y_t

            _, y_hat = jax.lax.scan(step, jnp.zeros((D,)), (x_path, keys))  # (T, D)

        if use_vamp:
            mse = jnp.mean((y_hat - y_seq)**2)
        else:
            mse = jnp.nan

        y_gen_list.append(y_hat)
        mses.append(mse)

    y_gen_arr = jnp.stack(y_gen_list)  # (num_gen, T, D)
    mses_arr = jnp.array(mses)

    return y_gen_arr, mses_arr
