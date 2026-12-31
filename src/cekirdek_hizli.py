"""Fast token-by-token MLP kernel (numba, CPU). Weights are read in place; open neurons are not copied.
Gate row -> threshold -> if open, up row -> number of spikes -> down row. The up/down memory of a closed neuron is never touched.
Weights can be float32 or int8 (one scale per row)."""
import os, sys
sys.path.insert(0, os.environ.get("SNN_PAKET", os.path.join(os.path.expanduser("~"), ".cache", "snn-deneme", "ek-paket")))
import numpy as np
from numba import njit, prange, set_num_threads

@njit(fastmath=True, inline="always")
def _nokta(a, x):
    s = np.float32(0)
    for j in range(x.size): s += a[j] * x[j]
    return s

@njit(parallel=True, fastmath=True)
def mlp(G, U, D, sg, su, sd, x, ag, esik, adim, tampon):
    """esik < 0: all open. adim[i] <= 0: no spikes. Returns: (output, number of working neurons)"""
    M, H = G.shape; nt = tampon.shape[0]; say = np.zeros(nt, np.int64)
    for t in prange(nt):
        b = tampon[t]; b[:] = 0; n = 0
        for i in range(t * M // nt, (t + 1) * M // nt):
            g = _nokta(G[i], x) * sg[i]; g = g / (np.float32(1) + np.exp(-g))
            if abs(g) * ag[i] < esik: continue
            a = g * _nokta(U[i], x) * su[i]
            if adim[i] > 0:
                k = np.rint(a / adim[i])
                if k == 0: continue
                a = k * adim[i]
            a = a * sd[i]; r = D[i]; n += 1
            for j in range(H): b[j] += a * r[j]
        say[t] = n
    c = np.zeros(H, np.float32)
    for t in range(nt):
        for j in range(H): c[j] += tampon[t, j]
    return c, say.sum()

@njit(fastmath=True)
def akim(P, sp, k0, W, sw, o2, x):
    """Resting current: o2 + ((P x - k0) W); P: [R,H], W: [R,H]"""
    c = o2.copy()
    for r in range(P.shape[0]):
        k = (_nokta(P[r], x) * sp[r] - k0[r]) * sw[r]; q = W[r]
        for j in range(x.size): c[j] += k * q[j]
    return c

# --- 8-bit with a separate scale per group of 64 (final form)
@njit(fastmath=True, inline="always")
def _nokta_g(a, s, x):
    c = np.float32(0)
    for g in range(s.size):
        t = np.float32(0); p = g * 64
        for j in range(64): t += a[p + j] * x[p + j]
        c += t * s[g]
    return c

@njit(parallel=True, fastmath=True)
def mlp_g(G, U, D, sg, su, sd, x, ag, esik, adim, tampon):
    M, H = G.shape; nt = tampon.shape[0]
    for t in prange(nt):
        b = tampon[t]; b[:] = 0
        for i in range(t * M // nt, (t + 1) * M // nt):
            g = _nokta_g(G[i], sg[i], x); g = g / (np.float32(1) + np.exp(-g))
            if abs(g) * ag[i] < esik: continue
            a = g * _nokta_g(U[i], su[i], x)
            if adim[i] > 0:
                k = np.rint(a / adim[i])
                if k == 0: continue
                a = k * adim[i]
            r = D[i]
            for q in range(sd.shape[1]):
                v = a * sd[i, q]; p = q * 64
                for j in range(64): b[p + j] += v * r[p + j]
    c = np.zeros(H, np.float32)
    for t in range(nt):
        for j in range(H): c[j] += tampon[t, j]
    return c

@njit(parallel=True, fastmath=True)
def carp_g(W, s, x):
    y = np.empty(W.shape[0], np.float32)
    for i in prange(W.shape[0]): y[i] = _nokta_g(W[i], s[i], x)
    return y

def int8_g(W):
    Z = W.reshape(W.shape[0], -1, 64); s = np.maximum(np.abs(Z).max(2), 1e-12) / 127
    return np.ascontiguousarray(np.rint(Z / s[..., None]).astype(np.int8).reshape(W.shape)), s.astype(np.float32)

def int8(W):
    s = np.abs(W).max(1) / 127; s[s == 0] = 1
    return np.ascontiguousarray(np.rint(W / s[:, None]).astype(np.int8)), s.astype(np.float32)
