"""Noise-free setting: smoother weak-form test function (1-s^2)^8 and tighter integration. The true law then has a residual
NMSE of about 1e-20 (it was about 1e-13), so the hit threshold can be 1e-16 and good approximations no longer pass as recovery."""
import numpy as np, core
from scipy.integrate import solve_ivp as _s
def phi(h, dt, pw=8): s = np.linspace(-1, 1, 2 * h + 1); return (1 - s**2)**pw * dt, 2 * pw * s * (1 - s**2)**(pw - 1) / h
core.phi = phi
def _far(t, y): return 1e3 - np.abs(y).max()   # stop diverging trajectories; System.traj rejects and redraws them anyway
_far.terminal = True
core.solve_ivp = lambda f, t, y, t_eval, rtol, atol: _s(f, t, y, t_eval=t_eval, rtol=1e-11, atol=1e-11, method="DOP853", events=_far)
HIT = 1e-16
