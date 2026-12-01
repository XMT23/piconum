# Piconum

A numerical method's library focusing on readability and ease of use.

Piconum is built on the idea that translating math from the whiteboard to code
should be straightforward. It does not aim to be the fastest library, nor to be
used in safety-critical software. Instead, it aims to offer a clear interface for
the math you are trying to do.

> **NOTE**: Piconum is early in development, so breaking API changes are to be expected.
> Suggestions are very welcome: feel free to open an issue on Github.

---

```bash
pip install piconum
```

---

## Examples

### Solving an IVP

Define the system using the `IVP` class.
Variables and parameters are accessed by name inside the function:

```python
from piconum.ivp import IVP, rk4

system = IVP(
    f=lambda t, v, p: -v.y,
    fvars=["y"],
    t0=0.0,
    y0=1.0,
)

for t, y in rk4(system, tf=5.0, h=0.1):
    print(f"t={t:.2f}  y={y[0]:.6f}")
```

Parameters can be passed as keyword arguments and accessed via `p` inside the function:

```python
system = IVP(
    f=lambda t, v, p: p.r * v.y * (1 - v.y / p.K),
    fvars=["y"],
    t0=0.0,
    y0=1.0,
    r=1.0,
    K=10.0,
)
```

Multi-variable systems work the same way.
Just provide a list of variable names and initial values:

```python
# Harmonic oscillator: x'' + x = 0  →  x' = vx, vx' = -x
system = IVP(
    f=lambda t, v, p: [v.vx, -v.x],
    fvars=["x", "vx"],
    t0=0.0,
    y0=[1.0, 0.0],
)
```

---

### Variable step size with `.send()`

All solvers are generators.
You can send a new value of `h` at any step.
This might be useful for changing at runtime the stepsize.

```python
from piconum.ivp import IVP, rk4

system = IVP(f=lambda t, v, p: -v.y, fvars=["y"], t0=0.0, y0=1.0)

gen = rk4(system, tf=5.0, h=0.1)
t, y = next(gen)

while True:
    new_h = 0.01 if abs(y[0]) > 0.5 else 0.2  # fine steps where y changes fast
    try:
        t, y = gen.send(new_h)
    except StopIteration:
        break
```

If no new step size is needed,
just iterate normally with `next()` or a `for` loop.

---

### Polynomial interpolation

Pass any callable and a list of interpolation nodes.
The result is an object you can call directly or print:

```python
from piconum.interpolation import interpolation_poly
import numpy as np

p = interpolation_poly(np.sin, [-1.0, 0.0, 1.0, 2.0])

print(p)  # → -0.1782x^3 + 0.0076x^2 + 0.8719x
print(p(0.5))  # → 0.4769...
```

The polynomial is solved internally via Gaussian elimination.

---

### Numerical integration

```python
from piconum.integration import simpson_composite

result = simpson_composite(lambda x: np.exp(-(x**2)), a=0.0, b=2.0, n=100)
print(result)  # → 0.8821...
```

---

## Implemented methods

### IVP Solvers

| Method | Type | Order | Notes |
|--------|------|-------|-------|
| `euler` | Single-step | 1 | — |
| `taylor2` | Single-step | 2 | Jacobian estimated numerically if not provided |
| `rk2` | Single-step | 2 | Parameterizable via `alpha` |
| `rk4` | Single-step | 4 | — |
| `ab2` | Multi-step | 2 | Adams-Bashforth, starts with RK4 |
| `ab4` | Multi-step | 4 | Adams-Bashforth, starts with RK4 |
| `am` | Multi-step | 4 | Adams-Moulton (implicit) |
| `pc` | Multi-step | 4 | Predictor-corrector (AB4 + AM) |

### Integration methods

| Method | Type |
|--------|------|
| `trapezoidal_simple` | Simple rule |
| `trapezoidal_composite` | Composite rule |
| `simpson_simple` | Simple rule |
| `simpson_composite` | Composite rule |

### Interpolation

| Function | Description |
|----------|-------------|
| `interpolation_poly` | Builds interpolating polynomial from a callable and node list |
| `gauss` | Gaussian elimination for square linear systems |
| `triangular_sup` | Row reduction to upper triangular form |

---
