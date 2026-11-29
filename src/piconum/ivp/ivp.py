from collections.abc import Callable

import numpy as np


class IVP:
    def __init__(
        self, f, fvars, *, t0=0.0, y0: float | list[float] = 0.0, **params
    ) -> None:
        self.f: Callable = f
        self.t0: float = t0
        self.y0: np.ndarray = np.atleast_1d(y0)

        self._var_names: np.ndarray = np.array(fvars)

        if len(self.y0) != len(self._var_names):
            raise ValueError(
                f"{len(self.y0)} expected variables, got {len(self._var_names)}"
            )

        # Create and instantiate a "Params" empty class
        self.params = type("Params", (), {})()
        for name, value in params.items():
            setattr(self.params, name, value)

    def evaluate(self, t: float, y: float | list[float] | np.ndarray):
        y_values = np.atleast_1d(y)

        if len(y_values) != len(self._var_names):
            raise ValueError(
                f"{len(self._var_names)} expected variables, got {len(y_values)}"
            )

        # Create and instantiate a "Vars" empty class
        v = type("Vars", (), {})()
        for name, value in zip(self._var_names, y_values):
            setattr(v, name, value)

        result = self.f(t, v, self.params)
        return np.atleast_1d(result)
