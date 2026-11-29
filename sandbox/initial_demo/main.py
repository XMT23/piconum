"""
CLI script for university assigment demo
"""

import numpy as np
import pandas as pd

from piconum.integration import *
from piconum.ivp import *


class Manager:
    def __init__(
        self,
        function: MathFunction | None = None,
        function_name: str | None = None,
        epsilon: float | None = None,
    ):
        self.function = function
        self.function_name = function_name
        self.epsilon = epsilon
        self.methods: dict[str, IntegrationMethod] = {
            "Trap. Simple": trapezoidal_simple,
            "Simp. Simple": simpson_simple,
            "Trap. Compost": trapezoidal_composite,
            "Simp. Compost": simpson_composite,
        }

    def generate_table(self, a: float, b: float, max_n=1000) -> str:
        assert self.function is not None, "you must define f before analizying"
        assert self.epsilon is not None, "you must define epsilon before analizying"
        f = self.function

        results = []
        history: dict = {name: None for name in self.methods}
        converged = {name: False for name in self.methods}

        simple_values = {}
        for name, method in self.methods.items():
            if "Simple" in name:
                try:
                    val = method(f, a, b, 1)
                    simple_values[name] = f"{val:.8f}"
                except Exception as e:
                    simple_values[name] = e

        for n in range(1, max_n + 1):
            row = {"N": str(n)}
            all_converged = True

            for name, method in self.methods.items():
                if "Simp. Compost" in name and n % 2 == 1:
                    row[name] = "-"
                    all_converged = False
                    continue

                if "Simple" in name:
                    if True:
                        row[name] = simple_values[name]
                    else:
                        row[name] = "-"
                    continue

                try:
                    actual = method(f, a, b, n)
                except Exception as e:
                    print("error integrating", name, "- err:", e)
                    row[name] = "err"
                    all_converged = False
                    continue

                prev = history[name]
                row[name] = f"{actual:.8f}"

                if prev is not None and not converged[name]:
                    if abs(actual - prev) < self.epsilon:
                        converged[name] = True

                history[name] = actual

                if "Compost" in name and not converged[name]:
                    all_converged = False

            results.append(row)

            if all_converged:
                break

        df = pd.DataFrame(results)
        header = (
            f"Comparing methods for {self.function_name} (epsilon = {self.epsilon})"
        )
        return header + "\n" + df.to_string(index=False, justify="center")


EXAMPLE_FUNCTIONS = {
    "x²": lambda x: x**2,
    "x³ + 2x² - 20": lambda x: x**3 + 2 * x**2 - 20,
    "5x⁴ - 3x² + 2": lambda x: 5 * x**4 - 3 * x**2 + 2,
    "sin(x)": lambda x: np.sin(x),
    "cos(x) - (x² - 1/x)": lambda x: np.cos(x) - (x**2 - 1 / x),
    "sin(x²)": lambda x: np.sin(x**2),
    "2x / (3 + √x)": lambda x: (2 * x) / (3 + np.sqrt(x)),
    "1 / (1 + x²)": lambda x: 1 / (1 + x**2),
    "√(1 + x³)": lambda x: np.sqrt(1 + x**3),
    "e^x": lambda x: np.exp(x),
    "e^(-x²)": lambda x: np.exp(-(x**2)),
    "ln(x + 1)": lambda x: np.log(x + 1),
}

DEFAULT_EPSILONS = {
    "10^-2": 1e-2,
    "10^-5": 1e-5,
    "10^-8": 1e-8,
    "10^-12": 1e-12,
}

EXAMPLE_IVP = {
    "exponencial": IVP(
        f=lambda t, v, p: -v.y,
        fvars=["y"],
        t0=0.0,
        y0=1.0,
    ),
    "logistic": IVP(
        f=lambda t, v, p: p.r * v.y * (1 - v.y / p.K),
        fvars=["y"],
        t0=0.0,
        y0=1.0,
        r=1.0,
        K=10.0,
    ),
    "oscil_harmonic": IVP(
        f=lambda t, v, p: [v.vx, -v.x],
        fvars=["x", "vx"],
        t0=0.0,
        y0=[1.0, 0.0],
    ),
}

EXAMPLE_IVP_EXACT = {
    "exponencial": lambda t: np.exp(-t),
    "logistic": lambda t: 10.0 / (1 + ((10.0 - 1.0) / 1.0) * np.exp(-1.0 * t)),
    "oscil_harmonic": lambda t: np.array([np.cos(t), -np.sin(t)]),
}


def error_final(solver_gen, exact_fn):
    t, y = None, None
    for t, y in solver_gen:
        pass
    y_exact = exact_fn(t)
    return np.abs(y - y_exact)


def get_user_input():
    func = None
    func_name = ""
    epsilon = 0.0
    a = 0.0
    b = 0.0
    max_n = 0

    while True:
        functions = []
        print("Selecciona una de les funcions disponibles:")
        for i, (k, v) in enumerate(EXAMPLE_FUNCTIONS.items()):
            print(f"{i+1}. {k}")
            functions.append((k, v))

        name, func = functions[int(input("> ")) - 1]

        epsilons = []
        print("Selecciona un valor per epsilon:")
        for i, (k, v) in enumerate(DEFAULT_EPSILONS.items()):
            print(f"{i+1}. {k}")
            epsilons.append(v)

        epsilon = epsilons[int(input("> ")) - 1]

        try:
            print("Introdueix el valor de n_max (enter per valor predeterminat - 100)")
            entrat = input("> ")
            if entrat.strip() == "":
                max_n = 100
            else:
                max_n = int(entrat)
                if max_n <= 0:
                    raise ValueError("n ha de ser major a 0")
            print("Introdueix l'extrem inferior de l'interval:")
            a = float(input("> "))

            print("Introdueix l'extrem superior de l'interval:")
            b = float(input("> "))
            break
        except ValueError as ve:
            print("valor introduit incorrecte:", ve)
        except Exception as e:
            print("hi ha agut un error:", e)

        print("reintentant...", end="\n\n")

    return func, name, epsilon, a, b, max_n


def select_ivp() -> tuple[str, IVP]:
    selected_ivp = None

    while True:
        ivps = []
        print("Selecciona un dels problemes de valor inicial disponibles:")
        for i, (k, v) in enumerate(EXAMPLE_IVP.items()):
            print(f"{i+1}. {k}")
            ivps.append((k, v))

        try:
            name, ivp = ivps[int(input("> ")) - 1]
            return name, ivp
        except Exception as e:
            print("ERROR:", e)
            print("IVP seleccionat no disponible")


def select_h() -> float:
    while True:
        print("Introdueix un valor per h:")
        try:
            h = float(input("> "))
            if h <= 0:
                raise ValueError("h ha de ser un valor positiu")
            return h
        except Exception as e:
            print("ERROR:", e)


def select_tf() -> float:
    while True:
        print("Introdueix un valor per t final:")
        try:
            tf = float(input("> "))
            if tf <= 0:
                raise ValueError("t final ha de ser un valor positiu")
            return tf
        except Exception as e:
            print("ERROR:", e)


def solve_ivp(system: IVP, system_name: str, tf: float, h: float):
    for name, gen in [
        ("Euler   ", euler(system, tf, h)),
        ("Taylor2 ", taylor2(system, tf, h)),
        ("RK2     ", rk2(system, tf, h)),
        ("RK4     ", rk4(system, tf, h)),
        ("AB2     ", ab2(system, tf, h)),
        ("AB4     ", ab4(system, tf, h)),
        ("AM      ", am(system, tf, h)),
        ("PC      ", pc(system, tf, h)),
    ]:
        err = error_final(gen, EXAMPLE_IVP_EXACT[system_name])
        print(f"{name} error in t={tf}: {err[0]:.2e}")


def main():
    print("=============================================")
    print("===== MÈTODES NUMERICS I PROBABILISTICS =====")
    print("=============================================")
    print()

    while True:
        print("SELECCIONA FUNCIONALITAT:")
        print("1. Integració")
        print("2. Problema del valor inicial (EDO)")
        print("3. Sortir")
        try:
            seleccionat = int(input("> "))
            if seleccionat not in (1, 2, 3):
                raise ValueError(f"{seleccionat} no es una opcio valida")
            match seleccionat:
                case 1:
                    func, name, eps, a, b, max_n = get_user_input()
                    manager = Manager(func, name, eps)
                    table = manager.generate_table(a, b, max_n)
                    print(table)
                case 2:
                    system_name, system = select_ivp()
                    h = select_h()
                    tf = select_tf()
                    solve_ivp(system, system_name, tf, h)
                case 3:
                    exit()
        except Exception as e:
            print("ERROR:", e)


if __name__ == "__main__":
    main()
