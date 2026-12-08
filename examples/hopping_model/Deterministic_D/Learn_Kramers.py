"""Learn the Kramers rate from deterministic diffusion constants with PySR.

D is found with the overdamped (Smoluchowski) solver (see
``deterministic_D.py``) and rescaled to a common lattice spacing, so that
D (delta_x_ref / delta_x)^2 = k delta_x_ref^2 compares the hop rates k. PySR
then fits it, and the result is compared with the Kramers rate,

    k = omega_well omega_barrier exp(-E_b / k_B T) / (2 pi gamma).

Two fits are provided:

``run_full_coefficient``
    Vary omega_well, omega_barrier and gamma together, inside the region where
    the Kramers formula is valid, and learn the whole prefactor. With
    delta_x_ref = 1, the coefficient of omega_well omega_barrier / gamma should
    be exp(-E_b / k_B T) / (2 pi).

``run_all_parameters``
    Also vary E_b and k_B T, and learn the whole formula, including the
    exponential, with a relative-error loss because the rates span many orders
    of magnitude.

``run_omega_well_only``
    Vary only omega_well, and learn its coefficient.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from classical_diffusion.hopping import KramersParameters, get_kramers_rate
from classical_diffusion.kramers import get_diffusion_constant_overdamped
from deterministic_D import (
    get_cap_threshold_omega_well,
    normalise_to_delta_x,
    periodic_system_from_kramers,
    sweep_omega_well,
)
from pysr import PySRRegressor
from scipy.constants import Boltzmann
from scipy.stats import qmc

# PySR runs go in the repository's outputs folder, with the earlier runs.
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[3] / "outputs"

# The simplest equation must leave less than this fraction of the variance of D.
UNEXPLAINED_VARIANCE_TOLERANCE = 1e-4

# Parameters held fixed in the full fit.
BARRIER_ENERGY = 10.0
TEMPERATURE = 0.5 / Boltzmann
MASS = 1.0

# The ranges, each sampled log-uniformly, that omega_well, omega_barrier and
# gamma are drawn from, before cutting down to the Kramers regime.
OMEGA_RANGE = (2.0, 10.0)
GAMMA_RANGE = (0.05, 0.5)

# The Kramers regime: both the inverted parabola at the top of the barrier and
# the harmonic well must span at least this many k_B T of energy.
MIN_PARABOLA_ENERGY_IN_KBT = 4.0

# Extra ranges for the all-parameter fit, again sampled log-uniformly.
BARRIER_ENERGY_RANGE = (5.0, 12.0)
KBT_RANGE = (0.3, 0.8)

# The Kramers formula needs a high barrier, E_b >> k_B T.
MIN_BARRIER_IN_KBT = 12.0
# The overdamped solver cannot hold e^{-V / 2 k_B T} in its plane waves at very
# high barriers. Above E_b / k_B T of about 30 it sometimes raises an error, and
# sometimes returns a wrong answer without one, so stay well below that.
MAX_BARRIER_IN_KBT = 20.0
# The largest disagreement with the Kramers formula, inside the regime, before
# the solver's results are not trusted.
MAX_SOLVER_DEVIATION = 0.05

# The all-parameter rates span many orders of magnitude, through
# exp(-E_b / k_B T), so the loss is the squared relative error.
RELATIVE_LOSS = "loss(prediction, target) = ((prediction - target) / target)^2"
# The simplest equation must have a mean squared relative error below this,
# which is an RMS relative error of about 0.3%.
RELATIVE_LOSS_TOLERANCE = 1e-5


def fit_with_pysr(
    features: np.ndarray,
    target: np.ndarray,
    variable_names: list[str],
    *,
    niterations: int = 100,
    **options: Any,  # noqa: ANN401
) -> PySRRegressor:
    """Ask PySR for ``target`` as a function of the columns of ``features``.

    Any ``options`` are passed to ``PySRRegressor`` in place of the defaults.
    """
    settings: dict[str, Any] = {
        "niterations": niterations,
        "binary_operators": ["+", "-", "*", "/"],
        "unary_operators": [],
        "output_directory": str(OUTPUT_DIRECTORY),
    }
    settings.update(options)
    model = PySRRegressor(**settings)
    model.fit(features, target, variable_names=variable_names)
    return model


def select_simplest_equation(model: PySRRegressor, tolerance: float) -> sp.Expr:
    """Pick the simplest equation whose loss is below ``tolerance``.

    PySR's default choice trades loss against complexity, and on noise-free
    data it will happily add tiny higher-order terms to chase a loss that is
    already ~1e-15. The simplest equation within tolerance is the one to read
    a coefficient from.
    """
    equations = model.equations_
    if not isinstance(equations, pd.DataFrame):
        msg = "PySR did not return a single table of equations"
        raise TypeError(msg)  # noqa: TRY004
    good = equations[equations["loss"] < tolerance]
    chosen = good.index[0] if len(good) else equations.index[-1]
    return model.sympy(chosen)


# --- Full coefficient: omega_well, omega_barrier and gamma ------------------


def is_in_kramers_regime(
    omega_well: np.ndarray,
    omega_barrier: np.ndarray,
    *,
    barrier_energy: float | np.ndarray,
    kbt: float | np.ndarray,
) -> np.ndarray:
    """Find where the Kramers formula is valid.

    It treats the barrier top and the well as parabolas. In the double
    harmonic potential the barrier parabola spans E_b w_w^2 / (w_w^2 + w_b^2)
    of energy and the well parabola E_b w_b^2 / (w_w^2 + w_b^2), so both are
    at least MIN_PARABOLA_ENERGY_IN_KBT k_B T when w_w / w_b is not too far
    from 1. E_b >> k_B T is separate, and fixed by the choice of E_b.
    """
    total = omega_well**2 + omega_barrier**2
    smaller = np.minimum(omega_well, omega_barrier) ** 2
    return barrier_energy * smaller / total >= MIN_PARABOLA_ENERGY_IN_KBT * kbt


def sample_kramers_regime(n_samples: int, *, kbt: float) -> np.ndarray:
    """Draw (omega_well, omega_barrier, gamma) log-uniformly inside the regime.

    Returns an array with shape ``(n_samples, 3)``.
    """
    sobol = qmc.Sobol(d=3, scramble=True, seed=0)
    unit = sobol.random_base2(m=int(np.ceil(np.log2(4 * n_samples))))
    low = np.log([OMEGA_RANGE[0], OMEGA_RANGE[0], GAMMA_RANGE[0]])
    high = np.log([OMEGA_RANGE[1], OMEGA_RANGE[1], GAMMA_RANGE[1]])
    samples = np.exp(low + unit * (high - low))
    valid = is_in_kramers_regime(
        samples[:, 0], samples[:, 1], barrier_energy=BARRIER_ENERGY, kbt=kbt
    )
    samples = samples[valid]
    if len(samples) < n_samples:
        msg = f"Only {len(samples)} of the requested {n_samples} samples are in the regime"
        raise RuntimeError(msg)
    return samples[:n_samples]


def get_hop_rate(params: KramersParameters) -> float:
    """Find the hop rate D / delta_x^2, from the exact overdamped D."""
    system = periodic_system_from_kramers(params)
    return get_diffusion_constant_overdamped(system) / params.delta_x**2


def run_full_coefficient(*, n_samples: int = 150) -> None:
    """Learn the whole Kramers prefactor and compare it with the formula."""
    kbt = KramersParameters(
        omega_well=1.0,
        omega_barrier=1.0,
        barrier_energy=BARRIER_ENERGY,
        m=MASS,
        temperature=TEMPERATURE,
        gamma=1.0,
    ).kbt
    samples = sample_kramers_regime(n_samples, kbt=kbt)
    all_params = [
        KramersParameters(
            omega_well=float(omega_well),
            omega_barrier=float(omega_barrier),
            barrier_energy=BARRIER_ENERGY,
            m=MASS,
            temperature=TEMPERATURE,
            gamma=float(gamma),
        )
        for omega_well, omega_barrier, gamma in samples
    ]

    print(f"Solving the overdamped diffusion constant at {n_samples} points...")
    exact_rate = np.array([get_hop_rate(params) for params in all_params])
    kramers_rate = np.array([get_kramers_rate(params) for params in all_params])
    deviation = np.abs(kramers_rate / exact_rate - 1.0)
    print(
        "Kramers formula against the solver over the sample: "
        f"mean {deviation.mean():.3%}, max {deviation.max():.3%}"
    )

    # The rates are ~1e-10, so scale them to order one before the fit, which
    # keeps PySR's constants a sensible size. Undone below.
    scale = float(exact_rate.mean())
    variable_names = ["omega_well", "omega_barrier", "friction"]
    model = fit_with_pysr(samples, exact_rate / scale, variable_names)
    tolerance = float(UNEXPLAINED_VARIANCE_TOLERANCE * np.var(exact_rate / scale))
    best = select_simplest_equation(model, tolerance) * scale
    print("\nSimplest expression within tolerance:", best)

    omega_well, omega_barrier, friction = sp.symbols(variable_names)
    coefficient = sp.simplify(best * friction / (omega_well * omega_barrier))
    expected = float(np.exp(-BARRIER_ENERGY / kbt) / (2 * np.pi))

    if coefficient.free_symbols:
        print("\nThe expression is not of the form C omega_well omega_barrier / gamma,")
        print("so it has no single coefficient to compare with the Kramers one.")
    else:
        fitted = float(coefficient)
        print("\nCoefficient of omega_well * omega_barrier / gamma:")
        print(f"  Fitted:  {fitted:.6g}")
        print(f"  Kramers: {expected:.6g}  (exp(-E_b / k_B T) / 2 pi)")
        print(f"  Relative difference: {abs(fitted / expected - 1):.3%}")

    predict = sp.lambdify(
        [omega_well, omega_barrier, friction], best, modules="numpy"
    )
    learned = predict(samples[:, 0], samples[:, 1], samples[:, 2])
    error = np.abs(learned / exact_rate - 1.0)
    print(
        "\nLearned expression against the solver over the sample: "
        f"mean {error.mean():.3%}, max {error.max():.3%}"
    )


# --- All parameters ----------------------------------------------------------


def sample_all_parameters(n_samples: int) -> np.ndarray:
    """Draw (omega_well, omega_barrier, gamma, E_b, k_B T) inside the Kramers regime.

    Each is log-uniform in its range; points outside the regime (see
    ``is_in_kramers_regime``, and ``MIN_BARRIER_IN_KBT`` to
    ``MAX_BARRIER_IN_KBT`` for E_b / k_B T) are dropped.
    Returns an array with shape ``(n_samples, 5)``.
    """
    ranges = [OMEGA_RANGE, OMEGA_RANGE, GAMMA_RANGE, BARRIER_ENERGY_RANGE, KBT_RANGE]
    low = np.log([r[0] for r in ranges])
    high = np.log([r[1] for r in ranges])
    for log_n_draws in range(int(np.ceil(np.log2(n_samples))), 20):
        unit = qmc.Sobol(d=5, scramble=True, seed=0).random_base2(m=log_n_draws)
        samples = np.exp(low + unit * (high - low))
        omega_well, omega_barrier, _gamma, barrier_energy, kbt = samples.T
        valid = is_in_kramers_regime(
            omega_well, omega_barrier, barrier_energy=barrier_energy, kbt=kbt
        ) & (
            (barrier_energy >= MIN_BARRIER_IN_KBT * kbt)
            & (barrier_energy <= MAX_BARRIER_IN_KBT * kbt)
        )
        if np.count_nonzero(valid) >= n_samples:
            return samples[valid][:n_samples]
    msg = f"Could not find {n_samples} samples inside the Kramers regime"
    raise RuntimeError(msg)


def run_all_parameters(*, n_samples: int = 300) -> None:
    """Learn the whole overdamped Kramers rate and compare it with the formula."""
    samples = sample_all_parameters(n_samples)
    all_params = [
        KramersParameters(
            omega_well=float(omega_well),
            omega_barrier=float(omega_barrier),
            barrier_energy=float(barrier_energy),
            m=MASS,
            temperature=float(kbt) / Boltzmann,
            gamma=float(gamma),
        )
        for omega_well, omega_barrier, gamma, barrier_energy, kbt in samples
    ]

    print(f"Solving the overdamped diffusion constant at {n_samples} points...")
    exact_rate = np.array([get_hop_rate(params) for params in all_params])
    kramers_rate = np.array([get_kramers_rate(params) for params in all_params])
    deviation = np.abs(kramers_rate / exact_rate - 1.0)
    print(
        f"Rates span {exact_rate.min():.2e} to {exact_rate.max():.2e}.\n"
        "Kramers formula against the solver over the sample: "
        f"mean {deviation.mean():.3%}, max {deviation.max():.3%}"
    )
    if deviation.max() > MAX_SOLVER_DEVIATION:
        msg = (
            f"The solver disagrees with the Kramers formula by {deviation.max():.1%} "
            "somewhere inside the regime: it may have returned a wrong answer. "
            "Check the sample before fitting."
        )
        raise RuntimeError(msg)

    variable_names = [
        "omega_well",
        "omega_barrier",
        "friction",
        "barrier_energy",
        "kbt",
    ]
    features = np.column_stack(
        [
            [params.omega_well for params in all_params],
            [params.omega_barrier for params in all_params],
            [params.gamma for params in all_params],
            [params.barrier_energy for params in all_params],
            [params.kbt for params in all_params],
        ]
    )
    model = fit_with_pysr(
        features,
        exact_rate,
        variable_names,
        unary_operators=["exp"],
        # No exp(exp(...)), which only makes the search harder.
        nested_constraints={"exp": {"exp": 0}},
        elementwise_loss=RELATIVE_LOSS,
        # exp(E_b / k_B T) is far too large for 32-bit floats at the top of the range.
        precision=64,
    )
    best = select_simplest_equation(model, RELATIVE_LOSS_TOLERANCE)
    print("\nSimplest expression within tolerance:", best)

    omega_well, omega_barrier, friction, barrier_energy, kbt = sp.symbols(
        variable_names
    )
    kramers = (
        omega_well
        * omega_barrier
        / (2 * sp.pi * friction)
        * sp.exp(-barrier_energy / kbt)
    )
    print(f"Kramers formula:                     {kramers}")
    ratio = sp.simplify(best / kramers)
    if ratio.free_symbols:
        print(f"\nLearned / Kramers does not reduce to a constant: {ratio}")
    else:
        print(f"\nLearned / Kramers = {float(ratio):.6g} (1 means an exact match)")

    predict = sp.lambdify(
        [omega_well, omega_barrier, friction, barrier_energy, kbt],
        best,
        modules="numpy",
    )
    learned = predict(*features.T)
    error = np.abs(learned / exact_rate - 1.0)
    print(
        "Learned expression against the solver over the sample: "
        f"mean {error.mean():.3%}, max {error.max():.3%}"
    )


# --- omega_well only ---------------------------------------------------------


def generate_training_data(
    base_params: KramersParameters, omega_wells: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find D at each omega_well, rescaled to the period of ``base_params``."""
    results = sweep_omega_well(base_params, omega_wells)
    normalised = normalise_to_delta_x(results, base_params.delta_x)
    return normalised["omega_well"], normalised["D_overdamped"]


def get_kramers_coefficient(base_params: KramersParameters) -> float:
    """Return C in D = C omega_well, for hops at the Kramers rate over delta_x_ref."""
    # The Kramers rate is linear in omega_well, so evaluate it at omega_well = 1.
    unit_rate = get_kramers_rate(replace(base_params, omega_well=1.0))
    return unit_rate * base_params.delta_x**2


def extract_slope(expression: sp.Expr, symbol: sp.Symbol) -> float | None:
    """Return the slope of ``expression`` if it is linear in ``symbol``, else None."""
    slope = sp.simplify(sp.diff(expression, symbol))
    if slope.free_symbols:
        return None
    return float(slope)


def run_omega_well_only() -> None:
    """Learn the coefficient of omega_well, holding everything else fixed."""
    base_params = KramersParameters(
        omega_well=0.2,
        omega_barrier=5.0,
        barrier_energy=10.0,
        m=1.0,
        temperature=0.5 / Boltzmann,
        gamma=0.1,
    )

    # Only fit where the Kramers formula should hold: well above the point where
    # the barrier cap spans k_B T.
    threshold = get_cap_threshold_omega_well(base_params)
    omega_wells = np.linspace(2 * threshold, 10.0, 60)
    omega_well_data, diffusion = generate_training_data(base_params, omega_wells)

    model = fit_with_pysr(omega_well_data.reshape(-1, 1), diffusion, ["omega_well"])
    best = select_simplest_equation(
        model, float(UNEXPLAINED_VARIANCE_TOLERANCE * np.var(diffusion))
    )
    print("\nSimplest expression within tolerance:", best)

    kramers_coefficient = get_kramers_coefficient(base_params)
    slope = extract_slope(best, sp.Symbol("omega_well"))
    if slope is None:
        print("\nThe expression is not linear in omega_well, so it has no single")
        print("coefficient to compare with the Kramers one.")
        return

    print(f"\nFitted coefficient:  {slope:.6g}")
    print(f"Kramers coefficient: {kramers_coefficient:.6g}")
    print(f"Relative difference: {abs(slope / kramers_coefficient - 1):.3%}")


if __name__ == "__main__":
    run_all_parameters()
