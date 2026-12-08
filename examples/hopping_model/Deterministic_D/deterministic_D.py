"""Find the diffusion constant deterministically while sweeping omega_well.

This is the deterministic counterpart of ``D_from_tangent.py``: instead of
fitting the MSD of many Langevin trajectories, D is found by solving the
Smoluchowski (overdamped) or Kramers (full Langevin) equation with the
solvers in ``classical_diffusion.kramers``, which have no sampling error.

Those solvers need a ``PeriodicSystem`` (a cosine series), so the
double-harmonic potential of ``KramersSystem1D`` is expanded as a Fourier
series first.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from classical_diffusion.hopping import KramersParameters, get_kramers_rate
from classical_diffusion.kramers import (
    get_diffusion_constant,
    get_diffusion_constant_overdamped,
)
from classical_diffusion.langevin import FourierTerm, PeriodicSystem
from scipy.constants import Boltzmann


def kramers_potential(x: np.ndarray, params: KramersParameters) -> np.ndarray:
    """Evaluate the periodic double-harmonic potential of ``KramersSystem1D``.

    A harmonic well, 1/2 omega_well^2 x^2, centred on each lattice site,
    joined smoothly to an inverted harmonic barrier,
    E_b - 1/2 omega_barrier^2 (x - x_0)^2, halfway between sites.
    """
    s0, s1 = params.omega_well, params.omega_barrier
    x_0 = params.delta_x / 2
    x_meet = s1**2 / (s0**2 + s1**2) * x_0
    periodic_x = np.mod(x + x_meet, 2 * x_0) - x_meet
    return np.where(
        periodic_x <= x_meet,
        0.5 * s0**2 * periodic_x**2,
        params.barrier_energy - 0.5 * s1**2 * (periodic_x - x_0) ** 2,
    )


def periodic_system_from_kramers(
    params: KramersParameters, *, n_terms: int = 128, n_samples: int = 4096
) -> PeriodicSystem:
    """Expand the double-harmonic potential as a cosine series on its lattice.

    The potential is even about each well, so only cosines appear. It is
    smooth to first order, so the amplitudes fall as 1 / n^3. An error in the
    barrier height enters D as exp(error / k_B T), so high barriers need more
    terms: against Lifson-Jackson at E_b = 20 k_B T, 32 terms are off by up
    to ~1%, and 128 by ~0.02%.
    """
    delta_x = params.delta_x
    x = np.linspace(0.0, delta_x, n_samples, endpoint=False)
    coefficients = np.fft.rfft(kramers_potential(x, params)) / n_samples
    terms = tuple(
        FourierTerm(miller=(n,), amplitude=2.0 * coefficients[n].real)
        for n in range(1, n_terms + 1)
    )
    return PeriodicSystem(
        gamma=params.gamma,
        temperature=params.temperature,
        m=params.m,
        lattice_vectors=np.array([[delta_x]]),
        terms=terms,
        units=params.units,
    )


def get_kramers_rate_diffusion(params: KramersParameters) -> float:
    """D = k delta_x^2 from the analytic Kramers rate, k, to each neighbour.

    Only valid for a high barrier (E_b >> k_B T) and high friction.
    """
    return get_kramers_rate(params) * params.delta_x**2


def sweep_omega_well(
    base_params: KramersParameters,
    omega_wells: np.ndarray,
    *,
    include_full_langevin: bool = False,
) -> dict[str, np.ndarray]:
    """Find D for each omega_well, holding every other parameter fixed.

    Note that delta_x depends on omega_well, so the lattice spacing changes
    across the sweep.
    """
    results: dict[str, list[float]] = {
        "omega_well": [],
        "delta_x": [],
        "D_overdamped": [],
        "D_kramers_rate": [],
        "D_full": [],
    }
    for omega_well in omega_wells:
        params = replace(base_params, omega_well=float(omega_well))
        system = periodic_system_from_kramers(params)

        results["omega_well"].append(float(omega_well))
        results["delta_x"].append(params.delta_x)
        results["D_overdamped"].append(get_diffusion_constant_overdamped(system))
        results["D_kramers_rate"].append(get_kramers_rate_diffusion(params))
        results["D_full"].append(
            get_diffusion_constant(system) if include_full_langevin else np.nan
        )
        print(
            f"omega_well = {omega_well:.4g}: "
            f"D_overdamped = {results['D_overdamped'][-1]:.6g}"
        )

    return {key: np.asarray(value) for key, value in results.items()}


def get_cap_threshold_omega_well(params: KramersParameters) -> float:
    """Find the omega_well at which the barrier cap spans exactly k_B T of energy.

    The inverted-parabola cap of the barrier covers
    dE_cap = E_b omega_well^2 / (omega_well^2 + omega_barrier^2) below the peak.
    The Kramers formula needs dE_cap to be at least a few k_B T, so this is
    roughly where it starts to be valid. Solving dE_cap = k_B T gives
    omega_well = omega_barrier sqrt(r / (1 - r)), r = k_B T / E_b.
    """
    ratio = params.kbt / params.barrier_energy
    if ratio >= 1.0:
        return float("inf")
    return params.omega_barrier * float(np.sqrt(ratio / (1.0 - ratio)))


def normalise_to_delta_x(
    results: dict[str, np.ndarray], reference_delta_x: float
) -> dict[str, np.ndarray]:
    """Rescale every D as if each potential had the period ``reference_delta_x``.

    delta_x changes with omega_well, and D = k delta_x^2 for hops at rate k,
    so D (delta_x_ref / delta_x)^2 = k delta_x_ref^2 compares the hop rates
    on a common length scale.
    """
    scale = (reference_delta_x / results["delta_x"]) ** 2
    return {
        key: value * scale if key.startswith("D_") else value
        for key, value in results.items()
    }


def plot_sweep(
    results: dict[str, np.ndarray],
    *,
    reference_delta_x: float,
    cap_threshold: float | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot D, normalised to a common delta_x, against omega_well.

    If ``cap_threshold`` is given, mark the omega_well where the barrier cap
    spans k_B T (see ``get_cap_threshold_omega_well``).
    """
    normalised = normalise_to_delta_x(results, reference_delta_x)
    figure, axes = plt.subplots(figsize=(8, 5))
    axes.plot(
        normalised["omega_well"],
        normalised["D_overdamped"],
        marker="o",
        label="Overdamped (Smoluchowski solver)",
    )
    if not np.all(np.isnan(normalised["D_full"])):
        axes.plot(
            normalised["omega_well"],
            normalised["D_full"],
            marker="s",
            label="Full Langevin (Kramers solver)",
        )
    axes.plot(
        normalised["omega_well"],
        normalised["D_kramers_rate"],
        linestyle="--",
        label=r"Kramers rate, $k\,\Delta x_\mathrm{ref}^2$",
    )
    if cap_threshold is not None:
        axes.axvline(
            cap_threshold,
            color="gray",
            linestyle=":",
            label=rf"$\Delta E_\mathrm{{cap}} = k_B T$ ($\omega_\mathrm{{well}}$ = {cap_threshold:.3g})",
        )
    axes.set_xlabel(r"$\omega_\mathrm{well}$")
    axes.set_ylabel(
        r"$D\,(\Delta x_\mathrm{ref} / \Delta x)^2$, "
        rf"$\Delta x_\mathrm{{ref}} = {reference_delta_x:.3g}$"
    )
    axes.set_title(r"Deterministic D against $\omega_\mathrm{well}$")
    axes.grid(visible=True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    return figure, axes


if __name__ == "__main__":
    # The same parameters as D_from_tangent.py; omega_well is swept below.
    base_params = KramersParameters(
        omega_well=0.2,
        omega_barrier=5.0,
        barrier_energy=10.0,
        m=1.0,
        temperature=0.5 / Boltzmann,
        gamma=0.1,
    )
    omega_wells = np.linspace(0.1, 10.0, 50)

    # The full Langevin solver takes ~10 s per point; the overdamped one ~0.1 s.
    results = sweep_omega_well(base_params, omega_wells, include_full_langevin=False)

    # Normalise every D to the period of the base potential.
    figure, _axes = plot_sweep(
        results,
        reference_delta_x=base_params.delta_x,
        cap_threshold=get_cap_threshold_omega_well(base_params),
    )
    output_path = Path(__file__).with_name("D_vs_omega_well.png")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output_path.resolve()}")
    plt.show()
