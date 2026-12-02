"""The assertions the WEST 57410 input audit makes about its own measurements.

The audit prints numbers; these are the statements that have to stay true for
those numbers to mean anything.  Each one is a comparison the audit already
performs, restated as a named expectation so a change in the pulse, the census,
the archive or the comparison itself turns the gate red instead of quietly
reporting a different number in the same field.

Kept free of IMAS, jax and matplotlib imports so a test can check the
expectations, and a stored receipt, without opening a database.
"""

from __future__ import annotations

import math

# The declared rectangle is the coil section the production field is built from,
# and the census filament contract resolves 5/6 of it, so the declared-to-census
# extent ratio is the same 1.2 for every coil.
CENSUS_EXTENT_RATIO = 1.2
CENSUS_EXTENT_TOLERANCE = 1e-9


class AuditContractError(AssertionError):
    """Raised when a measured input violates an expectation the audit states."""


def evaluate(record):
    """Return ``{name: holds}`` for every contract over one audit record."""
    summary = record["coil_summary"]
    magnetics = record["magnetics"]
    geometry = record["coil_geometry"]
    attribution = record["attribution"]
    extent = attribution["extent"]
    return {
        "curated_pulse_has_no_circuit_links": summary["curated_circuit_links"] == 0,
        "curated_pulse_has_no_supplies": summary["curated_supply_count"] == 0,
        "turns_agree_with_the_census": not summary["turns_mismatch_with_census"],
        "currents_agree_with_the_archive": summary["max_current_difference_A"] == 0.0,
        "plasma_current_is_absent": abs(summary["plasma_current_A"]) < 1.0,
        "probes_are_identical_to_the_archive": magnetics["probe_max_abs_difference_T"]
        == 0.0,
        "loops_are_inverted_against_the_archive": (
            math.isclose(magnetics["loop_ratio_min"], -1.0, abs_tol=1e-12)
            and math.isclose(magnetics["loop_ratio_max"], -1.0, abs_tol=1e-12)
        ),
        "machine_rectangles_equal_the_pulse": geometry["machine_equals_pulse"],
        "census_resolves_five_sixths_of_each_section": (
            abs(geometry["width_ratio_min"] - CENSUS_EXTENT_RATIO)
            <= CENSUS_EXTENT_TOLERANCE
            and abs(geometry["width_ratio_max"] - CENSUS_EXTENT_RATIO)
            <= CENSUS_EXTENT_TOLERANCE
        ),
        "material_implied_h_increases": record["material"]["h_monotone"],
        "one_flip_row_per_coil": attribution["flips"]["count"] == summary["coil_count"],
        "restored_extents_worsen_the_fit": (
            extent["restored"]["after_gain"] > extent["as_built"]["after_gain"]
        ),
        "lower_half_residual_exceeds_the_upper": (
            attribution["halves"]["lower_rms_T"] > attribution["halves"]["upper_rms_T"]
        ),
        "no_single_coil_flip_reaches_gain_one": all(
            abs(row["gain"]) < 0.9 for row in attribution["flips"]["rows"]
        ),
    }


def require(record):
    """Return ``evaluate(record)``, raising on the first expectation that fails."""
    expectations = evaluate(record)
    failed = [name for name, holds in expectations.items() if not holds]
    record["contracts"] = expectations
    if failed:
        raise AuditContractError("the input audit violates: " + "; ".join(failed))
    return expectations
