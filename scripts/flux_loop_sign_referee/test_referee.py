"""Pin the loop-flux referee's functional, its mirror detector and its frames.

Three things have to be right before any number in the receipt means anything:

* the closed-polyline functional reproduces the reference implementation's
  worked cases, so a multi-position loop's flux is the angle-weighted ``psi``
  difference rather than the flux at one of its ends;
* a loop set whose signs are all flipped measures a scale of -1, so the
  detector really fires on a mirrored set;
* the committed receipt's copy-to-copy relations are exact and its COCOS frames
  follow from them, since the whole verdict rests on those relations.

The last test re-measures the two cheapest copies from their data files and
compares them with the committed receipt, so a silent change in the reader or
the coil model is caught rather than frozen into a stale JSON file.
"""

from __future__ import annotations

import copy as copy_module
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.flux_loop_sign_referee import referee

RECEIPT = Path("scripts/flux_loop_sign_referee/receipt.json")


def loop(positions):
    return dict(positions=positions)


def test_single_position_loop_is_the_flux_at_that_point():
    value = referee.assemble([loop([(4.0, 2.0, 0.0)])], np.array([6.0]))
    assert value[0] == pytest.approx(6.0)


def test_toroidal_quarter_arcs_weight_by_angle():
    # The reference implementation's worked case: four vertices spanning a
    # quarter turn each, psi(r, z) = r, expected -0.25.
    vertices = [
        (4.0, 0.0, 0.0),
        (4.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 2),
        (5.0, 0.0, 0.0),
    ]
    values = np.array([4.0, 4.0, 5.0, 5.0])
    assert referee.assemble([loop(vertices)], values)[0] == pytest.approx(-0.25)


def test_closing_edge_contributes():
    # The second worked case: the closing edge carries a quarter turn, and the
    # expected total is -0.125.
    vertices = [
        (4.0, 0.0, 0.0),
        (4.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 4),
    ]
    values = np.array([4.0, 4.0, 5.0, 5.0])
    assert referee.assemble([loop(vertices)], values)[0] == pytest.approx(-0.125)


def test_a_planted_mirror_measures_minus_one():
    prediction = np.array([1.0, -2.0, 3.5, 0.5, -4.0, 2.25])
    agreeing = referee.metrics(prediction, prediction)
    assert agreeing["scale_through_origin"] == pytest.approx(1.0)
    assert agreeing["correlation"] == pytest.approx(1.0)
    flipped = referee.metrics(prediction, -prediction)
    assert flipped["scale_through_origin"] == pytest.approx(-1.0)
    assert flipped["correlation"] == pytest.approx(-1.0)
    assert flipped["sign_agreement"] == 0.0


def receipt():
    return json.loads(RECEIPT.read_text())


def test_the_dd_to_cocos_statement_is_nova_io_sourcemaps():
    """The referee reads nova's own DD-to-COCOS rule, not a copy of it."""
    from nova.io.sourcemap import dd_equilibrium_convention

    assert referee.dd_equilibrium_convention is dd_equilibrium_convention


def test_every_copy_carries_its_dd_version_cocos_and_hashes():
    for record in receipt()["copies"]:
        assert record["dd_version"]
        assert record["cocos_container"] == referee.dd_equilibrium_convention(
            record["dd_version"]
        )
        assert record["hashes"]
        assert len(record["hashes"]) >= 3
        assert record["loop_count"] == len(record["vectors"]["stored"])


def test_copy_relations_are_recomputed_and_frames_follow():
    """The frame logic runs here; the committed frames only say where it landed.

    ``cross_check`` and ``resolve_frames`` are re-run on the receipt's per-copy
    measurements, so a change to either that moved a frame without the receipt
    being regenerated fails here rather than passing silently.
    """
    data = receipt()
    records = copy_module.deepcopy(data["copies"])
    assert referee.cross_check(records) == data["cross_check"]
    for record in records:
        record["frame"]["implied_values_cocos"] = None
        record["frame"]["basis"] = None
        record["frame"]["values_match_container"] = None
    referee.resolve_frames(records)
    for machine, pairs in data["cross_check"].items():
        for name, values in pairs.items():
            assert values["ratio_of_means"] == pytest.approx(1.0, abs=1e-9) or (
                values["ratio_of_means"] == pytest.approx(-1.0, abs=1e-9)
            )
            smallest = (
                values["max_absolute_sum"]
                if values["ratio_of_means"] < 0
                else values["max_absolute_difference"]
            )
            assert smallest < 1e-9
    frames = {
        record["frame"]["label"]: record["frame"]["implied_values_cocos"]
        for record in records
    }
    assert frames == {
        "WEST:curated": 17,
        "WEST:dd3": 11,
        "ITER:curated": 11,
        "AUG:source": 11,
        "AUG:dd3": 17,
        "AUG:curated": 11,
        "TCV:source": 17,
        "TCV:curated": 11,
    }
    matching = {
        record["frame"]["label"]: record["frame"]["values_match_container"]
        for record in records
    }
    assert matching["WEST:curated"] is True
    for label in ("ITER:curated", "AUG:curated", "TCV:curated"):
        assert matching[label] is False


def test_copy_relations_hold_across_the_shared_range():
    """One sign step separates a machine's copies, not a rescaling.

    The relation is exact where both copies are sampled and carries a small
    resampling residue where one of them is not, so the bound is absolute rather
    than at the float32 floor; the measured-sample check above is the exact one.
    """
    committed = receipt()["relation_sweep"]
    sweep = referee.relation_sweep(referee.COPIES)
    assert set(sweep) == {"WEST", "AUG", "TCV"}
    assert set(sweep) == set(committed)
    for machine, block in sweep.items():
        low, high = block["shared_range_s"]
        assert [low, high] == pytest.approx(committed[machine]["shared_range_s"])
        assert high > low
        for name, values in block["pairs"].items():
            assert len(values["times_s"]) >= 5
            smallest = min(
                values["max_absolute_sum"], values["max_absolute_difference"]
            )
            assert smallest < 0.1, (machine, name, values)
            for key in ("max_absolute_sum", "max_absolute_difference"):
                assert values[key] == pytest.approx(
                    committed[machine]["pairs"][name][key], abs=1e-9
                )


def test_delivered_copies_split_west_from_the_rest():
    data = receipt()
    measured = {
        record["frame"]["label"]: record["metrics"]["total"]["scale_through_origin"]
        for record in data["copies"]
        if record["role"] == "curated"
    }
    assert measured["WEST:curated"] > 0.5
    for label in ("ITER:curated", "AUG:curated", "TCV:curated"):
        assert measured[label] < -0.3


def test_coil_prediction_does_not_inherit_the_copy_sign():
    """The same pulse's DD 3 and DD 4 copies give the same coil flux."""
    receipt_data = {record["frame"]["label"]: record for record in receipt()["copies"]}
    west, west_dd3 = receipt_data["WEST:curated"], receipt_data["WEST:dd3"]
    predicted = np.array(west["vectors"]["coil"])
    predicted_dd3 = np.array(west_dd3["vectors"]["coil"])
    assert np.abs(predicted - predicted_dd3).max() < 1e-9
    stored = np.array(west["vectors"]["stored"])
    stored_dd3 = np.array(west_dd3["vectors"]["stored"])
    assert np.abs(stored + stored_dd3).max() < 1e-9


def test_remeasured_copies_match_the_receipt():
    data = {record["frame"]["label"]: record for record in receipt()["copies"]}
    aug_source = next(
        item
        for item in referee.COPIES
        if item["role"] == "source" and item["machine"] == "AUG"
    )
    for label, copy, fallback in (
        ("WEST:curated", referee.COPIES[0], None),
        ("AUG:source", aug_source, data["AUG:curated"]["slice"]["time_s"]),
    ):
        measured = referee.measure(copy, fallback_time=fallback)
        expected = data[label]["metrics"]["coil"]["scale_through_origin"]
        assert measured["metrics"]["coil"]["scale_through_origin"] == pytest.approx(
            expected, abs=1e-9
        )
        assert measured["slice"]["time_s"] == pytest.approx(
            data[label]["slice"]["time_s"], abs=1e-12
        )


def test_hashes_are_recorded_before_the_copy_is_read(monkeypatch):
    """The receipt pins the bytes measured, not the bytes left behind.

    A copy opened before its hashes are taken can change between the read and
    the hash, and the receipt would name a file state the numbers never saw.
    """
    seen = {}
    real_hashes = referee.directory_hashes
    real_entry = referee.entry_for

    def hashing(path):
        value = real_hashes(path)
        seen["done"] = True
        return value

    def opening(path, dd_version):
        assert seen.get("done"), "copy opened before its hashes were recorded"
        return real_entry(path, dd_version)

    monkeypatch.setattr(referee, "directory_hashes", hashing)
    monkeypatch.setattr(referee, "entry_for", opening)
    record = referee.measure(referee.COPIES[0])
    assert record["hashes"]


def test_every_copy_is_judged_against_its_own_dictionary_definition():
    """The expectation is the DD's own sentence, and each copy is measured by it.

    DD 3.42.0 and 4.1.0 are quoted from the dictionaries imas-python carries.
    The expected sign is -1 where the normal points downwards and +1 where it
    follows the loop's point order, so the labels below are a function of the
    copy's declared version rather than of anything another machine does.
    """
    assert "directed downwards" in referee.dd_flux_definition("3.42.0")
    assert "order of points" in referee.dd_flux_definition("4.1.0")
    outcome = {
        record["frame"]["label"]: (
            record["definition"]["expected_sign"],
            record["definition"]["defined_loops"],
            record["definition"]["compliant"],
        )
        for record in receipt()["copies"]
    }
    assert outcome == {
        "WEST:curated": (1, 0, None),
        "WEST:dd3": (-1, 17, True),
        "ITER:curated": (1, 261, False),
        "AUG:source": (-1, 18, False),
        "AUG:dd3": (-1, 18, True),
        "AUG:curated": (1, 18, False),
        "TCV:source": (-1, 38, False),
        "TCV:curated": (1, 0, None),
    }
    for record in receipt()["copies"]:
        definition = record["definition"]
        assert len(definition["undetermined_loops"]) == (
            record["loop_count"] - definition["defined_loops"]
        )
    # AUG stores its 18 loops in mixed order (11 wound upward, 7 downward).
    # The DD 3 expectation is the downward-normal flux of each loop, so the
    # per-loop score above is the definition's own reading and the archive is
    # the copy that fails it.  Because no single sign represents a per-loop
    # expectation, such a copy gets its frame from the exact copy relation.
    by_label = {record["frame"]["label"]: record for record in receipt()["copies"]}
    assert by_label["AUG:source"]["definition"]["normals"]["upward"] == 11
    assert by_label["AUG:source"]["definition"]["normals"]["downward"] == 7
    assert by_label["AUG:source"]["frame"]["basis"] == "identical to AUG:curated"
    assert by_label["AUG:dd3"]["frame"]["basis"].startswith("exact negative of")


def test_one_loop_per_copy_matches_a_raw_backend_read():
    """No converter sits between the file and the receipt's numbers.

    Each copy is opened at the DD version its own IDS declares; a single loop is
    then read straight from the backend dataset and must reproduce the value the
    IMAS access layer returned, to the bit.
    """
    for record in receipt()["copies"]:
        raw = record["raw_read"]
        assert raw["dataset"] == "magnetics/flux_loop[]&flux&data"
        assert raw["loop_index"] == 0
        assert raw["compared"] > 0
        assert raw["max_absolute_difference"] == 0.0
        assert raw["identical"] is True
        assert raw["file"].startswith(record["path"])


def test_every_copy_names_its_source_and_how_far_upstream_it_sits():
    for record in receipt()["copies"]:
        provenance = record["provenance"]
        assert provenance["origin"]
        assert provenance["note"]
        if record["machine"] in ("WEST", "ITER"):
            assert provenance["source_is"].startswith("upstream original")
        else:
            assert "our own copy" in provenance["source_is"]
            assert provenance["origin"].startswith("/home/ITER/mcintos/public")


def test_figure_uses_the_house_style_and_refuses_an_unsized_canvas():
    """The figure takes its furniture from nova.media.ink and names the size.

    The canvas rewrite is checked in both directions: a root tag carrying
    width and height is rewritten to the page size, and one carrying neither
    is refused rather than written back at an unknown size.
    """
    from nova.media.ink import trace_axes

    from scripts.flux_loop_sign_referee import plot_referee

    assert plot_referee.trace_axes is trace_axes
    sized = plot_referee.set_canvas(
        '<svg width="1008pt" height="518.4pt" xmlns="http://www.w3.org/2000/svg"/>'
    )
    assert 'width="31.1cm"' in sized
    assert 'height="16cm"' in sized
    with pytest.raises(ValueError):
        plot_referee.set_canvas('<svg xmlns="http://www.w3.org/2000/svg"/>')


def test_figure_legend_sits_inside_the_canvas_and_above_the_panels():
    """Every legend glyph is inside the saved canvas, and no panel overlaps it.

    The reviewer's clip is a geometric fact about the saved figure, so it is
    asserted on the figure's own coordinates rather than by eye.
    """
    import matplotlib.pyplot as plt

    from scripts.flux_loop_sign_referee import plot_referee

    figure, legend = plot_referee.build(receipt())
    try:
        figure.canvas.draw()
        box = legend.get_window_extent().transformed(figure.transFigure.inverted())
        assert 0.0 <= box.x0 <= box.x1 <= 1.0
        assert 0.0 <= box.y0 <= box.y1 <= 1.0
        for axes in figure.axes:
            assert axes.get_position().y1 <= box.y0
        assert not legend.get_frame().get_visible()
        measured = [collection for axes in figure.axes for collection in axes.collections]
        assert measured
        for axes in figure.axes:
            for collection in axes.collections:
                assert all(
                    collection.get_zorder() > line.get_zorder() for line in axes.lines
                )
    finally:
        plt.close(figure)


def test_prediction_and_hash_capabilities_are_the_owners():
    """The referee extends the WEST measurement modules rather than copying them.

    ``flux_chunked`` is the owned chunked Green's-function evaluation,
    ``filament_offsets`` the owned 5/6 filament quadrature, ``digest`` the
    owned file hash and ``iron_flux_from_solution`` the owned iron read.  The
    referee calls all four and keeps no local re-derivation of any of them.
    """
    from scripts.west_measurement_validation import flux_loops, inputs

    assert referee.flux_chunked is flux_loops.flux_chunked
    assert referee.iron_flux_from_solution is flux_loops.iron_flux_from_solution
    assert referee.digest is flux_loops.digest
    assert referee.filament_offsets is inputs.filament_offsets
    assert not hasattr(referee, "psi_at")
    assert not hasattr(referee, "iron_flux")
