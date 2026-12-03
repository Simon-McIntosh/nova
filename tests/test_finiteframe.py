import numpy as np
import pytest

from nova.utilities.importmanager import skip_import

with skip_import("structural"):
    from nova.structural.finiteframe import finiteframe, scale

from nova.graphics.plot import Plot
from nova.structural.catenary import catenary


def test_couple(plot=False):
    "test node to node coupling (add_cp)"
    ff = finiteframe(frame="2D")
    ff.add_shape("circ", r=0.02, ro=0.01)
    ff.add_mat("tube", ["steel_cast"], [ff.section])
    # nodes
    ff.add_nodes([-1, 0, 0])
    ff.add_nodes([0, 0, 0])
    ff.add_nodes([0, 0, 0])
    ff.add_nodes([1, 0, 0])
    # elements
    ff.add_elements(n=[0, 1], part_name="s1", nmat="tube")
    ff.add_elements(n=[2, 3], part_name="s2", nmat="tube")
    # boundarys
    ff.add_bc(["fix"], 0, part="s1", ends=0)
    ff.add_bc(["fix"], 0, part="s2", ends=1)
    ff.add_cp([1, 2], dof="ny", rotate=False)
    # load
    ff.add_nodal_load(1, "fy", 0.25)
    # solve
    ff.solve()
    # check
    assert ff.D["y"][1] == ff.D["y"][2]
    # plot
    if plot:
        plt = Plot().plt
        with scale(ff.deform, -0.5):
            ff.plot_nodes()
            ff.plot_F(projection="xy", factor=0.25)
            ff.plot_displacment(projection="xy")
            plt.axis("off")


def test_rotational_couple(plot=False):
    ff = finiteframe(frame="3D")
    ff.add_shape("circ", r=0.2, ro=0.1)
    ff.add_mat("bar", ["steel_cast"], [ff.section])
    # central node
    ff.add_nodes([0, 0, 0])
    # radius and beam number
    R = 2
    nTF = 18
    # space beams around azimuth
    for i, theta in enumerate(np.linspace(0, 2 * np.pi, nTF, endpoint=False)):
        ff.add_nodes([R * np.cos(theta), 0, R * np.sin(theta)])
        ff.add_elements(n=[0, i + 1], part_name="s{:d}".format(i), nmat="bar")
        ff.add_bc(["fix"], [0], part="s{:d}".format(i), ends=0)
        if i > 0:
            # add rotation cp linking back to primary
            ff.add_cp([1, i + 1], dof="fix", rotate=True, axis="y")
    # specify dummy loads
    ff.add_nodal_load(1, "fx", 4e4)
    ff.add_nodal_load(2, "fz", 8e4)
    ff.solve()
    # check tangential dissplacment
    tangential = np.array(
        [
            f @ dz
            for f, dz in zip(
                ff.el["dz"], np.array([ff.D["x"], ff.D["y"], ff.D["z"]])[:, 1:].T
            )
        ]
    )
    assert np.isclose(tangential, tangential[0]).all()
    if plot:
        plt = Plot().plt
        with scale(ff.deform, -0.35):
            ff.plot_nodes()
            ff.plot_F(factor=0.5)
            ff.plot_displacment()
            plt.axis("off")


def test_catenary(plot=False):
    "test catenary with constant horizontal tension - low curvature"
    L, Lo = 1, 1.5
    cat = catenary(N=51)
    cat.solve("elastic", L, Lo)
    if plot:
        cat.plot(scale_factor=-0.2, projection="xy")
        cat.plot_moment()
    # the chain is drawn as straight elements, and each carries its own
    # weight in bending between nodes: w dl^2 / (12 EI) at the element ends
    area, modulus, density = cat.extract_section()
    stiffness = modulus * cat.mat[0]["mat_o"]["I"][1]
    weight = density * cat.g * area
    element_bending = weight * np.max(cat.el["dl"]) ** 2 / (12 * stiffness)
    assert np.max(np.abs(cat.part["chain"]["d2u"][:, 1])) < 1.5 * element_bending


def test_xy_plane_3D(plot=False):
    "ensure symetric behavior in xy plane with 3D frame elements"
    ff = finiteframe(frame="3D")
    ff.add_shape("circ", r=0.02, ro=0.01)
    ff.add_mat("tube", ["steel_cast"], [ff.section])
    # nodes
    X = np.zeros((21, 3))
    X[:, 0] = np.linspace(-1, 1, len(X))
    ff.add_nodes(X)
    # elements
    ff.add_elements(nmat="tube", part_name="tube")
    # boundarys
    ff.add_bc(["fix"], 0, part="tube", ends=0)
    ff.add_bc(["fix"], -1, part="tube", ends=1)
    # load
    ff.add_weight([0, -1, 0])  # gravity in y-dir
    # solve
    ff.solve()
    # check
    assert np.allclose(ff.D["y"][:10], ff.D["y"][11:][::-1])
    # plot
    if plot:
        plt = Plot().plt
        with scale(ff.deform, -0.5):
            ax = plt.subplots(1, 1)[1]
            ff.plot_nodes(ax=ax)
            ff.plot_F(projection="xy", factor=0.25)
            ff.plot_displacment(projection="xy")
            plt.axis("off")


def test_displacment_constraints(plot=False):
    "test displacment constraints"
    ff = finiteframe(frame="3D")
    ff.add_shape("circ", r=0.02, ro=0.01)
    ff.add_mat("tube", ["steel_cast"], [ff.section])
    # nodes
    X = np.zeros((5, 3))
    X[:, 0] = np.linspace(-1, 1, len(X))
    ff.add_nodes(X)
    # elements
    ff.add_elements(nmat="tube", part_name="tube")
    # boundarys
    ff.add_bc(["fix"], 0, part="tube", ends=0)
    ff.add_bc(["fix"], -1, part="tube", ends=1)
    # add displacment constraints in x,y,z
    ff.add_bc(["u"], 2, part="tube", ends=0, d=-0.005)
    ff.add_bc(["v"], 1, part="tube", ends=0, d=0.01)
    ff.add_bc(["w"], 3, part="tube", ends=0, d=-0.03)
    # load
    ff.add_nodal_load(2, "fx", 50)
    ff.add_nodal_load(3, "fy", 100)
    ff.add_weight([0, -1, 0])
    # solve
    ff.solve()
    # check
    assert np.allclose(
        np.array([-0.005, 0.01, -0.03]),
        np.array([ff.D["x"][2], ff.D["y"][1], ff.D["z"][3]]),
    )
    # plot
    if plot:
        plt = Plot().plt
        with scale(ff.deform, -0.5):
            ax = plt.subplots(1, 1)[1]
            ff.plot_nodes(ax=ax)
            ff.plot_F(projection="xy", factor=0.25)
            ff.plot_displacment(projection="xy")
            plt.axis("off")


if __name__ == "__main__":
    pytest.main([__file__])


def _straight_beam(nel, length=1.2, b=0.03, h=0.08):
    """Return a 3D frame holding one straight rectangular beam along x."""
    ff = finiteframe(frame="3D")
    ff.add_shape("rect", b=b, h=h)
    ff.add_mat("bar", ["steel_forged"], [ff.section])
    X = np.zeros((nel + 1, 3))
    X[:, 0] = np.linspace(0, length, nel + 1)
    ff.add_nodes(X)
    ff.add_elements(nmat="bar", part_name="bar")
    return ff


@pytest.mark.parametrize("axis", ["y", "z"])
def test_uniform_load_is_exact_on_a_coarse_mesh(axis):
    """A uniform load gives the closed-form midspan sag from four elements."""
    nel, length, b, h, w = 4, 1.2, 0.03, 0.08, 5e4
    ff = _straight_beam(nel, length, b, h)
    ff.add_bc(["pin"], 0)
    ff.add_bc(["pin"], nel)
    ff.add_bc(["rx"], 0)
    ff.update_rotation()
    load = [0, -w, 0] if axis == "y" else [0, 0, -w]
    for el in range(nel):
        ff.add_load(el=el, W=load)
    ff.solve()
    second_moment = h * b**3 / 12 if axis == "y" else b * h**3 / 12
    sag = -5 * w * length**4 / (384 * 205e9 * second_moment)
    assert np.isclose(ff.D[axis][nel // 2], sag, rtol=1e-9)
    # lumping the load without end moments leaves this 5% short


def test_reaction_includes_load_applied_at_a_support():
    """Support reactions balance the whole applied load."""
    nel, length, w = 4, 1.2, 5e4
    ff = _straight_beam(nel, length)
    ff.add_bc(["pin"], 0)
    ff.add_bc(["pin"], nel)
    ff.add_bc(["rx"], 0)
    ff.update_rotation()
    for el in range(nel):
        ff.add_load(el=el, W=[0, 0, -w])
    ff.solve()
    assert np.isclose(ff.Fr["fz"][0], w * length / 2, rtol=1e-9)
    assert np.isclose(ff.Fr["fz"][0] + ff.Fr["fz"][nel], w * length, rtol=1e-9)
    assert np.allclose(ff.Fr["fz"][1:nel], 0, atol=1e-6 * w * length)


def test_rectangle_twists_on_its_st_venant_constant():
    """A solid rectangle twists far more than its polar moment predicts."""
    nel, length, b, h, torque = 4, 1.2, 0.03, 0.08, 500.0
    ff = _straight_beam(nel, length, b, h)
    ff.add_bc(["fix"], 0)
    ff.add_nodal_load(nel, "mx", torque)
    ff.solve()
    shear_modulus = 205e9 / (2 * 1.29)
    constant = h * b**3 * (1 / 3 - 0.21 * b / h * (1 - b**4 / (12 * h**4)))
    twist = torque * length / (shear_modulus * constant)
    polar = torque * length / (shear_modulus * (b * h**3 + h * b**3) / 12)
    assert np.isclose(ff.D["tx"][nel], twist, rtol=1e-9)
    assert ff.D["tx"][nel] > 2.5 * polar


def test_tube_keeps_its_polar_moment():
    """A circular tube does not warp, so its torsion constant is polar."""
    ff = finiteframe(frame="3D")
    ff.add_shape("circ", r=0.02, ro=0.01)
    assert np.isclose(ff.section["J"], np.pi / 2 * (0.02**4 - 0.01**4))


def test_part_mass_is_density_times_volume():
    """A part's mass sums each element's own length."""
    nel, length, b, h = 6, 1.2, 0.03, 0.08
    ff = _straight_beam(nel, length, b, h)
    ff.add_bc(["fix"], 0)
    ff.solve()
    assert np.isclose(ff.part["bar"]["mass"], 7850 * b * h * length)
