"""Closed-form full-turn flux and field of a polygon-section ring.

The kernel in :mod:`nova.biot.polygon` reduces the cross-section surface integral
to a contour sum over the polygon's edges, does the edge-parameter integral in
closed form, and then integrates the remaining angle ``phi`` numerically.
Urankar does that last integral analytically as well (Part V, IEEE Trans. Magn.
26(3), 1171-1180, 1990), leaving per edge only two smooth ``arsinh`` integrals
that "evade an analytical treatment as yet".  This module carries out that
reduction for the FULL TURN, for the flux and for both field components.

The reduction.  Write ``phi = pi - 2 a`` (the paper's system-invariant angle
transformation) and carry the two ends of the quarter range as separate
variables,

    x = sin^2 a        vanishing at a = 0    (phi = pi)
    y = cos^2 a        vanishing at a = pi/2 (phi = 0),      x + y = 1

The full-turn integrand is even about ``phi = pi``, and even again in ``a``, so
one period collapses onto four times the quarter range -- the paper's case C, in
which every elliptic integral is COMPLETE.  Per edge and per limit ``u = z' - z``
the flux integrand gives

    W(u) = 4 integral_0^(pi/2) da (-cos 2a) g(u, a)

with ``g`` the edge antiderivative of :mod:`nova.biot.polygon`, and the edge's
contribution is ``-(W(u2) - W(u1))``.  The field comes from the paper's OWN field
integrand (eq 11b) rather than from differentiating the reduced flux, which would
need the derivatives of ``K``, ``E`` and ``Pi`` with respect to both the modulus
and the characteristic; all three components are built from the same four
transcendentals with different polynomial weights and share every reduction here.
Eq 11b's azimuthal component is the radial bracket weighted by ``sin phi`` instead
of ``cos phi``: the bracket is even about ``phi = pi`` and ``sin phi`` is odd, so
the ring carries no toroidal field.  That is reproduced by the algebra rather than
assumed, and the component is not formed.

Every quantity ``g`` is built from is a POLYNOMIAL in ``t = cos 2a = y - x``:

    cos phi = -t                        sin^2 phi = 1 - t^2 = 4 x y
    X = r' - r cos phi                  Y  = r1 - r cos phi
    Gamma = u + b1 X                    G^2 = u^2 + r^2 sin^2 phi
    B^2 = Y^2 + a0^2 r^2 sin^2 phi      D   = a sqrt(1 - k^2 x)

with ``a^2 = u^2 + (r + r')^2`` and ``k^2 = 4 r r'/a^2`` the usual ring modulus.
The four terms of ``g`` then reduce as follows.

* ``Gamma D/(2 a0^2)`` is a polynomial times ``D``: complete integrals of the
  first and second kind, nothing more.
* ``u r cos phi arsinh beta1`` is integrated by parts.  Its weight ``cos^2 2a``
  splits into its mean and an oscillatory part whose antiderivative
  ``sin 4a/8`` vanishes at BOTH ends, so no boundary term survives; the mean
  leaves the paper's residual ``integral arsinh beta1 da``, and the rest becomes
  rational, over ``G^2 D``.
* the ``arsinh beta2`` term likewise, its weight expanded in ``cos 2n a`` so the
  antiderivative of the oscillatory part again vanishes at both ends; the
  residual is ``integral arsinh beta2 da`` and the rest is rational over
  ``B^2 D``.  ``B^2 + Gamma^2 = a0^2 D^2`` is what makes the derivative rational.
* ``-(r^2/2) sin 2phi arctan beta3`` has weight ``-2 r^2 sin 2a cos^2 2a``, whose
  antiderivative ``cos^3 2a`` does NOT vanish at the ends, so this one leaves an
  explicit boundary term.  There ``sin phi -> 0`` drives ``beta3`` to infinity and
  the arctangent to ``+/- pi/2`` with sign ``sign(u (r1 +/- r))`` -- the same
  dead-band the rectangle kernel carries.  The interior part is rational over
  ``G^2 B^2 D``, and it separates onto the two denominators EXACTLY: with ``N``
  the arctangent's numerator and ``W = (r sin phi D)^2``, so that
  ``G^2 B^2 = N^2 + W``, the derivative's numerator ``2 W N' - N W'`` equals
  ``2 G^2 B^2 N' - N (G^2 B^2)'``, whose quotient is
  ``2 N' - N (G^2)'/G^2 - N (B^2)'/B^2`` -- a polynomial plus one term over each
  denominator on its own.  This is why the paper's eq 14c carries only the ``G^2``
  family and eq 14d only the ``B^2`` family, and it matters: a joint expansion
  over the combined pole set divides by the difference of the two near-unit
  characteristics, and that difference falls as the square of the section's
  aspect ratio.

So the whole evaluation is: two ``arsinh`` quadratures, one arctangent boundary
term, and rational functions over ``G^2``, ``B^2`` and ``D``.

Organisation, which is where the cost is.  A limit of an edge is one of the
polygon's CORNERS, and most of the reduction sees only that corner: ``u`` and the
corner's own radius fix the ring modulus and its complement, and with them the
whole harmonic moment stack, the ``G^2`` split with both of its pole seeds, and
the first residual ``arsinh`` integral.  The edge's SLOPE reaches only ``B^2``,
the arctangent's numerator and the derivative blocks.  Every corner of a closed
section is the end of two edges, so the corner part is formed once and read from
both -- :class:`_Vertex` holds it and :class:`_Edge` holds the rest.

That split says something stronger about one term.  The ``arsinh beta1``
contribution is a function of the corner alone in all three components, and a
section sums each edge's antiderivative as its lower limit less its upper, so
around a closed chain of edges it CANCELS: every corner carries it twice, once
with either sign.  It survives only where a horizontal edge is dropped (paper
eq 7a -- its integrand vanishes identically), which breaks the chain at that
edge's two ends.  So it is accumulated per corner against the signed number of
live edges meeting there, and for a section with no horizontal edge it is never
formed at all.

Conditioning, which is the whole difficulty.  Every polynomial below is carried
as a :mod:`nova.biot.rangefunction` object -- two exact end values plus a
harmonic bulk -- and that module sets out why neither half of the representation
can be dropped.  What is specific to this reduction is the pole structure it
answers to.  Each denominator is a quadratic with one root just past each end of
the range,

    G^2 = 4 r^2 (y + d)(x + d),   d = u^2/(2 r (r + c)),   c^2 = u^2 + r^2
    B^2 = 4 b1^2 r^2 (y + p)(x + q)

and BOTH ``d`` and ``p`` fall as the square of the section's aspect ratio -- ``d``
because the edge's height does, ``p`` because the target's offset from the edge's
extended line does.  A root that close makes the pole's own moment large, so the
weight it carries -- the numerator's value AT that end -- has to be exact in the
relative sense, which is what the end values supply.  Splitting a denominator is
then immediate rather than a root-finding problem, its two shifts following from
its own two end values and its ``x y`` coefficient.  The loss the harmonic bulk
avoids is measured: written in powers of a range variable instead, each edge
value came out at some hundreds of ulp rather than a few, and the section sum
differences those values against each other by up to five decades.

A target ON a section VERTEX drives every one of those small quantities to zero at
once, and it is a working configuration rather than a contrived one: these sections
are evaluated ACROSS themselves inside a plasma bundle, so a grid row lands on a
corner by alignment.  There ``u = 0`` and ``r' = r1 = r`` together, so both of
``G^2``'s roots and ``B^2``'s near root sit ON the range end and the modulus reaches
one, where ``K`` diverges logarithmically.  Two things carry it:

* ``k'^2 = (u^2 + (r' - r)^2)/a^2`` -- the target's squared distance to the edge's
  OWN END over the squared ring span -- is formed from the geometry and handed to
  every complete integral, because a float parameter cannot carry its own complement
  and ``K`` is then wrong by ``eps/k'^2``. This error grows without bound
  as a target approaches the corner.
* AT the corner the divergence itself cancels.  ``u = 0`` collapses the
  arctangent's numerator onto ``N = -b1 G^2`` exactly, so its interior part becomes
  ``-b1[(G^2)' - G^2 (B^2)'/B^2]``, and at ``phi = 0`` with ``r' = r`` the ratio
  ``G^2/B^2`` goes to ``1/a0^2`` while ``(B^2)'`` goes to ``a0^2 (G^2)'`` -- the
  bracket vanishes.  Every other term's weight on ``K`` carries a factor of
  ``sin^2 phi``, ``u`` or ``r1 -/+ r`` and vanishes on its own.  So the reduction's
  total weight on ``K`` is zero and :func:`nova.biot.elliptic._complete_kind`
  evaluates the moments' finite parts instead.

Sign and unit conventions, and the ``psi [Wb/A]`` normalisation, are those of
:func:`nova.biot.polygon.polygon_greens`.
"""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from multiprocessing import get_context
import os
import jax
import jax.numpy as jnp
from jax import lax
from typing import Iterator

import numpy as np

from nova.biot.elliptic import (
    POLE_HEADROOM,
    _cn_pole_moment_tangent,
    _harmonic_moments_tangent,
    _harmonic_pole_moments_tangent,
    _harmonic_root_moments_tangent,
    _sn_pole_moment_tangent,
    cn_pole_moment,
    cn_pole_moment_paired,
    harmonic_moments,
    harmonic_moments_paired,
    sn_pole_moment,
    sn_pole_moment_paired,
)
from nova.biot.gradedresidual import (
    QUARTER,
    _graded_residual_tangent,
    _grading_width,
    _rule,
    _weight_remainder,
    graded_residual,
)
from nova.biot.completeelliptic import _descent, _finite_part
from nova.biot.momentchannel import (
    POLE_CEILING,
    POLE_SWITCH,
    Channel,
    _across_tangent,
    _channel_split_tangent,
    _factorise_tangent,
)
from nova.biot.pairedfloat import add as paired_add
from nova.biot.pairedfloat import divide as paired_divide
from nova.biot.pairedfloat import multiply as paired_multiply
from nova.biot.pairedfloat import scale as paired_scale
from nova.biot.pairedfloat import square_root as paired_square_root
from nova.biot.pairedfloat import subtract as paired_subtract
from nova.biot.pairedfloat import value as paired_value
from nova.biot.pairedfloat import wrap as paired_wrap
from nova.biot.pairedfloat import where as paired_where
from nova.biot.polygon import _held_edge, _packed_topology, pack_section
from nova.biot.rangefunction import (
    _across_the_range_tangent,
    _array_program,
    _is_staged,
    _contract_tangent,
    _product_range_tangent,
    _product_tangent,
    _quotient_tangent,
    _scaled_tangent,
    _sine_squared_times_tangent,
    _total_tangent,
    _tangent_sum,
    _tangent_difference,
    across_the_range,
    contract,
    deflate,
    harmonic_multiply,
    paired_across_the_range,
    paired_product,
    paired_range_function,
    paired_scaled,
    paired_sine_squared_times,
    paired_total,
    product,
    range_function,
    scaled,
    sine_squared_times,
    total,
)

__all__ = [
    "packed_analytic_greens",
    "packed_analytic_moments",
    "polygon_analytic_field_moments",
    "polygon_analytic_flux",
    "polygon_analytic_flux_moment_executor",
    "polygon_analytic_flux_moments",
    "polygon_analytic_flux_moments_batched",
    "polygon_analytic_greens",
]

# Harmonics the reduced numerators reach, plus one.  The arctangent term is the
# deepest: an antiderivative weight of degree three against a numerator of degree
# two over a denominator whose derivative is degree one.  One more is carried so
# the root moments, which fold each harmonic onto its neighbours, reach the same
# order as the plain ones.
_HARMONICS = 9

# Nodes for the two arsinh integrals the reduction leaves numerical, split evenly
# between the two graded panels.  What they resolve is the O(1) variation between the
# two ends, the layers themselves being carried by the grading and their logarithms
# removed in closed form.  Measured over the four acceptance sections: the whole-
# section deviation is 2.3e-10 at 64 and saturates at 6e-12 from 128 on, the gap
# being the most slender section's near-contour targets.
_NODES = 128
MOMENT_ROW_NAMES = ("Psi", "PsiR", "PsiZ", "Br", "BrR", "BrZ", "Bz", "BzR", "BzZ")
"""The exact section rows, in the order the packed reduction returns them."""

# Each worker holds one full target-by-quadrature lane.  Sixteen fills the
# measured CPU allocation while keeping concurrent lane storage bounded.
_MAX_FLUX_MOMENT_WORKERS = 16

# Both panels span one end of the quarter range to the other: over a full turn every
# amplitude is the same right angle, so neither panel stops short of its own end.
_PANEL = (0.0, QUARTER)

# ``d/dx`` of ``G^2`` over the target radius squared, and the range variable
# itself: both are the same fixed pair of end values for every target, so they are
# built once out of scalars rather than once per column.
_RING_SLOPE_OVER_RADIUS_SQUARED = range_function([], -4.0, 4.0)
_VARIABLE = range_function([], -1.0, 1.0)


def _paired_range(term: tuple) -> tuple:
    """Lift an exact finite-section range into paired-fp64 coefficients."""
    bulk, near, far = term
    return paired_range_function(
        [paired_wrap(coefficient) for coefficient in bulk],
        paired_wrap(near),
        paired_wrap(far),
    )


@_array_program
def _oscillatory_primitive(weight: list) -> list:
    """Return ``P`` where the zero-mean weight integrates to ``sin(2a) P``.

    The flux moments raise the existing arsinh weights by one harmonic order.
    Through order four, ``sin(2 n a) = sin(2a) U_(n-1)(cos(2a))`` gives the
    bounded harmonic coefficients below directly.
    """
    padded = weight + [0.0 * weight[0]] * (5 - len(weight))
    if len(padded) > 5:
        raise ValueError("arsinh weight exceeds the flux-moment harmonic order")
    return [
        0.5 * padded[1] + padded[3] / 6.0,
        0.5 * padded[2] + padded[4] / 4.0,
        padded[3] / 3.0,
        padded[4] / 4.0,
    ]


def _weighted_root(vertex, term, *, differential=None):
    """Integrate the geometric root without cancelling divergent moments."""
    xp = vertex.xp
    node, quadrature = _rule(2 * vertex.nodes)
    r, u, offset = vertex.radius, vertex.level, vertex.offset
    radius = r + offset
    span = vertex.span
    width = _grading_width(xp.hypot(u, offset), 0.0 * r, span, xp)
    value = derivative = 0.0
    for panel, grading in enumerate((xp.ones_like(width), width)):
        stretch = 0.5 * xp.arcsinh(QUARTER / grading)[:, None] * (node + 1.0)
        angle = grading[:, None] * xp.sinh(stretch)
        jacobian = (
            0.5
            * xp.arcsinh(QUARTER / grading)[:, None]
            * grading[:, None]
            * xp.cosh(stretch)
        )
        near = xp.sin(angle) ** 2
        x, y = (1.0 - near, near) if panel else (near, 1.0 - near)
        root = xp.sqrt(
            u[:, None] ** 2
            + offset[:, None] ** 2
            + 4.0 * r[:, None] * radius[:, None] * y
        )
        normalised = root / span[:, None]
        end, remainder = _weight_remainder(term, panel, x, y, xp)
        weight = end[..., None] + remainder
        value = value + (jacobian * weight * normalised) @ quadrature
        if differential is not None:
            d_vertex, d_term = differential
            dr, du, doffset = (d_vertex[key] for key in ("radius", "level", "offset"))
            d_root = (
                u[:, None] * du[:, None]
                + offset[:, None] * doffset[:, None]
                + 2.0 * y * (dr * radius + r * (dr + doffset))[:, None]
            ) / root
            d_normalised = _quotient_tangent(
                root, d_root, span[:, None], d_vertex["span"][:, None]
            )
            d_end, d_remainder = _weight_remainder(d_term, panel, x, y, xp)
            derivative = (
                derivative
                + (
                    jacobian
                    * (
                        (d_end[..., None] + d_remainder) * normalised
                        + weight * d_normalised
                    )
                )
                @ quadrature
            )
    return value if differential is None else (value, derivative)


def _small_corner_band(vertex):
    """Select radial primitives inside the smooth half-radius."""
    return vertex.radius + vertex.offset < 0.5 * vertex.xp.hypot(
        vertex.radius, vertex.level
    )


def _small_corner_geometry(vertex, differential=None):
    """Carry explicit geometry derivatives into the paired-angle formulas."""
    differential = {} if differential is None else differential
    r = _EdgeScalar(vertex.radius, differential.get("radius"))
    u = _EdgeScalar(vertex.level, differential.get("level"))
    corner = r + _EdgeScalar(vertex.offset, differential.get("offset"))
    # Bound the unselected branch as well, so its traced operations stay finite.
    corner = _edge_select(
        _small_corner_band(vertex),
        corner,
        0.25 * (r * r + u * u).root(vertex.xp),
        vertex.xp,
    )
    return r, u, corner


def _small_corner_arsinh(vertex, differential=None):
    """Pair opposite angles before forming the small even arsinh integral."""
    xp = vertex.xp
    node, weights = _rule(64)
    cosine = xp.cos(QUARTER * (node + 1.0))
    r, u, cr = (v.column() for v in _small_corner_geometry(vertex, differential))
    minus = (u * u + (r - cr) ** 2 + 2 * r * cr * (1 - cosine)).root(xp)
    plus = (u * u + (r + cr) ** 2 - 2 * r * cr * (1 - cosine)).root(xp)
    quotient = 2 * cr / (minus + plus)
    # asinh((cr-rc)/G) + asinh((cr+rc)/G) = 2 atanh(2cr/(D- + D+)).
    paired = 2 * xp.arctanh(quotient.value)
    rule = 0.5 * QUARTER * weights
    value = ((paired * cosine**2) @ rule, paired @ rule)
    if differential is None:
        return value
    d_paired = 2 * quotient.tangent / (1 - quotient.value**2)
    return value, ((d_paired * cosine**2) @ rule, d_paired @ rule)


def _small_corner_horizontal(vertex, expansion_r, height, differential=None):
    """Integrate the paired filament kernel from the axis to a small corner.

    Opposite angles give c(1/Dminus-1/Dplus) =
    4 r s c²/(Dminus Dplus (Dminus+Dplus)). This preserves the cubic
    radial primitive without subtracting root and arsinh antiderivatives.
    The radial moment's axis constant is 2 pi r |u|; at u=0 its symmetric
    derivative is zero, as in the unreduced even integrand.
    """
    xp = vertex.xp
    node, weights = _rule(64)
    fraction = 0.5 * (node + 1.0)[None, :, None]
    cosine = xp.cos(QUARTER * (node + 1.0))[None, None, :]
    rule = 0.25 * QUARTER * weights[:, None] * weights[None, :]
    d_vertex, d_centre, d_height = (
        (None, None, None) if differential is None else differential
    )
    radius, level, corner = _small_corner_geometry(vertex, d_vertex)
    r, u, cr = (v.column().column() for v in (radius, level, corner))
    centre = _EdgeScalar(expansion_r, d_centre).column().column()
    source = cr * fraction
    minus = (u * u + (r - source) ** 2 + 2 * r * source * (1 - cosine)).root(xp)
    plus = (u * u + (r + source) ** 2 - 2 * r * source * (1 - cosine)).root(xp)
    kernel = 16 * r * source**2 * cosine**2 / (minus * plus * (minus + plus))

    def integrate(term):
        return _EdgeScalar(
            xp.sum(term.value * rule, axis=(1, 2)),
            None if differential is None else xp.sum(term.tangent * rule, axis=(1, 2)),
        )

    base = integrate(cr * kernel)
    absolute = _edge_select(level.value == 0.0, 0.0, level.absolute(xp), xp)
    radial = 2 * np.pi * radius * absolute + integrate(cr * (source - centre) * kernel)
    vertical = (level + _EdgeScalar(height, d_height)) * base
    terms = (base, radial, vertical)
    value = tuple(term.value for term in terms)
    return (
        value
        if differential is None
        else (value, tuple(term.tangent for term in terms))
    )


def _flux_line_weights(edge, vertex, expansion, height, differential=None):
    """Form line-primitive weights with bounded slope coordinates.

    A=1/sqrt(1+b²), B=b/sqrt(1+b²) are evaluated through 1/b for steep
    slopes. Factoring A before forming each weight removes the cancellations
    between powers of b and the plane intercept r1=corner_radius-b*u.
    """
    xp = edge.xp
    de, dv, dc, dh = ({}, {}, None, None) if differential is None else differential
    r = _EdgeScalar(vertex.radius, dv.get("radius"))
    u = _EdgeScalar(vertex.level, dv.get("level"))
    cr = r + _EdgeScalar(vertex.offset, dv.get("offset"))
    b = _EdgeScalar(edge.slope, de.get("slope"))
    centre, height = _EdgeScalar(expansion, dc), _EdgeScalar(height, dh)
    steep = xp.abs(b.value) > 1.0
    held = _edge_select(steep, 0.0, b, xp)
    forward = 1.0 / (1.0 + held**2).root(xp)
    inverse = 1.0 / _edge_select(steep, b, 1.0, xp)
    inverse_norm = (1.0 + inverse**2).root(xp)
    axial = _edge_select(steep, inverse.absolute(xp) / inverse_norm, forward, xp)
    slope = _edge_select(
        steep, _EdgeScalar(xp.sign(b.value)) / inverse_norm, held * forward, xp
    )
    p, s, t = _edge_product, _edge_scaled, _edge_total

    def constant(value):
        return _edge_range([], value * vertex.one, value * vertex.one)

    cosine = vertex.cosine, dv.get("cosine", ([], None, None))
    source = s(cosine, r)
    displacement = t(constant(cr), s(source, -1.0))
    plane = t(s(displacement, axial), constant(-slope * u))
    along = t(constant(axial * u), s(displacement, slope))
    sine_squared = t(
        (vertex.ring_squared, dv.get("ring_squared", ([None], None, None))),
        constant(-u * u),
    )
    squared = t(p(plane, plane), sine_squared)
    first = t(
        constant(axial * axial * cr - axial * slope * u), s(source, slope * slope)
    )
    lever = t(constant(height), s(plane, -slope))
    roots = (
        constant(axial * slope),
        s(
            t(
                s(first, 2 * slope),
                constant(-slope * centre),
                s(along, 0.5 * slope * slope),
            ),
            axial,
        ),
        s(t(s(lever, slope), s(first, axial), s(along, 0.5 * axial * slope)), axial),
    )
    residuals = (
        s(first, axial),
        s(
            t(p(first, t(first, constant(-centre))), s(squared, -0.5 * slope * slope)),
            axial,
        ),
        s(t(p(first, lever), s(squared, -0.5 * axial * slope)), axial),
    )
    return tuple(zip(roots, residuals, strict=True))


def _edge_residual_band(edge):
    """Select a plane pole close enough to amplify differentiated contractions."""
    xp = edge.xp
    distance = xp.minimum(
        xp.abs(edge.plane_offset), xp.abs(edge.plane_radius_value + edge.radius)
    )
    return distance < 1e-4 * edge.radius


@lru_cache(maxsize=None)
def _corner_remainder_rule(nodes):
    """Grade the quadratic endpoint zeros of the weighted arsinh remainder."""
    node, weight = _rule(nodes)
    width = 1e-4
    stretch = 0.5 * np.arcsinh(QUARTER / width) * (node + 1.0)
    angle = width * np.sinh(stretch)
    jacobian = 0.5 * np.arcsinh(QUARTER / width) * width * np.cosh(stretch)
    return np.sin(angle) ** 2, jacobian * weight


def _corner_remainder_band(radius, level, offset, xp):
    """Select the joint corner layer while preserving the distant contraction."""
    return (xp.abs(offset) <= 1e-3) & (xp.hypot(level, offset) < 1e-4 * radius)


def _corner_arsinh_remainder(radius, level, offset, nodes, xp):
    """Integrate sin²(a) cos²(a) asinh(N/W), whose endpoint weight vanishes.

    The quadratic zeros suppress the logarithmic endpoint and its sharper
    derivative layer. A fixed sinh grid resolves this smooth remainder without
    subtracting the large pole moments of its integration-by-parts contraction.
    The unweighted logarithm and its exact model integral remain in the graded
    residual. Fixed nodes introduce no target-dependent node-motion derivative.
    """
    near, weight = _corner_remainder_rule(nodes)
    r, u, o = radius[:, None], level[:, None], offset[:, None]
    result = 0.0
    for x, y in ((near, 1.0 - near), (1.0 - near, near)):
        numerator = o + 2.0 * r * y
        denominator = xp.sqrt(u**2 + 4.0 * r**2 * x * y)
        result = result + (x * y * xp.arcsinh(numerator / denominator)) @ weight
    return result


def _corner_arsinh_remainder_tangent(vertex, tangent):
    """Differentiate the weighted remainder at its fixed quadrature nodes."""
    xp = vertex.xp
    near, weight = _corner_remainder_rule(vertex.nodes)
    r, u, o = (value[:, None] for value in (vertex.radius, vertex.level, vertex.offset))
    dr, du, do = (tangent[key][:, None] for key in ("radius", "level", "offset"))
    result = 0.0
    for x, y in ((near, 1.0 - near), (1.0 - near, near)):
        numerator = o + 2.0 * r * y
        d_numerator = do + 2.0 * dr * y
        denominator = xp.sqrt(u**2 + 4.0 * r**2 * x * y)
        d_denominator = (du * (2.0 * u) + 4.0 * (dr * (2.0 * r)) * x * y) * (
            0.5 / denominator
        )
        quotient = numerator / denominator
        d_quotient = _quotient_tangent(
            numerator, d_numerator, denominator, d_denominator
        )
        result = (
            result
            + (x * y * d_quotient * (1.0 / xp.sqrt(1.0 + quotient * quotient))) @ weight
        )
    return result


class _Vertex:
    """The reduction against one target set at one polygon CORNER.

    Everything held here is a function of the target and that corner alone.  ``u``
    and the corner's own radius fix the ring modulus and its complement, and with
    them the harmonic moment stack, its radical-weighted fold, the ``G^2`` split
    with both of its pole seeds, and the first of the two residual ``arsinh``
    integrals; none of it sees the slope of the edge the corner belongs to.  Every
    corner of a closed section is the end of two edges, so this is formed once and
    read from both.

    The moment machinery lives here too -- the contractions and the pole route --
    because it is the moment stack that decides them, and :class:`_Edge` reaches
    through to it with the numerators the slope contributes.

    ``residual`` says whether the first residual integral is wanted.  The one term
    that uses it, :meth:`arsinh_terms`, is itself a function of the corner alone
    and so cancels around an unbroken chain of edges, and there it is not formed.
    """

    def __init__(
        self,
        r,
        z,
        corner_r,
        corner_z,
        nodes,
        *,
        residual: bool,
        paired=False,
        xp=np,
        stable_poles=False,
    ):
        self.xp = xp
        self.stable_poles = stable_poles
        self.nodes = nodes
        r = xp.asarray(r)
        z = xp.asarray(z)
        # r' - r is an end value a pole weight is formed from, so it comes from the
        # geometry rather than from r' less r: r' collapses to this corner's radius
        # at this limit, exactly.
        self.level = u = corner_z - z
        if stable_poles:
            self.level_pair = paired_subtract(paired_wrap(corner_z), paired_wrap(z))
        self.offset = offset = corner_r - r
        self.radius = r
        rp = offset + r
        # u = 0 -- a target exactly level with this corner -- drives BOTH of G^2's
        # roots onto the ends of the integration range, and the split below carries
        # that exactly: each shift is zero, and the numerator's value at the end it
        # sits on is zero with it, because every one carries either sin^2 phi or
        # u (r1 -/+ r).  The pole seeds return zero for a divergent moment on the
        # same reasoning, so no floor is needed and the configuration a grid whose
        # rows line up with the section's corners produces is evaluated rather than
        # approached.
        #
        # A target ON the corner adds r' = r and r1 = r to that, so the modulus
        # reaches one as well and the plane denominator's near root joins the ring's
        # on the range end.  What diverges there is the complete integral of the
        # first kind; the reduction's total weight on it is zero, because the
        # section's flux and field are bounded at its own corner, and the elliptic
        # module evaluates that finite part directly.
        self.radius_sum = radius_sum = r + rp
        a2 = u * u + radius_sum**2
        self.span = xp.sqrt(a2)
        parameter = 4.0 * r * rp / a2
        # 1 - k^2 = (u^2 + (r - r')^2)/a^2 -- the target's squared distance to this
        # corner over the squared ring span -- which the float parameter cannot
        # express.  EVERY complete integral is as sensitive to this complement as
        # the third-kind ones are to their own, K by eps/k'^2, so all of them are
        # given it.
        self.parameter = parameter
        self.parameter_complement = complement = (u * u + offset**2) / a2
        paired_parameter = None
        paired_complement = None
        paired_moments = None
        if paired:
            paired_a2 = paired_add(
                paired_multiply(paired_wrap(u), paired_wrap(u)),
                paired_multiply(paired_wrap(radius_sum), paired_wrap(radius_sum)),
            )
            paired_parameter = paired_divide(
                paired_scale(paired_multiply(paired_wrap(r), paired_wrap(rp)), 4.0),
                paired_a2,
            )
            paired_complement = paired_divide(
                paired_add(
                    paired_multiply(paired_wrap(u), paired_wrap(u)),
                    paired_multiply(paired_wrap(offset), paired_wrap(offset)),
                ),
                paired_a2,
            )
            paired_moments = harmonic_moments_paired(
                paired_parameter,
                _HARMONICS + POLE_HEADROOM + 2,
                complement=paired_complement,
                xp=xp,
            )
        one = xp.ones_like(parameter)
        self.one = one

        # one order past the harmonics for the root moments, and the pole family's
        # headroom past that, since its system is closed there
        self.channel = Channel(
            harmonic_moments(
                parameter, _HARMONICS + POLE_HEADROOM + 2, complement=complement, xp=xp
            ),
            parameter,
            harmonics=_HARMONICS,
            cn_seed=lambda shift: cn_pole_moment(
                shift, parameter, parameter_complement=complement, xp=xp
            ),
            sn_seed=lambda shift: sn_pole_moment(
                shift, parameter, parameter_complement=complement, xp=xp
            ),
            paired_moments=paired_moments,
            paired_parameter=paired_parameter,
            paired_cn_seed=(
                lambda shift: (
                    cn_pole_moment_paired(
                        shift, parameter_complement=paired_complement, xp=xp
                    )
                    if paired
                    else None
                )
            ),
            paired_sn_seed=(
                lambda shift: (
                    sn_pole_moment_paired(
                        shift, parameter_complement=paired_complement, xp=xp
                    )
                    if paired
                    else None
                )
            ),
            xp=xp,
        )
        self.moments = self.channel.moments
        self.root_moments = self.channel.root_moments

        # the corner's own range functions, each with its two end values formed
        # from the geometry
        self.cosine = range_function([], one, -one)
        self.edge_radius = range_function([], offset, radius_sum)
        self.ring_squared = range_function([4.0 * r * r], u * u, u * u)
        self.paired_cosine = _paired_range(self.cosine) if paired else None
        self.paired_edge_radius = _paired_range(self.edge_radius) if paired else None
        self.paired_ring_squared = _paired_range(self.ring_squared) if paired else None
        self.ring = self.split(self.ring_squared, self.paired_ring_squared)
        # Both residual quadratures run to the same limit -- the corner's amplitude
        # -- so the panels belong to the corner rather than to either integral, and
        # :class:`_Edge` reads them for its own.  Over a full turn every amplitude is
        # the same right angle and both panels reach their own end of the range.
        self.panels = (_PANEL, _PANEL)
        self.ring_residual = self._first_residual(nodes) if residual else None

    # The moment machinery is :class:`nova.biot.momentchannel.Channel`, which both
    # reductions share; these read through to this corner's own family so that
    # :class:`_Edge` asks the corner for a contraction rather than reaching past it.
    def split(self, denominator: tuple, paired_denominator=None) -> tuple:
        """Return one denominator's two pole shifts, weights, seeds and families.

        The ring denominator is the corner's own; the plane denominator is the
        edge's, and :class:`_Edge` splits it against this corner's modulus.
        """
        return self.channel.split(denominator, paired_denominator)

    def plain(self, term: tuple):
        """Return ``integral term/Delta da`` over the quarter range."""
        return self.channel.plain(term)

    def plain_paired(self, term: tuple):
        """Return the same contraction with retained fp64 residues."""
        return self.channel.plain_paired(term)

    def against_root(self, term: tuple, *, stable=False):
        """Return ``integral term Delta da`` over the quarter range."""
        reduced = self.channel.against_root(term)
        if stable:
            near = _corner_remainder_band(self.radius, self.level, self.offset, self.xp)
            return self.xp.where(near, _weighted_root(self, term), reduced)
        return reduced

    def against_root_paired(self, term: tuple):
        """Return the radical contraction with retained fp64 residues."""
        return self.channel.against_root_paired(term)

    def across(self, numerator: tuple, split: tuple):
        """Return ``integral numerator/(denominator Delta) da``."""
        if self.stable_poles and split is self.ring:
            ratio = 1.0 / (
                2.0
                * self.radius
                * (self.radius + self.xp.hypot(self.radius, self.level))
            )
            return _regular_across(
                self, numerator, split, (self.level, self.level), (ratio, ratio)
            )
        return self.channel.across(numerator, split)

    def across_paired(self, numerator: tuple, split: tuple):
        """Return the denominator contraction with retained fp64 residues."""
        return self.channel.across_paired(numerator, split)

    def _first_residual(self, nodes: int, *, weight=None):
        """Evaluate the ``arsinh beta1`` integral, over the ring denominator.

        Its boundary layers are set by ``u`` -- the target's offset from this
        corner's own level -- at both ends, and its curvature by the ring span;
        :func:`nova.biot.gradedresidual.graded_residual` carries the rest.
        """
        xp = self.xp
        radius = self.radius[:, None]
        level = self.level[:, None]
        offset = self.offset[:, None]
        span = 2.0 * xp.where(self.radius > 0.0, self.radius, 1.0)

        def pieces(x, y):
            return (
                offset + 2.0 * radius * y,
                xp.sqrt(level**2 + 4.0 * radius**2 * x * y),
            )

        level_offset = xp.abs(self.level)
        return graded_residual(
            (
                (level_offset, self.radius_sum, span, *self.panels[0]),
                (level_offset, self.offset, span, *self.panels[1]),
            ),
            pieces,
            nodes,
            xp,
            weight=weight,
        )

    def arsinh_terms(self):
        """Return the ``arsinh beta1`` contribution to the three integrands.

        A function of the target and this corner alone in all three components,
        which is why the section accumulates it per corner: around an unbroken
        chain of edges every corner carries it twice with opposite signs and it
        cancels exactly.

        By parts.  ``cos^2 2a`` splits into its mean and an oscillatory part whose
        antiderivative ``sin 4a/8`` vanishes at BOTH ends, so no boundary term
        survives; the mean leaves the paper's residual arsinh quadrature and the
        rest is rational over ``G^2 D``.  Both the flux's ``u r cos phi`` weight and
        the radial field's ``r cos^2 phi`` weight land on that same integral,
        ``cos phi = -cos 2a`` making them the same shape; the vertical field's
        weight is constant, so its term is the residual quadrature itself with no
        reduction.
        """
        r = self.radius
        u = self.level
        core = scaled(
            product(
                self.cosine,
                total(
                    self.ring_squared,
                    scaled(product(self.edge_radius, self.cosine), -r),
                ),
            ),
            -1.0,
        )
        first = 0.5 * self.ring_residual + (0.5 * r / self.span) * self.across(
            sine_squared_times(across_the_range(core)), self.ring
        )
        # cos²(2a) = 1 - 4 sin²(a) cos²(a) avoids the pole contraction
        # where its differentiated large terms lose the corner remainder.
        near = _corner_remainder_band(r, u, self.offset, self.xp)
        remainder = _corner_arsinh_remainder(r, u, self.offset, self.nodes, self.xp)
        first = self.xp.where(near, self.ring_residual - 4.0 * remainder, first)
        small_first, small_residual = _small_corner_arsinh(self)
        small = _small_corner_band(self)
        first = self.xp.where(small, small_first, first)
        residual = self.xp.where(small, small_residual, self.ring_residual)
        return 4.0 * u * r * first, 4.0 * r * first, 4.0 * u * residual

    def against_first_arsinh(self, weight: tuple):
        """Return ``integral weight arsinh(beta1) da`` over the quarter range.

        The mean retains the one residual quadrature.  Every oscillatory harmonic
        is integrated by parts; its antiderivative is ``sin(2a) P(cos(2a))`` and
        therefore vanishes at both ends.  The remaining derivative is rational
        over ``G^2 D`` and uses the corner's existing ring split and moment stack.
        In the corner layer the endpoint-subtracted quadrature evaluates the
        same weighted integral without cancelling divergent pole derivatives.
        """
        series = across_the_range(weight)
        mean = series[0]
        primitive = _oscillatory_primitive(series)
        derivative_numerator = total(
            self.ring_squared,
            scaled(product(self.edge_radius, self.cosine), -self.radius),
        )
        core = product(sine_squared_times(primitive), derivative_numerator)
        reduced = mean * self.ring_residual + (
            2.0 * self.radius / self.span
        ) * self.across(core, self.ring)

        return self.xp.where(
            _corner_remainder_band(self.radius, self.level, self.offset, self.xp),
            self._first_residual(self.nodes, weight=weight),
            reduced,
        )

    def flux_moment_residuals(self, expansion_r: float, target_z_minus_expansion_z):
        """Return the corner-only first-arsinh parts of ``(G_R, G_Z)``.

        Both incident live edges see the same corner coordinate and therefore the
        same weighted term.  It cancels around an unbroken contour and survives
        only where a dropped horizontal edge leaves a signed corner count.
        """
        r = self.radius
        u = self.level
        one = self.one
        source_cosine = scaled(self.cosine, r)
        sine_squared = total(
            self.ring_squared,
            range_function([], -u * u * one, -u * u * one),
        )
        radial_coefficient = total(
            scaled(
                total(
                    product(
                        source_cosine,
                        total(
                            source_cosine,
                            range_function([], -expansion_r * one, -expansion_r * one),
                        ),
                    ),
                    scaled(sine_squared, -0.5),
                ),
                u,
            ),
            range_function([], -(u**3) * one / 6.0, -(u**3) * one / 6.0),
        )
        vertical_coefficient = product(
            source_cosine,
            scaled(self.ring_squared, 0.5),
        )
        # The remaining vertical translation is the corner's base flux term:
        # (z_target - z_c) g, whose first-arsinh part is already assembled by
        # ``arsinh_terms``.  Keep it separate so the exact same arithmetic carries
        # the uniform reduction and its translation identity.
        radial = 4.0 * self.against_first_arsinh(
            product(self.cosine, radial_coefficient)
        )
        vertical = 4.0 * self.against_first_arsinh(
            product(self.cosine, vertical_coefficient)
        )
        base_flux = self.arsinh_terms()[0]
        return radial, vertical + target_z_minus_expansion_z * base_flux

    def horizontal_flux_line_moments(
        self, expansion_r: float, target_z_minus_expansion_z
    ):
        """Return flux line primitives on a horizontal source edge.

        The three rows are antiderivatives in source radius of the filament-flux
        integrand weighted by ``1``, ``R' - expansion_r`` and
        ``Z' - expansion_z``.  They use only the corner's existing root moments
        and first graded ``arsinh`` residual. Near a corner, the root and
        weighted residual are integrated on graded panels to preserve their
        finite derivatives.
        """
        one = self.one
        r = self.radius
        a = self.span
        outer = self.cosine
        source_cosine = scaled(outer, r)

        def constant(value):
            return range_function([], value * one, value * one)

        base = 4.0 * a * self.against_root(
            outer, stable=True
        ) + 4.0 * self.against_first_arsinh(product(outer, source_cosine))
        radial_root_weight = product(
            outer,
            total(
                scaled(self.edge_radius, 0.5),
                scaled(source_cosine, 2.0),
                constant(-expansion_r),
            ),
        )
        radial_arsinh_weight = product(
            outer,
            total(
                product(source_cosine, total(source_cosine, constant(-expansion_r))),
                scaled(self.ring_squared, -0.5),
            ),
        )
        radial = 4.0 * a * self.against_root(
            radial_root_weight, stable=True
        ) + 4.0 * self.against_first_arsinh(radial_arsinh_weight)
        vertical = (self.level + target_z_minus_expansion_z) * base
        direct = _small_corner_horizontal(self, expansion_r, target_z_minus_expansion_z)
        return tuple(
            self.xp.where(_small_corner_band(self), d, v)
            for d, v in zip(direct, (base, radial, vertical), strict=True)
        )


@_array_program
def _plane_pole_factor(radius, level, offset, slope, count, *, xp=np, weighting=None):
    """Factor the arctangent pole numerator with compensated fp64 products.

    At the plane root, ``N/h = u + 2 R rho h (2 b R (1+s) - u)``.
    Its two terms can nearly cancel away from the line, so the geometric root
    and this coefficient retain their product and summation residues together.
    """
    r, h, b = (paired_wrap(v) for v in (radius, offset, slope))
    one = paired_wrap(1.0 + 0.0 * radius)
    r1 = paired_add(r, h)
    b2 = paired_multiply(b, b)
    leading = paired_scale(paired_multiply(b2, paired_multiply(r, r)), 4.0)
    curved = paired_value(leading) != 0.0
    held = paired_where(curved, leading, one, xp)
    near = paired_divide(paired_multiply(h, h), held)
    radius_sum = paired_add(r1, r)
    far = paired_divide(paired_multiply(radius_sum, radius_sum), held)
    pivot = paired_subtract(paired_add(one, far), near)
    radical = paired_square_root(
        paired_add(paired_multiply(pivot, pivot), paired_scale(near, 4.0)), xp
    )
    ratio = paired_divide(
        paired_scale(one, 2.0), paired_multiply(held, paired_add(pivot, radical))
    )
    linear_radius = paired_where(curved, one, r1, xp)
    linear = paired_divide(one, paired_scale(paired_multiply(r, linear_radius), 4.0))
    ratio = paired_where(curved, ratio, linear, xp)
    shift = paired_multiply(paired_multiply(h, h), ratio)
    span = paired_add(one, shift)
    lever = paired_scale(paired_multiply(paired_multiply(r, ratio), h), 2.0)
    coefficient = paired_add(
        level,
        paired_multiply(
            lever,
            paired_subtract(
                paired_scale(paired_multiply(paired_multiply(b, r), span), 2.0), level
            ),
        ),
    )
    derivative = paired_scale(
        paired_add(
            r1,
            paired_multiply(
                paired_multiply(b2, r), paired_add(one, paired_scale(shift, 2.0))
            ),
        ),
        -4.0,
    )
    weight = one
    t = paired_scale(paired_add(one, paired_scale(shift, 2.0)), -1.0)
    if weighting is None:
        for _ in range(count):
            weight = paired_multiply(weight, t)
    else:
        weight = paired_scale(one, 0.0)
        for weight_coefficient in reversed(weighting):
            weight = paired_add(
                paired_multiply(weight, t), paired_wrap(weight_coefficient)
            )
    factor = paired_multiply(paired_multiply(coefficient, derivative), weight)
    return paired_value(shift), paired_value(ratio), paired_value(factor)


@_array_program
def _joint_cn_pole_product(
    shift,
    complement,
    root,
    ratio,
    end_factor,
    other,
    remainder,
    *,
    xp=np,
    pole_factor=None,
):
    """Contract a geometric pole weight through a normalized elliptic descent.

    The shift is ``ratio * root**2`` and the near numerator is
    ``root * end_factor``. Keeping their ratio factored removes differentiation
    of a vanishing weight times a divergent third-kind seed.
    """
    span = 1.0 + shift
    pole = shift / span
    scale = xp.sqrt(ratio / span)
    pole_root = xp.abs(root) * scale
    coefficient = root * end_factor * span - shift * (other + span * remainder)
    normalized = xp.sign(root) * end_factor * span / scale - pole_root * span * (
        other + span * remainder
    )
    if pole_factor is not None:
        coefficient = root * pole_factor
        normalized = xp.sign(root) * pole_factor / scale
    radicals, arithmetic = _descent(complement, xp)
    denominator = pole + radicals[0]
    inverse = pole_root / denominator
    cosine = normalized * (1.0 + pole) / denominator
    sine = 2.0 * coefficient * (1.0 + radicals[0]) / denominator
    for radical in radicals[1:]:
        divisor = 1.0 + radical * inverse * inverse
        cosine, sine, inverse = (
            (cosine + sine * inverse) / divisor,
            2.0 * (sine + radical * cosine * inverse) / divisor,
            inverse / divisor,
        )
    result = (
        (0.5 * np.pi)
        * (sine + cosine * arithmetic)
        / (arithmetic * (1.0 + arithmetic * inverse) * span)
    )
    held_pole = xp.where(pole > 0.0, pole, 1.0)
    finite = coefficient * _finite_part(held_pole, 1.0, 1.0, xp) / span
    return xp.where(complement > 0.0, result, finite)


@jax.custom_jvp
def _pole_product_traced(shift, complement, root, ratio, factor, finite_slope):
    return _joint_cn_pole_product(
        shift,
        complement,
        root,
        ratio,
        0.0,
        0.0,
        0.0,
        pole_factor=factor,
        xp=jnp,
    )


@_pole_product_traced.defjvp
def _pole_product_tangent(primals, tangents):
    def evaluate(shift, complement, root, ratio, factor, finite_slope):
        return _joint_cn_pole_product(
            shift,
            complement,
            root,
            ratio,
            0.0,
            0.0,
            0.0,
            pole_factor=factor,
            xp=jnp,
        )

    value, ordinary = jax.jvp(evaluate, primals, tangents)
    limit = tangents[2] * primals[4] * primals[5]
    return value, jnp.where(primals[2] == 0.0, limit, ordinary)


@_array_program
def _regular_pole_contraction(
    numerator,
    shift,
    root,
    ratio,
    end_factor,
    pole_factor,
    moments,
    family,
    complement,
    complete_e,
    *,
    mirrored,
    xp,
):
    bulk, near, far = numerator
    end, other = (far, near) if mirrored else (near, far)
    t = (1.0 if mirrored else -1.0) * (1.0 + 2.0 * shift)
    quotient, remainder = deflate(bulk, t) if bulk else ([], 0.0)
    if pole_factor is None:
        pole_factor = end_factor * (1.0 + shift) - root * ratio * (
            other + (1.0 + shift) * remainder
        )
    held_complement = xp.where(complement > 0.0, complement, 1.0)
    if mirrored:
        scale = xp.sqrt(held_complement)
        pole_complement = 1.0 / held_complement
        finite_slope = scale * (moments[0] - complete_e)
    else:
        scale = 1.0
        pole_complement = complement
        finite_slope = moments[0] - complete_e / held_complement
    if xp is jnp:
        weighted = (
            _pole_product_traced(
                shift, pole_complement, root, ratio, pole_factor, finite_slope
            )
            / scale
        )
    else:
        weighted = (
            _joint_cn_pole_product(
                shift,
                pole_complement,
                root,
                ratio,
                0.0,
                0.0,
                0.0,
                pole_factor=pole_factor,
                xp=xp,
            )
            / scale
        )
    value = (
        weighted
        + (other - end) * moments[0]
        + contract(
            harmonic_multiply([0.5 + shift, 0.5 if mirrored else -0.5], bulk), moments
        )
        - shift
        * (1.0 + shift)
        * (-2.0 if mirrored else 2.0)
        * contract(quotient, moments)
    )
    if family is None:
        return value
    return xp.where(
        shift <= POLE_SWITCH, value, contract(across_the_range(numerator), family)
    )


def _regular_across(
    vertex,
    numerator,
    split,
    roots,
    ratios,
    *,
    end_factors=(0.0, 0.0),
    near_factor=None,
):
    factors, poles = split[:2]
    result = factors[2] * vertex.plain(numerator)
    for index in range(2):
        live = factors[index] != 0.0
        result = result + factors[index] * _regular_pole_contraction(
            numerator,
            vertex.xp.where(live, factors[index + 3], 1.0),
            vertex.xp.where(live, roots[index], 1.0),
            vertex.xp.where(live, ratios[index], 1.0),
            end_factors[index],
            near_factor if index == 0 else None,
            vertex.moments,
            poles[index + 2],
            vertex.parameter_complement,
            vertex.root_moments[0],
            mirrored=bool(index),
            xp=vertex.xp,
        )
    return result


class _Edge:
    """One polygon edge's slope-dependent reduction against one target set.

    Holds what the edge's SLOPE reaches and nothing more: the plane denominator
    ``B^2``, the arctangent's numerator and the derivative blocks.  Both are
    independent of which of the edge's two limits is being evaluated, so they are
    formed once for the pair.  Everything the slope does not reach belongs to the
    corner and is held by :class:`_Vertex`, which :meth:`terms` takes.
    """

    def __init__(self, r, z, edge, nodes, *, xp=np, stable_poles=False):
        self.xp = xp
        self.stable_poles = stable_poles
        r = xp.asarray(r)
        z = xp.asarray(z)
        ra, za, rb, zb = edge
        self.nodes = nodes
        self.radius = r
        self.slope = b1 = (rb - ra) / (zb - za)
        self.squared_slope = a02 = 1.0 + b1 * b1
        self.axial_slope = xp.sqrt(a02)
        if stable_poles:
            self.plane_offset = plane_offset = (
                (ra - r) * (zb - za) - (rb - ra) * (za - z)
            ) / (zb - za)
            self.plane_radius_value = r1 = ra - b1 * (za - z)
        else:
            self.plane_offset = plane_offset = (
                (ra - r) * (zb - z) - (rb - r) * (za - z)
            ) / (zb - za)
            self.plane_radius_value = r1 = r + plane_offset
        self.plane_radius = range_function([], plane_offset, r1 + r)
        self.plane_squared = range_function(
            [4.0 * b1 * b1 * r * r], plane_offset**2, (r1 + r) ** 2
        )
        self.edge_slope = range_function(
            [],
            -4.0 * r1 * r - 4.0 * b1 * b1 * r * r,
            -4.0 * r1 * r + 4.0 * b1 * b1 * r * r,
        )
        self.edge_slope_over_radius = range_function(
            [], -4.0 * r1 - 4.0 * b1 * b1 * r, -4.0 * r1 + 4.0 * b1 * b1 * r
        )
        self.paired_plane_radius = _paired_range(self.plane_radius)
        self.paired_plane_squared = _paired_range(self.plane_squared)
        self.paired_edge_slope = _paired_range(self.edge_slope)
        self.paired_edge_slope_over_radius = _paired_range(self.edge_slope_over_radius)

    def _across(
        self,
        vertex,
        numerator,
        split,
        *,
        end_factors=(0.0, 0.0),
        pole_factor=None,
    ):
        if not self.stable_poles:
            return vertex.across(numerator, split)
        xp = self.xp
        r = self.radius
        if split is vertex.ring:
            root = vertex.level
            ratio = 1.0 / (2.0 * r * (r + xp.hypot(r, root)))
            roots, ratios = (root, root), (ratio, ratio)
        else:
            leading = 4.0 * self.slope**2 * r**2
            curved = leading != 0.0
            held = xp.where(curved, leading, 1.0)
            root = self.plane_offset
            far = self.plane_radius_value + r
            pivot = 1.0 + far**2 / held - root**2 / held
            near_live = (split[0][0] != 0.0) & (split[0][3] <= POLE_SWITCH)
            far_live = (split[0][1] != 0.0) & (split[0][4] <= POLE_SWITCH)
            near_denominator = held * (pivot + xp.sqrt(pivot**2 + 4.0 * root**2 / held))
            near_denominator = xp.where(curved & near_live, near_denominator, 1.0)
            far_denominator = xp.where(
                curved & far_live, held * (1.0 + split[0][3]), 1.0
            )
            gap = 4.0 * r * self.plane_radius_value
            gap = xp.where(gap != 0.0, xp.abs(gap), 1.0)
            ratios = (
                xp.where(curved, 2.0 / near_denominator, 1.0 / gap),
                xp.where(curved, 1.0 / far_denominator, 1.0 / gap),
            )
            roots = root, far
        return _regular_across(
            vertex,
            numerator,
            split,
            roots,
            ratios,
            end_factors=end_factors,
            near_factor=pole_factor,
        )

    def _second_residual(self, vertex: _Vertex, *, paired: bool = False, weight=None):
        """Evaluate the ``arsinh beta2`` integral, over the plane denominator.

        Its boundary layers are set by the target's offset from the edge's extended
        line at one end and by the sum radius at the other, and its curvature comes
        from the denominator's OWN expansion rather than from the ring span alone:
        ``W^2 = w^2 + h^2 b^2 + O(b^4)`` at each end, and taking ``h`` from that is
        what leaves NOTHING at the end's own scale for the quadrature to resolve.
        It matters where the offset is small -- the term it adds is of relative size
        ``w`` over the ring span, exactly the size of the feature it removes.  A
        non-positive curvature means the denominator does not turn over at that end
        at all, and then its offset is of order the ring span and there is no layer
        to model.
        """
        xp = self.xp
        r = self.radius
        u = vertex.level
        b1 = self.slope
        radius = r[:, None]
        level = u[:, None]
        offset = vertex.offset
        plane_offset = self.plane_offset
        r1 = self.plane_radius_value
        held_radius = xp.where(r > 0.0, r, 1.0)
        # the slope belongs to the edge, so it is per PAIR when each pair carries its
        # own section and a scalar when they all share one; a trailing axis for the
        # quadrature's nodes covers both, being a length of one in the second case
        slope = xp.asarray(b1)[..., None]
        squared_slope = xp.asarray(self.squared_slope)[..., None]

        def pieces(x, y):
            return (
                level + slope * offset[:, None] + 2.0 * slope * radius * y,
                xp.sqrt(
                    (plane_offset[:, None] + 2.0 * radius * y) ** 2
                    + 4.0 * squared_slope * radius**2 * x * y
                ),
            )

        def curvature(coefficient):
            return xp.where(
                coefficient > 0.0,
                2.0 * xp.sqrt(xp.abs(held_radius * coefficient)),
                2.0 * self.axial_slope * held_radius,
            )

        return graded_residual(
            (
                (
                    xp.abs(r1 + r),
                    u + b1 * vertex.radius_sum,
                    curvature(b1 * b1 * held_radius - r1),
                    *vertex.panels[0],
                ),
                (
                    xp.abs(plane_offset),
                    u + b1 * offset,
                    curvature(r1 + b1 * b1 * held_radius),
                    *vertex.panels[1],
                ),
            ),
            pieces,
            self.nodes,
            xp,
            paired=paired,
            weight=weight,
        )

    def terms(self, vertex: _Vertex, *, paired: bool = False):
        """Return ``(W_psi, W_r, W_z)``, this edge's integrands at one limit.

        Each is ``4 integral_0^(pi/2) da`` of one of the paper's edge integrands,
        the quarter range being all the full turn needs, LESS the ``arsinh beta1``
        contribution -- which is the corner's own, and is accumulated there.  The
        flux comes from eq 10b and the two field components from eq 11b.
        """
        xp = self.xp
        one = vertex.one
        r = self.radius
        u = vertex.level
        b1 = self.slope
        a = vertex.span
        a0 = self.axial_slope
        a02 = self.squared_slope
        r1 = self.plane_radius_value
        # the plane denominator is the edge's, its split this corner's modulus
        plane = vertex.split(
            self.plane_squared, self.paired_plane_squared if paired else None
        )
        plane_residual = self._second_residual(vertex, paired=paired)
        gamma = range_function([], u + b1 * vertex.offset, u + b1 * vertex.radius_sum)
        # N = u X - b1 G^2.  Its value at either end collapses onto u times the
        # plane radius there, because r' - b1 u is r1 exactly -- which is what makes
        # the near-end weight u (r1 - r), of order the squared aspect ratio, a
        # product of exact quantities instead of an alternating sum.
        arctan_numerator = range_function(
            [-4.0 * b1 * r * r], u * self.plane_offset, u * (r1 + r)
        )
        # each of the arctangent's three pieces carries an explicit factor of the
        # target radius against the single factor the reduction divides by;
        # cancelling them here rather than numerically is what keeps the term finite
        # on the axis, where all three vanish together.  A range function's
        # derivative in x follows from its end values and its bulk directly:
        # d/dx (n x + f y + x y T) = (n - f) + (y - x) T for constant T.
        arctan_slope_over_radius = range_function(
            [], -2.0 * u + 4.0 * b1 * r, -2.0 * u - 4.0 * b1 * r
        )

        # the three components differ only in the weights they put on the same
        # reductions, so every product that does not carry a weight is formed once
        plane_derivative = product(gamma, self.edge_slope)
        over_ring = product(arctan_numerator, _RING_SLOPE_OVER_RADIUS_SQUARED)
        over_plane = product(arctan_numerator, self.edge_slope_over_radius)

        def against_second_arsinh(build):
            """Return ``integral build arsinh beta2 da`` over the quarter range.

            By parts, with the weight taken in ``cos 2n a`` so that the
            antiderivative of its oscillatory part -- a sum of ``sin 2n a/2n`` --
            vanishes at both ends and only the mean's residual quadrature survives
            as a boundary-free term.  ``sin 2n a`` factors as ``sin 2a`` times a
            polynomial in ``cos 2a``, so what multiplies the derivative is
            ``sin^2 phi`` times a polynomial, and the part of that derivative
            carrying ``B^2`` cancels the denominator outright.  Weights up to degree
            three appear: three in the flux, two and one in the field.
            """
            weight = across_the_range(build()) + [0.0 * one] * 4
            # the antiderivative of the oscillatory part is
            # sum_n w_n sin 2n a/(2n) = sin 2a times a polynomial in cos 2a,
            # because sin 2n a factors that way; the mean is the harmonic
            # coefficient of order zero and leaves the residual quadrature
            mean = weight[0]
            core = sine_squared_times(
                [
                    0.5 * weight[1] + weight[3] / 6.0,
                    0.5 * weight[2],
                    weight[3] / 3.0,
                ]
            )
            return (
                mean * plane_residual
                + (2.0 * b1 * r / (a0 * a)) * vertex.plain(core)
                + (0.5 / (a0 * a))
                * self._across(vertex, product(core, plane_derivative), plane)
            )

        # sin phi -> 0 at both ends drives beta3 to infinity, so the arctangent lands
        # on +/- pi/2 with these signs -- the same dead-band the rectangle kernel has.
        #
        # Not at the edge's own endpoint, though.  beta3's numerator collapses onto
        # u (r1 -/+ r) there, so when that vanishes the endpoint limit is set by the
        # next order in sin^2 phi instead: at phi = 0 the numerator goes as -b1 G^2
        # and the denominator as r sin phi D, and with the target ON the endpoint both
        # go as sin^2 phi with the ratio -b1 exactly -- the arctangent lands on
        # -arctan b1 rather than on zero or on the dead-band.  phi = pi keeps its zero,
        # its own numerator carrying one more power of sin phi than its denominator.
        at_zero = 0.5 * np.pi * xp.sign(u * (r1 + r))
        at_half = xp.where(
            vertex.parameter_complement > 0.0,
            0.5 * np.pi * xp.sign(u * self.plane_offset),
            -xp.arctan(b1) * one,
        )

        def against_arctan(weighting):
            """Return ``integral sin 2a weighting(cos 2a) arctan beta3 da``.

            By parts again, but here the antiderivative of the weight does NOT
            vanish at the ends -- ``sin 2a`` integrates to a cosine -- so unlike the
            two arsinh terms this one leaves an explicit boundary contribution,
            evaluated from the arctangent's endpoint limits above.  The weight is
            given as a polynomial in ``cos 2a`` because that is what makes its
            antiderivative a polynomial too: degree two for the flux, degree zero
            for the field.

            The interior part is rational over ``G^2 B^2 D`` and separates onto the
            two denominators exactly, as the module docstring derives.  This is the
            term whose end values the geometry has to supply: its numerator's value
            at the near end is ``u (r1 - r)`` times the weight, of order the squared
            aspect ratio, and it multiplies the pole moment that grows as the root
            approaches.
            """
            primitive = [0.0] + [
                coefficient / (order + 1.0)
                for order, coefficient in enumerate(weighting)
            ]
            upper = sum(primitive)
            lower = sum(
                coefficient * (-1.0) ** order
                for order, coefficient in enumerate(primitive)
            )
            boundary = -0.5 * (lower * at_half - upper * at_zero)
            # the weight is the same fixed polynomial for every target, so it is
            # built once out of scalars rather than once per column
            weight = range_function([], 0.0, 0.0)
            for coefficient in reversed(primitive):
                weight = total(
                    product(weight, _VARIABLE),
                    range_function([], coefficient, coefficient),
                )

            plane_factor = None
            if self.stable_poles:
                active = (plane[0][0] != 0.0) & (plane[0][3] <= POLE_SWITCH)
                held_offset = xp.where(active, self.plane_offset, 0.1)
                _, _, plane_factor = _plane_pole_factor(
                    r, vertex.level_pair, held_offset, b1, 0, xp=xp, weighting=primitive
                )
            return boundary + (0.25 / a) * (
                2.0 * vertex.plain(product(weight, arctan_slope_over_radius))
                - r
                * self._across(
                    vertex,
                    product(weight, over_ring),
                    vertex.ring,
                    end_factors=(
                        -4.0 * self.plane_offset * weight[1],
                        4.0 * (r1 + r) * weight[2],
                    ),
                )
                - self._across(
                    vertex,
                    product(weight, over_plane),
                    plane,
                    end_factors=(
                        u * self.edge_slope_over_radius[1] * weight[1],
                        u * self.edge_slope_over_radius[2] * weight[2],
                    ),
                    pole_factor=plane_factor,
                )
            )

        if paired:
            paired_gamma = _paired_range(gamma)
            paired_arctan_slope_over_radius = _paired_range(arctan_slope_over_radius)
            paired_plane_derivative = paired_product(
                paired_gamma, self.paired_edge_slope
            )
            paired_over_ring = paired_product(
                _paired_range(arctan_numerator),
                _paired_range(_RING_SLOPE_OVER_RADIUS_SQUARED),
            )
            paired_over_plane = paired_product(
                _paired_range(arctan_numerator),
                self.paired_edge_slope_over_radius,
            )
            paired_variable = _paired_range(_VARIABLE)

            def against_second_arsinh_paired(build):
                zero = paired_wrap(0.0 * one)
                weight = paired_across_the_range(build()) + [zero] * 4
                mean = weight[0]
                core = paired_sine_squared_times(
                    [
                        paired_add(
                            paired_scale(weight[1], 0.5),
                            paired_scale(weight[3], 1.0 / 6.0),
                        ),
                        paired_scale(weight[2], 0.5),
                        paired_scale(weight[3], 1.0 / 3.0),
                    ]
                )
                return paired_add(
                    paired_add(
                        paired_multiply(mean, plane_residual),
                        paired_scale(
                            vertex.plain_paired(core),
                            2.0 * b1 * r / (a0 * a),
                        ),
                    ),
                    paired_scale(
                        vertex.across_paired(
                            paired_product(core, paired_plane_derivative), plane
                        ),
                        0.5 / (a0 * a),
                    ),
                )

            def against_arctan_paired(weighting):
                primitive = [0.0] + [
                    coefficient / (order + 1.0)
                    for order, coefficient in enumerate(weighting)
                ]
                upper = sum(primitive)
                lower = sum(
                    coefficient * (-1.0) ** order
                    for order, coefficient in enumerate(primitive)
                )
                boundary = -0.5 * (lower * at_half - upper * at_zero)
                weight = paired_range_function([], paired_wrap(0.0), paired_wrap(0.0))
                for coefficient in reversed(primitive):
                    weight = paired_total(
                        paired_product(weight, paired_variable),
                        paired_range_function(
                            [], paired_wrap(coefficient), paired_wrap(coefficient)
                        ),
                    )
                interior = paired_subtract(
                    paired_subtract(
                        paired_scale(
                            vertex.plain_paired(
                                paired_product(weight, paired_arctan_slope_over_radius)
                            ),
                            2.0,
                        ),
                        paired_scale(
                            vertex.across_paired(
                                paired_product(weight, paired_over_ring), vertex.ring
                            ),
                            r,
                        ),
                    ),
                    vertex.across_paired(
                        paired_product(weight, paired_over_plane), plane
                    ),
                )
                return paired_add(
                    paired_wrap(boundary), paired_scale(interior, 0.25 / a)
                )

            flux_second = against_second_arsinh_paired(
                lambda: paired_scaled(
                    paired_product(
                        vertex.paired_cosine,
                        paired_total(
                            self.paired_plane_squared,
                            paired_scaled(
                                paired_product(
                                    vertex.paired_cosine,
                                    self.paired_plane_radius,
                                ),
                                paired_wrap(2.0 * a02 * r),
                            ),
                        ),
                    ),
                    paired_wrap(0.5 / (a02 * a0)),
                )
            )
            flux_arctangent = against_arctan_paired([0.0 * one, 0.0 * one, one])
            flux = paired_subtract(
                paired_add(
                    paired_scale(
                        vertex.against_root_paired(
                            paired_product(vertex.paired_cosine, paired_gamma)
                        ),
                        2.0 * a / a02,
                    ),
                    paired_scale(flux_second, 4.0),
                ),
                paired_multiply(
                    paired_multiply(paired_wrap(4.0), paired_wrap(r * r)),
                    flux_arctangent,
                ),
            )

            radial_second = against_second_arsinh_paired(
                lambda: paired_scaled(
                    paired_product(
                        vertex.paired_cosine,
                        paired_total(
                            _paired_range(range_function([], r1 * one, r1 * one)),
                            paired_scaled(
                                vertex.paired_cosine,
                                paired_wrap(b1 * b1 * r),
                            ),
                        ),
                    ),
                    paired_wrap(-b1 / (a02 * a0)),
                )
            )
            radial = paired_add(
                paired_scale(
                    vertex.against_root_paired(vertex.paired_cosine), 4.0 * a / a02
                ),
                paired_scale(radial_second, 4.0),
            )

            vertical_second = against_second_arsinh_paired(
                lambda: paired_scaled(
                    paired_total(
                        _paired_range(
                            range_function([], b1 * b1 * r1 * one, b1 * b1 * r1 * one)
                        ),
                        paired_scaled(
                            vertex.paired_cosine,
                            paired_wrap(-(2.0 * a02 - 1.0) * r),
                        ),
                    ),
                    paired_wrap(1.0 / (a02 * a0)),
                )
            )
            vertical = paired_subtract(
                paired_subtract(
                    paired_scale(vertical_second, 4.0),
                    paired_scale(against_arctan_paired([one]), 4.0 * r),
                ),
                paired_scale(
                    paired_wrap(vertex.root_moments[0]),
                    (4.0 * b1 / a02) * a,
                ),
            )
            return flux, radial, vertical

        # the flux, eq 10b weighted by cos phi
        flux = (
            (2.0 * a / a02) * vertex.against_root(product(vertex.cosine, gamma))
            + 4.0
            * against_second_arsinh(
                lambda: scaled(
                    product(
                        vertex.cosine,
                        total(
                            self.plane_squared,
                            scaled(
                                product(vertex.cosine, self.plane_radius),
                                2.0 * a02 * r,
                            ),
                        ),
                    ),
                    0.5 / (a02 * a0),
                )
            )
            - 4.0 * r * r * against_arctan([0.0 * one, 0.0 * one, one])
        )

        # the radial field, eq 11b's first component
        radial = (4.0 * a / a02) * vertex.against_root(vertex.cosine) + 4.0 * (
            against_second_arsinh(
                lambda: scaled(
                    product(
                        vertex.cosine,
                        total(
                            range_function([], r1 * one, r1 * one),
                            scaled(vertex.cosine, b1 * b1 * r),
                        ),
                    ),
                    -b1 / (a02 * a0),
                )
            )
        )

        # the vertical field, eq 11b's third component.
        #
        # The D term is LINEAR in the edge slope.  Eq 11b prints it quadratic, which
        # agrees at slope zero and slope one and nowhere else, so a section of
        # rectangles and 45-degree edges hides it entirely.  Reducing the flux
        # antiderivative by eq 4b's own prescription -- cos phi dg/dr - (sin phi/r)
        # dg/dphi -- leaves a rational part whose B^2 denominator cancels through
        # r^2 sin^2 phi + Y^2/a0^2 = B^2/a0^2, and whose remainder collapses on
        # Gamma = a0^2 u + b1 Y and Gamma^2 + B^2 = a0^2 D^2 to exactly -b1 D/a0^2.
        vertical = (
            4.0
            * against_second_arsinh(
                lambda: scaled(
                    total(
                        range_function([], b1 * b1 * r1 * one, b1 * b1 * r1 * one),
                        scaled(vertex.cosine, -(2.0 * a02 - 1.0) * r),
                    ),
                    1.0 / (a02 * a0),
                )
            )
            - 4.0 * r * against_arctan([one])
            - (4.0 * b1 / a02) * a * vertex.root_moments[0]
        )
        return flux, radial, vertical

    def flux_line_moments(
        self,
        vertex: _Vertex,
        expansion_r: float,
        target_z_minus_expansion_z,
    ):
        """Return source-height primitives of three flux-weighted line rows.

        With ``Y = r1 - R cos(phi)`` and ``Gamma = a0^2 u + b1 Y``, the
        required elementary primitives are

        ``J_0 = asinh(Gamma/B) / a0``,
        ``J_1 = D/a0^2 - b1 Y asinh(Gamma/B)/a0^3``, and
        ``J_2 = D (Gamma/2 - 2 b1 Y)/a0^4
              + (b1^2 Y^2 - B^2/2) asinh(Gamma/B)/a0^5``.

        Contracting ``r' J_0 + b1 J_1`` and its two coordinate-weighted
        companions against ``cos(phi)`` leaves only the shared root moments and
        second graded ``arsinh`` residual.
        """
        xp = self.xp
        r = self.radius
        b1 = self.slope
        a = vertex.span
        a0 = self.axial_slope
        outer = vertex.cosine
        plane_squared = self.plane_squared
        gamma = range_function(
            [], vertex.level + b1 * vertex.offset, vertex.level + b1 * vertex.radius_sum
        )
        plane = vertex.split(plane_squared)
        plane_residual = self._second_residual(vertex)
        plane_derivative = product(gamma, self.edge_slope)

        def against_second_arsinh(weight):
            series = across_the_range(weight)
            primitive = _oscillatory_primitive(series)
            core = sine_squared_times(primitive)
            reduced = (
                series[0] * plane_residual
                + (2.0 * b1 * r / (a0 * a)) * vertex.plain(core)
                + (0.5 / (a0 * a))
                * self._across(vertex, product(core, plane_derivative), plane)
            )

            return xp.where(
                _edge_residual_band(self),
                self._second_residual(vertex, weight=weight),
                reduced,
            )

        weights = _flux_line_weights(
            self, vertex, expansion_r, target_z_minus_expansion_z
        )

        def full_turn(root_weight, arsinh_weight):
            return 4.0 * a * vertex.against_root(
                product(outer, root_weight), stable=True
            ) + 4.0 * against_second_arsinh(product(outer, arsinh_weight))

        return tuple(full_turn(root[0], residual[0]) for root, residual in weights)

    def flux_and_moment_terms(
        self,
        vertex: _Vertex,
        expansion_r: float,
        target_z_minus_expansion_z,
    ):
        """Return the endpoint integrals for ``(G_0, G_R, G_Z)``.

        At fixed toroidal angle let ``Q = D + C asinh(X/G)`` be the radial
        primitive of the flux surface integrand, with ``C = r cos(phi)``.  The
        vertical source moment needs ``integral u Q du``; the radial one first
        integrates ``(r' - R_c) r'/D`` in ``r'``.  Reducing those primitives gives
        only ``D``, ``D^3``, the existing two arsinh functions and the existing
        arctangent.  Their polynomial weights are one order deeper than the
        uniform row, so they contract against the same channel at one additional
        harmonic.
        """
        xp = self.xp
        one = vertex.one
        r = self.radius
        u = vertex.level
        b1 = self.slope
        a = vertex.span
        a0 = self.axial_slope
        a02 = self.squared_slope
        r1 = self.plane_radius_value
        outer = vertex.cosine
        source_cosine = scaled(outer, r)

        def constant(value):
            return range_function([], value * one, value * one)

        gamma = range_function([], u + b1 * vertex.offset, u + b1 * vertex.radius_sum)
        plane = vertex.split(self.plane_squared)
        plane_residual = self._second_residual(vertex)
        plane_derivative = product(gamma, self.edge_slope)
        arctan_numerator = range_function(
            [-4.0 * b1 * r * r], u * self.plane_offset, u * (r1 + r)
        )
        arctan_slope_over_radius = range_function(
            [], -2.0 * u + 4.0 * b1 * r, -2.0 * u - 4.0 * b1 * r
        )
        over_ring = product(arctan_numerator, _RING_SLOPE_OVER_RADIUS_SQUARED)
        over_plane = product(arctan_numerator, self.edge_slope_over_radius)

        def against_second_arsinh(weight):
            series = across_the_range(weight)
            primitive = _oscillatory_primitive(series)
            core = sine_squared_times(primitive)
            return (
                series[0] * plane_residual
                + (2.0 * b1 * r / (a0 * a)) * vertex.plain(core)
                + (0.5 / (a0 * a))
                * self._across(vertex, product(core, plane_derivative), plane)
            )

        at_zero = 0.5 * np.pi * xp.sign(u * (r1 + r))
        at_half = xp.where(
            vertex.parameter_complement > 0.0,
            0.5 * np.pi * xp.sign(u * self.plane_offset),
            -xp.arctan(b1) * one,
        )

        def against_arctan(weighting):
            primitive = [0.0] + [
                coefficient / (order + 1.0)
                for order, coefficient in enumerate(weighting)
            ]
            upper = sum(primitive)
            lower = sum(
                coefficient * (-1.0) ** order
                for order, coefficient in enumerate(primitive)
            )
            boundary = -0.5 * (lower * at_half - upper * at_zero)
            weight = range_function([], 0.0, 0.0)
            for coefficient in reversed(primitive):
                weight = total(
                    product(weight, _VARIABLE),
                    range_function([], coefficient, coefficient),
                )
            plane_factor = None
            if self.stable_poles:
                active = (plane[0][0] != 0.0) & (plane[0][3] <= POLE_SWITCH)
                held_offset = xp.where(active, self.plane_offset, 0.1)
                _, _, plane_factor = _plane_pole_factor(
                    r, vertex.level_pair, held_offset, b1, 0, xp=xp, weighting=primitive
                )
            return boundary + (0.25 / a) * (
                2.0 * vertex.plain(product(weight, arctan_slope_over_radius))
                - r
                * self._across(
                    vertex,
                    product(weight, over_ring),
                    vertex.ring,
                    end_factors=(
                        -4.0 * self.plane_offset * weight[1],
                        4.0 * (r1 + r) * weight[2],
                    ),
                )
                - self._across(
                    vertex,
                    product(weight, over_plane),
                    plane,
                    end_factors=(
                        u * self.edge_slope_over_radius[1] * weight[1],
                        u * self.edge_slope_over_radius[2] * weight[2],
                    ),
                    pole_factor=plane_factor,
                )
            )

        base_flux = (
            (2.0 * a / a02) * vertex.against_root(product(outer, gamma))
            + 4.0
            * against_second_arsinh(
                scaled(
                    product(
                        outer,
                        total(
                            self.plane_squared,
                            scaled(product(outer, self.plane_radius), 2.0 * a02 * r),
                        ),
                    ),
                    0.5 / (a02 * a0),
                )
            )
            - 4.0 * r * r * against_arctan([0.0 * one, 0.0 * one, one])
        )

        sine_squared = total(vertex.ring_squared, constant(-(u**2)))
        distance_squared = total(
            vertex.ring_squared, product(vertex.edge_radius, vertex.edge_radius)
        )

        vertical_root_weight = total(
            scaled(product(outer, distance_squared), 1.0 / (3.0 * a02)),
            scaled(
                product(outer, product(self.plane_radius, gamma)),
                -b1 / (2.0 * a02 * a02),
            ),
            scaled(
                product(outer, product(source_cosine, self.plane_radius)),
                1.0 / (2.0 * a02),
            ),
        )
        vertical_arsinh_weight = scaled(
            product(
                outer,
                product(
                    self.plane_squared,
                    total(
                        scaled(
                            self.plane_radius,
                            -b1 / (2.0 * a02 * a02 * a0),
                        ),
                        scaled(source_cosine, -b1 / (2.0 * a0**3)),
                    ),
                ),
            ),
            1.0,
        )
        vertical_moment = (
            target_z_minus_expansion_z * base_flux
            + 4.0 * a * vertex.against_root(vertical_root_weight)
            + 4.0 * against_second_arsinh(vertical_arsinh_weight)
        )

        radial_offset = total(
            scaled(self.plane_radius, 0.5),
            scaled(source_cosine, 2.0),
            constant(-expansion_r),
        )
        radial_root_weight = total(
            scaled(
                product(outer, product(radial_offset, gamma)),
                1.0 / (2.0 * a02),
            ),
            scaled(product(outer, distance_squared), b1 / (6.0 * a02)),
            scaled(
                product(outer, product(self.plane_radius, gamma)),
                -(3.0 * b1 * b1 + 1.0) / (12.0 * a02 * a02),
            ),
            scaled(
                product(outer, product(self.plane_radius, self.plane_radius)),
                b1 / (3.0 * a02 * a02),
            ),
            scaled(product(outer, sine_squared), b1 / (6.0 * a02)),
        )

        radial_arsinh_weight = total(
            scaled(
                product(outer, product(radial_offset, self.plane_squared)),
                1.0 / (2.0 * a0**3),
            ),
            scaled(
                product(
                    outer,
                    product(self.plane_radius, self.plane_squared),
                ),
                -(b1 * b1) / (4.0 * a02 * a02 * a0),
            ),
            scaled(
                product(
                    outer,
                    product(
                        total(
                            product(
                                source_cosine,
                                total(source_cosine, constant(-expansion_r)),
                            ),
                            scaled(sine_squared, -0.5),
                        ),
                        self.plane_radius,
                    ),
                ),
                1.0 / a0,
            ),
            scaled(
                product(
                    outer,
                    product(
                        self.plane_radius,
                        total(
                            scaled(
                                product(self.plane_radius, self.plane_radius),
                                b1 * b1,
                            ),
                            scaled(self.plane_squared, -0.5),
                        ),
                    ),
                ),
                -1.0 / (6.0 * a02 * a02 * a0),
            ),
            scaled(
                product(
                    outer,
                    product(self.plane_radius, sine_squared),
                ),
                -(b1 * b1) / (6.0 * a0**3) + 1.0 / (6.0 * a0),
            ),
        )
        radial_moment = (
            4.0 * a * vertex.against_root(radial_root_weight)
            + 4.0 * against_second_arsinh(radial_arsinh_weight)
            + 4.0
            * against_arctan(
                [
                    0.0 * one,
                    -(r**3) / 3.0,
                    r * r * expansion_r,
                    4.0 * r**3 / 3.0,
                ]
            )
        )
        return base_flux, radial_moment, vertical_moment


def _edge_terms(r, z, edge, which, nodes):
    """Return ``(W_psi, W_r, W_z)`` for one edge at one of its two limits.

    ``r`` must be positive.  ``psi`` and ``B_Z`` are even in ``r`` and ``B_R`` is
    odd, all three following from ``g(-r, phi) = g(r, pi - phi)``; the reduction's
    modulus and characteristics are defined for a positive radius only.

    The whole per-limit value, corner term included -- which is what the reduction
    is checked against edge by edge.  A section instead accumulates the corner term
    once per corner, where most of it cancels.
    """
    ra, za, rb, zb = edge
    corner_r, corner_z = (rb, zb) if which else (ra, za)
    vertex = _Vertex(r, z, corner_r, corner_z, nodes, residual=True)
    return tuple(
        term + corner
        for term, corner in zip(
            _Edge(r, z, edge, nodes).terms(vertex), vertex.arsinh_terms()
        )
    )


def _edge_flux(r, z, edge, which, nodes):
    """Return the flux integrand's full-turn angle integral for one edge limit."""
    return _edge_terms(r, z, edge, which, nodes)[0]


def _edge_field(r, z, edge, which, nodes):
    """Return the two field integrands' full-turn angle integrals for one limit."""
    return _edge_terms(r, z, edge, which, nodes)[1:]


_ARCSINH_DIFFERENCE_SWITCH = np.sqrt(np.finfo(np.float64).eps)


@_array_program
def _near_collinear_arsinh_difference(xp, along_a, along_b, gap, length, active):
    """Return ``asinh(along_b / gap) - asinh(along_a / gap)`` stably.

    The direct subtraction is well conditioned when the endpoints straddle the
    perpendicular projection.  On one side of the edge, sufficiently small
    ``gap`` makes both terms large and nearly equal.  There, rationalising
    ``sinh(asinh(b / gap) - asinh(a / gap))`` retains the edge length explicitly.
    The square-root machine-epsilon switch keeps the direct branch away from
    the cancellation regime while keeping the two forms within round-off at the
    boundary.
    """
    has_logarithm = active & (gap > 0.0)
    same_side = ((along_a > 0.0) & (along_b > 0.0)) | (
        (along_a < 0.0) & (along_b < 0.0)
    )
    near_collinear = (
        has_logarithm
        & same_side
        & (
            gap
            <= _ARCSINH_DIFFERENCE_SWITCH * xp.minimum(xp.abs(along_a), xp.abs(along_b))
        )
    )
    direct_gap = xp.where(near_collinear, 1.0, xp.where(has_logarithm, gap, 1.0))
    direct = xp.arcsinh(along_b / direct_gap) - xp.arcsinh(along_a / direct_gap)
    denominator = along_b * xp.hypot(along_a, gap) + along_a * xp.hypot(along_b, gap)
    held_denominator = xp.where(near_collinear, denominator, 1.0)
    stable = xp.arcsinh(length * (along_a + along_b) / held_denominator)
    return xp.where(has_logarithm, xp.where(near_collinear, stable, direct), 0.0)


def _near_collinear_arsinh_difference_tangent(
    xp, along_a, along_b, gap, length, active, d_along_a, d_along_b, d_gap, d_length
):
    """Differentiate the selected stable or direct logarithm branch."""
    primal = _near_collinear_arsinh_difference(
        xp, along_a, along_b, gap, length, active
    )
    has_logarithm = active & (gap > 0.0)
    same_side = ((along_a > 0.0) & (along_b > 0.0)) | (
        (along_a < 0.0) & (along_b < 0.0)
    )
    near_collinear = (
        has_logarithm
        & same_side
        & (
            gap
            <= _ARCSINH_DIFFERENCE_SWITCH * xp.minimum(xp.abs(along_a), xp.abs(along_b))
        )
    )
    direct_gap = xp.where(near_collinear, 1.0, xp.where(has_logarithm, gap, 1.0))
    d_direct_gap = xp.where(near_collinear | ~has_logarithm, 0.0, d_gap)
    direct_b = along_b / direct_gap
    direct_a = along_a / direct_gap
    d_direct_b = _quotient_tangent(along_b, d_along_b, direct_gap, d_direct_gap)
    d_direct_a = _quotient_tangent(along_a, d_along_a, direct_gap, d_direct_gap)
    d_direct = d_direct_b * lax.rsqrt(
        direct_b * direct_b + 1.0
    ) - d_direct_a * lax.rsqrt(direct_a * direct_a + 1.0)

    norm_a = xp.hypot(along_a, gap)
    norm_b = xp.hypot(along_b, gap)
    d_norm_a = d_along_a * (along_a / norm_a) + d_gap * (gap / norm_a)
    d_norm_b = d_along_b * (along_b / norm_b) + d_gap * (gap / norm_b)
    denominator = along_b * norm_a + along_a * norm_b
    d_denominator = _product_tangent(
        along_b, d_along_b, norm_a, d_norm_a
    ) + _product_tangent(along_a, d_along_a, norm_b, d_norm_b)
    held_denominator = xp.where(near_collinear, denominator, 1.0)
    d_held_denominator = xp.where(near_collinear, d_denominator, 0.0)
    sum_along = along_a + along_b
    numerator = length * sum_along
    d_numerator = _product_tangent(length, d_length, sum_along, d_along_a + d_along_b)
    stable_argument = numerator / held_denominator
    d_stable_argument = _quotient_tangent(
        numerator, d_numerator, held_denominator, d_held_denominator
    )
    d_stable = d_stable_argument * lax.rsqrt(stable_argument * stable_argument + 1.0)
    return primal, xp.where(
        has_logarithm, xp.where(near_collinear, d_stable, d_direct), 0.0
    )


def _axis_vertical_field(
    target_z: np.ndarray, vertices: np.ndarray, norm: float
) -> np.ndarray:
    """Return the finite symmetry-axis ``B_Z`` from a polygon boundary integral.

    A circular filament at ``(r', z')`` contributes
    ``mu0 r'^2 / (2 (r'^2 + (z-z')^2)^(3/2))`` on the axis.  Its section-area
    integral is the Green-theorem contour integral of
    ``(z-z') / hypot(r', z-z')`` with respect to ``r'``.  Each straight edge has
    the closed antiderivative below.  Exact collinearity with the axis makes its
    logarithmic coefficient zero, so the logarithm's inputs are held before
    evaluation in that case.
    """
    z = np.asarray(target_z, dtype=np.float64).ravel()
    section = np.asarray(vertices, dtype=np.float64)
    following = np.roll(section, -1, axis=0)
    contributions = []
    for (ra, za), (rb, zb) in zip(section, following, strict=True):
        dr = rb - ra
        if dr == 0.0:
            continue
        dz = zb - za
        length = np.hypot(dr, dz)
        length2 = length * length
        ua = z - za
        ub = z - zb
        distance_a = np.hypot(ra, ua)
        distance_b = np.hypot(rb, ub)
        along_a = (ra * dr - ua * dz) / length
        along_b = (rb * dr - ub * dz) / length
        perpendicular = ua + dz * along_a / length
        gap = np.abs(ra * (-dz) - ua * dr) / length
        logarithm = _near_collinear_arsinh_difference(
            np, along_a, along_b, gap, length, np.ones_like(gap, dtype=bool)
        )
        contributions.append(
            dr
            * (
                -dz / length2 * (distance_b - distance_a)
                + perpendicular / length * logarithm
            )
        )
    if not contributions:
        return np.zeros_like(z)
    # ``norm = -mu0 / signed_area`` for the packed contour orientation.
    return -0.5 * norm * np.sum(np.stack(contributions), axis=0)


def _packed_axis_vertical_field(xp, target_z, edge, present, norm):
    """Return the exact finite axis field for one packed section per pair lane."""
    target_z = xp.asarray(target_z)
    contributions = []
    for index in range(edge.shape[0]):
        raw_ra, raw_za, raw_rb, raw_zb = edge[index]
        raw_length = xp.hypot(raw_rb - raw_ra, raw_zb - raw_za)
        active = present[index] & (raw_length > 0.0)
        # Pads and zero-length rows contribute zero.  Give those lanes a benign
        # horizontal edge before every division and logarithm is evaluated;
        # vertical material edges stay live so their geometry tangents survive.
        ra = xp.where(active, raw_ra, xp.ones_like(target_z))
        za = xp.where(active, raw_za, target_z + 1.0)
        rb = xp.where(active, raw_rb, xp.full_like(target_z, 2.0))
        zb = xp.where(active, raw_zb, target_z + 1.0)
        dr = rb - ra
        dz = zb - za
        length = xp.hypot(dr, dz)
        length2 = length * length
        ua = target_z - za
        ub = target_z - zb
        distance_a = xp.hypot(ra, ua)
        distance_b = xp.hypot(rb, ub)
        along_a = (ra * dr - ua * dz) / length
        along_b = (rb * dr - ub * dz) / length
        perpendicular = ua + dz * along_a / length
        gap = xp.abs(-ra * dz - ua * dr) / length
        logarithm = _near_collinear_arsinh_difference(
            xp, along_a, along_b, gap, length, active
        )
        contribution = dr * (
            -dz / length2 * (distance_b - distance_a)
            + perpendicular / length * logarithm
        )
        contributions.append(xp.where(active, contribution, 0.0))
    return -0.5 * norm * xp.sum(xp.stack(contributions, axis=0), axis=0)


def polygon_analytic_greens(
    target_r: np.ndarray,
    target_z: np.ndarray,
    vertices: np.ndarray,
    *,
    nodes: int = _NODES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(psi, B_R, B_Z)`` per ampere at targets, all in closed form.

    Signature, sign conventions and units match
    :func:`nova.biot.polygon.polygon_greens`: psi in Wb/A, field in T/A, per
    ampere of total conductor current at uniform azimuthal current density.
    ``vertices`` is the ``(n, 2)`` array of section corners in either
    orientation; horizontal edges contribute nothing and are skipped.

    Unlike the shipped kernel this does not form the field by dividing a flux
    gradient by ``2 pi r``, so it stays finite on the axis, where ``B_R`` is zero
    by the parity of the reduction rather than by cancellation.

    Edge ``i`` runs from corner ``i`` to corner ``i + 1``, so each corner is a
    limit of two edges and its part of the reduction -- the moment stack, the ring
    split, the first residual -- is formed once for both.  A corner is released as
    soon as the later of its two edges has been evaluated, so the build holds three
    moment stacks rather than one per corner.
    """
    edges, weights, norm = pack_section(vertices)
    signed = np.asarray(target_r, dtype=np.float64)
    height = np.asarray(target_z, dtype=np.float64)
    shape = signed.shape
    r = np.abs(signed).ravel()
    z = np.broadcast_to(height, shape).ravel()
    axis = r == 0.0
    if np.any(axis):
        rows = [np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)]
        rows[2][axis] = _axis_vertical_field(z[axis], vertices, norm)
        off_axis = ~axis
        if np.any(off_axis):
            computed = polygon_analytic_greens(
                signed.ravel()[off_axis], z[off_axis], vertices, nodes=nodes
            )
            for row, values in zip(rows, computed, strict=True):
                row[off_axis] = values
        return tuple(row.reshape(shape) for row in rows)
    zero = np.zeros_like(r)
    flux = paired_wrap(zero)
    radial = paired_wrap(zero)
    vertical = paired_wrap(zero)
    sides = len(edges)
    live = weights != 0.0
    # The signed number of live edges leaving each corner: +1 for the edge that
    # starts there, -1 for the one that ends there, since a section sums each edge
    # as its lower limit less its upper.  Around an unbroken chain the two cancel
    # and the corner's own term is not formed at all; a dropped horizontal edge
    # leaves +/-1 at each of its two ends, which are the only corners where the
    # arsinh beta1 contribution survives.
    chain = live.astype(np.int64) - np.roll(live, 1).astype(np.int64)
    # the later of the two live edges that read each corner, which is what releases
    # its moment stack; corner 0 is read by the last edge and so held throughout
    last_read: dict[int, int] = {}
    for index in np.flatnonzero(live):
        last_read[int(index)] = int(index)
        last_read[int(index + 1) % sides] = int(index)
    corners: dict[int, _Vertex] = {}

    def corner_part(index: int, corner_r: float, corner_z: float) -> _Vertex:
        if index not in corners:
            corners[index] = _Vertex(
                r,
                z,
                corner_r,
                corner_z,
                nodes,
                residual=bool(chain[index]),
                paired=True,
            )
        return corners[index]

    for index in range(sides):
        if not live[index]:
            continue
        ra, za, rb, zb = edges[index]
        lower = corner_part(index, ra, za)
        upper = corner_part((index + 1) % sides, rb, zb)
        edge = _Edge(r, z, edges[index], nodes)
        # the antiderivative is of order the squared major radius where the flux is
        # not, so an edge's two limits are differenced against each other before
        # anything else is added to them
        high = edge.terms(upper, paired=True)
        low = edge.terms(lower, paired=True)
        flux = paired_add(flux, paired_subtract(low[0], high[0]))
        radial = paired_add(radial, paired_subtract(low[1], high[1]))
        vertical = paired_add(vertical, paired_subtract(low[2], high[2]))
        # this edge's own two corners, once each -- a one-sided section would name
        # the same one twice -- and each released if this was its later edge
        for corner in dict.fromkeys((index, (index + 1) % sides)):
            if last_read[corner] != index:
                continue
            if chain[corner]:
                one_flux, one_radial, one_vertical = corners[corner].arsinh_terms()
                flux = paired_add(flux, paired_wrap(chain[corner] * one_flux))
                radial = paired_add(radial, paired_wrap(chain[corner] * one_radial))
                vertical = paired_add(
                    vertical, paired_wrap(chain[corner] * one_vertical)
                )
            # nothing here holds the corner part by name, so dropping it from the
            # dictionary is what frees its moment stack
            del corners[corner]
    # the packed norm folds in the [0, pi] doubling the quarter range already has,
    # so psi keeps the 2 pi R of the total flux and the field does not
    return (
        (0.5 * norm * r * paired_value(flux)).reshape(shape),
        # B_R is ODD in r, which is what makes it exactly zero on the axis
        (norm / (4.0 * np.pi) * np.sign(signed).ravel() * paired_value(radial)).reshape(
            shape
        ),
        (norm / (4.0 * np.pi) * paired_value(vertical)).reshape(shape),
    )


def polygon_analytic_flux(
    target_r: np.ndarray,
    target_z: np.ndarray,
    vertices: np.ndarray,
    *,
    nodes: int = _NODES,
) -> np.ndarray:
    """Return psi [Wb/A] alone, for a caller that does not want the field."""
    return polygon_analytic_greens(target_r, target_z, vertices, nodes=nodes)[0]


def _section_centroid(vertices: np.ndarray) -> np.ndarray:
    """Return the polygon area centroid in a translation-conditioned frame."""
    section = np.asarray(vertices, dtype=np.float64)
    if section.ndim != 2 or section.shape[1] != 2 or len(section) < 3:
        raise ValueError("vertices must have shape (n, 2) with n at least three")
    origin = section[0]
    local = section - origin
    following = np.roll(local, -1, axis=0)
    cross = local[:, 0] * following[:, 1] - following[:, 0] * local[:, 1]
    signed_twice_area = cross.sum()
    if not np.isfinite(signed_twice_area) or signed_twice_area == 0.0:
        raise ValueError("polygon section must have positive finite area")
    return origin + np.sum((local + following) * cross[:, None], axis=0) / (
        3.0 * signed_twice_area
    )


def _horizontal_reflection(vertices: np.ndarray) -> tuple[float, np.ndarray] | None:
    """Return a round-off-close horizontal reflection of a polygon, if present."""
    section = np.asarray(vertices, dtype=np.float64)
    axis = 0.5 * (np.max(section[:, 1]) + np.min(section[:, 1]))
    scale = max(float(np.ptp(section[:, 0])), float(np.ptp(section[:, 1])), 1.0)
    tolerance = 32.0 * np.finfo(np.float64).eps * scale
    indices = np.arange(len(section))
    for offset in range(len(section)):
        partner = (offset - indices) % len(section)
        radial_error = np.max(np.abs(section[:, 0] - section[partner, 0]))
        vertical_error = np.max(
            np.abs(section[:, 1] + section[partner, 1] - 2.0 * axis)
        )
        if max(radial_error, vertical_error) <= tolerance:
            return axis, partner
    return None


def _condition_vertical_contour_sum(
    vertices: np.ndarray,
    centre_z: float,
    target_z: np.ndarray,
    live: np.ndarray,
    flux_terms: list[np.ndarray],
    vertical_terms: list[np.ndarray],
    unconditioned: np.ndarray,
) -> np.ndarray:
    """Pair reflection-related edge terms on the symmetry plane.

    For a mirror pair, the source-coordinate part odd about the reflection axis
    cancels algebraically.  Its vertical central moment is therefore the pair's
    uniform term times the offset between that axis and the area centroid.  This
    uses contour geometry alone; it never inspects or thresholds the accumulated
    value.
    """
    reflection = _horizontal_reflection(vertices)
    if reflection is None or not np.all(live):
        return unconditioned
    axis, vertex_partner = reflection
    on_axis = target_z == axis
    if not np.any(on_axis):
        return unconditioned

    conditioned = np.zeros_like(unconditioned)
    consumed = np.zeros(len(vertices), dtype=bool)
    for index in range(len(vertices)):
        if consumed[index]:
            continue
        partner = int(vertex_partner[(index + 1) % len(vertices)])
        consumed[index] = True
        consumed[partner] = True
        pair_flux = flux_terms[index]
        pair_vertical = vertical_terms[index]
        if partner != index:
            pair_flux = pair_flux + flux_terms[partner]
            pair_vertical = pair_vertical + vertical_terms[partner]
        pair_vertical = np.where(on_axis, (axis - centre_z) * pair_flux, pair_vertical)
        conditioned = conditioned + pair_vertical
    return np.where(on_axis, conditioned, unconditioned)


@lru_cache(maxsize=4)
def _flux_area_rule(near: bool):
    """Tensor rule with polynomial grading of the logarithmic endpoint."""
    from numpy.polynomial.legendre import leggauss

    q, w = leggauss(64 if near else 12)
    q, w = (q + 1.0) / 2.0, w / 2.0
    if near:
        angular, angular_weight = leggauss(128)
        return (
            q**4,
            4.0 * w * q**7,
            (angular + 1.0) / 2.0,
            angular_weight / 2.0,
        )
    return q, w * q, q, w


def _flux_area_integral(
    xp, radius, height, edge, present, norm, centre, expansion, near, origin_mask=None
):
    """Integrate local first moments over the signed fan of authored edges.

    Near an edge the filament logarithm forms a narrow angular peak at the
    closest point on that edge. Its width is the perpendicular distance divided
    by edge length. A sinh change of variable concentrates angular nodes there
    while retaining the full signed triangle and its source-coordinate moments.
    """
    from nova.biot.completeelliptic import complete_kind
    from nova.biot.greens import (
        _ELLIPTIC_CONDITIONED_LIMIT,
        _FIRST_MINUS_SECOND_HORNER,
        _horner_polynomial,
    )

    u, wu, v, wv = (xp.asarray(x) for x in _flux_area_rule(near))
    u, v = u[:, None, None], v[None, :, None]
    origin_mask = near if origin_mask is None else origin_mask
    origin_r = xp.where(origin_mask, radius, centre[0])
    origin_z = xp.where(origin_mask, height, centre[1])
    displacement_r = origin_r - expansion[0]
    displacement_z = origin_z - expansion[1]

    def one_edge(index, result):
        ar = edge[index, 0] - origin_r
        az = edge[index, 1] - origin_z
        br = edge[index, 2] - origin_r
        bz = edge[index, 3] - origin_z
        determinant = xp.where(present[index], ar * bz - az * br, 0.0)
        active = determinant != 0.0
        if near:
            delta_r, delta_z = br - ar, bz - az
            length_squared = delta_r**2 + delta_z**2
            held_length = xp.where(length_squared > 0.0, length_squared, 1.0)
            peak = -(ar * delta_r + az * delta_z) / held_length
            width = xp.maximum(xp.abs(determinant) / held_length, 1e-15)
            lower = xp.arcsinh(-peak / width)
            span_angle = xp.arcsinh((1.0 - peak) / width) - lower
            angle = lower[None, None, :] + span_angle[None, None, :] * v
            edge_coordinate = peak[None, None, :] + width[None, None, :] * xp.sinh(
                angle
            )
            angular_weight = (
                wv[None, :, None]
                * span_angle[None, None, :]
                * width[None, None, :]
                * xp.cosh(angle)
            )
        else:
            edge_coordinate = v
            angular_weight = wv[None, :, None]
        quadrature = wu[:, None, None] * angular_weight
        dr = u * ((1.0 - edge_coordinate) * ar + edge_coordinate * br)
        dz = u * ((1.0 - edge_coordinate) * az + edge_coordinate * bz)
        source_r = origin_r + dr
        vertical = origin_z - height + dz
        gap = (origin_r - radius + dr) ** 2 + vertical**2
        span = (radius + source_r) ** 2 + vertical**2
        complement = xp.where(active, gap / span, 0.5)
        parameter = xp.where(active, 4.0 * radius * source_r / span, 0.5)
        if xp is np:
            from scipy.special import ellipkm1, ellipe

            first, second = ellipkm1(complement), ellipe(1.0 - complement)
        else:
            first, second = complete_kind(complement, xp=xp)
        # The flux combination needs only K-E after the Landen step. Avoid
        # forming the two field combinations and their unused tangent graphs.
        conditioned = parameter <= _ELLIPTIC_CONDITIONED_LIMIT
        held_parameter = xp.where(conditioned, parameter, 0.0)
        held_complement = xp.where(conditioned, complement, 1.0)
        ratio = held_parameter / (1.0 + xp.sqrt(held_complement)) ** 2
        transformed = ratio * ratio
        difference = (
            0.5
            * np.pi
            * transformed
            * _horner_polynomial(xp, transformed, _FIRST_MINUS_SECOND_HORNER)
        )
        flux = xp.where(
            conditioned,
            2.0 * difference / (1.0 + ratio),
            0.5
            * (1.0 + xp.where(conditioned, 1.0, complement))
            * xp.where(conditioned, 1.0, first)
            - xp.where(conditioned, 1.0, second),
        )
        # norm contains minus the orientation and mu0 divided by section area.
        weighted = -norm * determinant * quadrature * xp.sqrt(span) * flux
        return result + xp.stack(
            (
                xp.sum(weighted, axis=(0, 1)),
                xp.sum(weighted * (displacement_r + dr), axis=(0, 1)),
                xp.sum(weighted * (displacement_z + dz), axis=(0, 1)),
            )
        )

    result = xp.zeros((3, radius.size), dtype=radius.dtype)
    if xp is np:
        for index in range(edge.shape[0]):
            result = one_edge(index, result)
        return result
    return lax.fori_loop(0, edge.shape[0], one_edge, result)


def _conditioned_flux_moments(
    xp, signed, height, edge, weight, norm, centre, expansion
):
    """Area means of flux, (R-Rc) flux and (Z-Zc) flux about the requested centre.

    Each signed triangle uses local coordinates before weighting and sums its
    integral before the next edge. Nearby targets are the fan origin, keeping
    the filament distance as a local displacement even when it is below one
    ulp of a machine coordinate. The angular rule follows the logarithmic peak
    at each edge's closest point. Distant targets use the area centroid as fan
    origin. The two rules integrate the same authored material and moments.
    """
    shape = signed.shape
    radius = xp.abs(signed).reshape(-1)
    height = height.reshape(-1)
    edge = xp.broadcast_to(edge, (edge.shape[0], 4) + shape).reshape(
        (edge.shape[0], 4, -1)
    )
    weight = xp.broadcast_to(weight, (weight.shape[0],) + shape).reshape(
        (weight.shape[0], -1)
    )
    norm = xp.broadcast_to(norm, shape).reshape(-1)
    centre = xp.broadcast_to(centre, (2,) + shape).reshape((2, -1))
    expansion = xp.broadcast_to(expansion, (2,) + shape).reshape((2, -1))
    present = ~xp.signbit(weight)
    distance = (radius - centre[0]) ** 2 + (height - centre[1]) ** 2
    extent = xp.max(
        xp.where(
            present, (edge[:, 0] - centre[0]) ** 2 + (edge[:, 1] - centre[1]) ** 2, 0.0
        ),
        axis=0,
    )
    near = distance < 16.0 * extent
    held_radius = xp.where(radius == 0.0, 1.0, radius)
    if xp is np:
        result = np.empty((3, radius.size))
        for selected in (False, True):
            mask = near == selected
            if np.any(mask):
                result[:, mask] = _flux_area_integral(
                    np,
                    held_radius[mask],
                    height[mask],
                    edge[..., mask],
                    present[:, mask],
                    norm[mask],
                    centre[:, mask],
                    expansion[:, mask],
                    selected,
                )
    else:
        # Bounded pair chunks keep the graded rule's working set independent of
        # tiles. The rule is chosen per pair on the CPU path above, so the pairs
        # are partitioned by that choice before chunking: a chunk holds one rule
        # only, and the cheap rule reaches the pairs it belongs to. A chunk that
        # mixed the two would have to run the graded rule for all its members to
        # keep one shape, which puts every chunk that holds a single nearby pair
        # on the graded rule and leaves the far pairs paying it.
        width = min(128, radius.size)
        count = (radius.size + width - 1) // width
        settled = xp.argsort(~near, stable=True)
        index = xp.take(
            settled, xp.minimum(xp.arange(count * width), radius.size - 1)
        ).reshape(count, width)

        def chunk(indices):
            args = (
                held_radius[indices],
                height[indices],
                edge[..., indices],
                present[:, indices],
                norm[indices],
                centre[:, indices],
                expansion[:, indices],
            )
            return lax.cond(
                xp.any(near[indices]),
                lambda operands: _flux_area_integral(
                    xp, *operands, True, near[indices]
                ),
                lambda operands: _flux_area_integral(xp, *operands, False),
                args,
            )

        settled_result = xp.moveaxis(lax.map(chunk, index), 1, 0).reshape(3, -1)[
            :, : radius.size
        ]
        result = xp.zeros_like(settled_result).at[:, settled].set(settled_result)
    result = xp.where(radius[None] == 0.0, 0.0, result)
    return tuple(result[i].reshape(shape) for i in range(3))


def polygon_analytic_flux_moments(
    target_r: np.ndarray,
    target_z: np.ndarray,
    vertices: np.ndarray,
    *,
    expansion_point: np.ndarray | tuple[float, float] | None = None,
    nodes: int = _NODES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the exact fixed-section flux blocks ``(G_0, G_R, G_Z)``.

    The companions are the area means of ``(R - R_c) K_psi`` and
    ``(Z - Z_c) K_psi`` in m Wb/A, where the default reference point is the
    polygon's area centroid. Signed triangle integrals accumulate source-local
    offsets times the filament flux directly: no large corner antiderivatives
    or raw coordinate moments are subtracted. A fourth-power Duffy coordinate
    grades the logarithmic filament singularity when the target is nearby.
    Changing the requested centre subtracts only its represented displacement
    from each local source coordinate, before multiplication and accumulation.
    """
    area_centroid = _section_centroid(vertices)
    requested = (
        area_centroid if expansion_point is None else np.asarray(expansion_point)
    )
    if requested.shape != (2,) or not np.all(np.isfinite(requested)):
        raise ValueError("expansion_point must be a finite (R, Z) pair")
    edge, weight, norm = pack_section(vertices)
    signed = np.asarray(target_r, dtype=np.float64)
    height = np.broadcast_to(np.asarray(target_z, dtype=np.float64), signed.shape)
    count = signed.size
    values = _conditioned_flux_moments(
        np,
        signed.ravel(),
        height.ravel(),
        np.broadcast_to(edge[:, :, None], (*edge.shape, count)),
        np.broadcast_to(weight[:, None], (len(weight), count)),
        np.full(count, norm),
        np.broadcast_to(area_centroid[:, None], (2, count)),
        np.broadcast_to(requested[:, None], (2, count)),
    )
    return tuple(value.reshape(signed.shape) for value in values)


def _one_flux_moment_source(arguments):
    """Evaluate one independent source lane for a process batch."""
    target_r, target_z, section, expansion_point, nodes = arguments
    return polygon_analytic_flux_moments(
        target_r,
        target_z,
        section,
        expansion_point=expansion_point,
        nodes=nodes,
    )


def _available_cpu_count() -> int:
    """Return the CPUs granted to this process, including scheduler limits."""
    scheduler_count = os.environ.get("SLURM_CPUS_PER_TASK")
    if scheduler_count is not None:
        return max(1, int(scheduler_count))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


@contextmanager
def polygon_analytic_flux_moment_executor(
    workers: int | None = None,
) -> Iterator[ProcessPoolExecutor]:
    """Yield one reusable process batch sized to the granted CPU set."""
    worker_count = (
        min(_available_cpu_count(), _MAX_FLUX_MOMENT_WORKERS)
        if workers is None
        else workers
    )
    if worker_count < 1:
        raise ValueError("workers must be positive")
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=get_context("spawn"),
    ) as executor:
        yield executor


def polygon_analytic_flux_moments_batched(
    target_r: np.ndarray,
    target_z: np.ndarray,
    sections: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    expansion_points: np.ndarray | None = None,
    workers: int | None = None,
    executor: Executor | None = None,
    nodes: int = _NODES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact flux-moment blocks for many polygon sections.

    The final axis indexes ``sections``.  Independent source lanes run across the
    CPUs granted to the process, and each lane calls
    :func:`polygon_analytic_flux_moments` unchanged.  This preserves the scalar
    kernel's exact edge order, conditioning branches, and binary64 reductions.
    """
    section_list = [np.asarray(section, dtype=np.float64) for section in sections]
    if not section_list:
        raise ValueError("at least one polygon section is required")
    centroids = np.stack([_section_centroid(section) for section in section_list])
    requested = (
        centroids
        if expansion_points is None
        else np.asarray(expansion_points, dtype=np.float64)
    )
    if requested.shape != (len(section_list), 2) or not np.all(np.isfinite(requested)):
        raise ValueError(
            "expansion_points must contain one finite (R, Z) pair per section"
        )
    arguments = [
        (target_r, target_z, section, centre, nodes)
        for section, centre in zip(section_list, requested, strict=True)
    ]
    if executor is not None:
        if workers is not None:
            raise ValueError("workers cannot be combined with an executor")
        values = list(executor.map(_one_flux_moment_source, arguments, chunksize=1))
        return tuple(np.stack(row, axis=-1) for row in zip(*values, strict=True))

    worker_count = min(
        len(section_list),
        min(_available_cpu_count(), _MAX_FLUX_MOMENT_WORKERS)
        if workers is None
        else workers,
    )
    if worker_count < 1:
        raise ValueError("workers must be positive")
    if worker_count == 1:
        values = map(_one_flux_moment_source, arguments)
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=get_context("spawn"),
        ) as pool:
            values = list(pool.map(_one_flux_moment_source, arguments, chunksize=1))
    return tuple(np.stack(row, axis=-1) for row in zip(*values, strict=True))


@lru_cache(maxsize=8)
def _central_field_moments_direct(
    target_r: tuple[float, ...],
    target_z: tuple[float, ...],
    vertices: tuple[tuple[float, float], ...],
    nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build central field triplets from direct source-coordinate primitives.

    For a filament flux ``q``, translation and length homogeneity give

    ``2 pi R B_R = partial q / partial Z'`` and
    ``2 pi R^2 B_Z = 3 q - div'[q (R', Z' - Z)]``.

    Integrating those identities against a linear source weight moves every
    derivative onto the polygon boundary.  Along an oriented slanted edge,
    ``n_Z ds = -b1 du`` and
    ``(R', Z' - Z) dot n ds = r1 du``; the dropped horizontal edges reduce to
    the corner primitives accumulated by ``chain``.  The remaining area terms
    are exactly the three central flux rows assembled in the same pass.
    """
    section = np.asarray(vertices, dtype=np.float64)
    centre = _section_centroid(section)
    edges, weights, norm = pack_section(section)
    signed = np.asarray(target_r, dtype=np.float64)
    r = np.abs(signed)
    z = np.asarray(target_z, dtype=np.float64)
    target_z_minus_centre = z - centre[1]
    sides = len(edges)
    live = weights != 0.0
    chain = live.astype(np.int64) - np.roll(live, 1).astype(np.int64)

    flux = np.zeros_like(r)
    flux_radial = np.zeros_like(r)
    flux_vertical = np.zeros_like(r)
    field_radial = np.zeros_like(r)
    field_vertical = np.zeros_like(r)
    boundary_vertical = np.zeros((3, len(r)), dtype=np.float64)
    boundary_radial = np.zeros((3, len(r)), dtype=np.float64)
    flux_terms = [np.zeros_like(r) for _ in range(sides)]
    vertical_terms = [np.zeros_like(r) for _ in range(sides)]

    last_read: dict[int, int] = {}
    for index in np.flatnonzero(live):
        last_read[int(index)] = int(index)
        last_read[int(index + 1) % sides] = int(index)
    corners: dict[int, _Vertex] = {}

    def corner_part(index: int, corner_r: float, corner_z: float) -> _Vertex:
        if index not in corners:
            corners[index] = _Vertex(
                r, z, corner_r, corner_z, nodes, residual=bool(chain[index])
            )
        return corners[index]

    for index in range(sides):
        if not live[index]:
            continue
        ra, za, rb, zb = edges[index]
        lower = corner_part(index, ra, za)
        upper = corner_part((index + 1) % sides, rb, zb)
        edge = _Edge(r, z, edges[index], nodes)

        high_field = edge.terms(upper)
        low_field = edge.terms(lower)
        field_radial = field_radial - (high_field[1] - low_field[1])
        field_vertical = field_vertical - (high_field[2] - low_field[2])

        high_flux = edge.flux_and_moment_terms(upper, centre[0], target_z_minus_centre)
        low_flux = edge.flux_and_moment_terms(lower, centre[0], target_z_minus_centre)
        flux_terms[index] = low_flux[0] - high_flux[0]
        vertical_terms[index] = low_flux[2] - high_flux[2]
        flux = flux + flux_terms[index]
        flux_radial = flux_radial + low_flux[1] - high_flux[1]
        flux_vertical = flux_vertical + vertical_terms[index]

        high_line = edge.flux_line_moments(upper, centre[0], target_z_minus_centre)
        low_line = edge.flux_line_moments(lower, centre[0], target_z_minus_centre)
        line = np.stack(high_line) - np.stack(low_line)
        boundary_vertical = boundary_vertical - edge.slope * line
        boundary_radial = boundary_radial + edge.plane_radius_value * line

        for corner in dict.fromkeys((index, (index + 1) % sides)):
            if last_read[corner] != index:
                continue
            if chain[corner]:
                vertex = corners[corner]
                one_flux, one_field_radial, one_field_vertical = vertex.arsinh_terms()
                field_radial = field_radial + chain[corner] * one_field_radial
                field_vertical = field_vertical + chain[corner] * one_field_vertical
                one_radial, one_vertical = vertex.flux_moment_residuals(
                    centre[0], target_z_minus_centre
                )
                flux = flux + chain[corner] * one_flux
                flux_radial = flux_radial + chain[corner] * one_radial
                flux_vertical = flux_vertical + chain[corner] * one_vertical
                horizontal = np.stack(
                    vertex.horizontal_flux_line_moments(
                        centre[0], target_z_minus_centre
                    )
                )
                boundary_vertical = boundary_vertical - chain[corner] * horizontal
                boundary_radial = (
                    boundary_radial - vertex.level * chain[corner] * horizontal
                )
            del corners[corner]

    flux_vertical = _condition_vertical_contour_sum(
        section,
        centre[1],
        z,
        live,
        flux_terms,
        vertical_terms,
        flux_vertical,
    )
    scale = 0.5 * norm * r
    uniform_flux = scale * flux
    radial_flux = scale * flux_radial
    vertical_flux = scale * flux_vertical
    sign = np.sign(signed)
    uniform_radial = norm / (4.0 * np.pi) * sign * field_radial
    uniform_vertical = norm / (4.0 * np.pi) * field_vertical

    radial_moment = -norm / (4.0 * np.pi) * sign * boundary_vertical[1]
    vertical_moment = (
        sign * (-scale * boundary_vertical[2] - uniform_flux) / (2.0 * np.pi * r)
    )
    vertical_radial_moment = (
        4.0 * radial_flux + centre[0] * uniform_flux + scale * boundary_radial[1]
    ) / (2.0 * np.pi * r * r)
    vertical_vertical_moment = (
        4.0 * vertical_flux
        - target_z_minus_centre * uniform_flux
        + scale * boundary_radial[2]
    ) / (2.0 * np.pi * r * r)

    radial = np.column_stack((uniform_radial, radial_moment, vertical_moment))
    vertical = np.column_stack(
        (uniform_vertical, vertical_radial_moment, vertical_vertical_moment)
    )
    reflection = _horizontal_reflection(section)
    if reflection is not None:
        reflection_axis, _ = reflection
        on_plane = z == reflection_axis
        radial[on_plane, 0] = 0.0
        radial[on_plane, 1] = 0.0
        vertical[on_plane, 2] = (reflection_axis - centre[1]) * vertical[on_plane, 0]
    radial.setflags(write=False)
    vertical.setflags(write=False)
    return radial, vertical


def polygon_analytic_field_moments(
    target_r: np.ndarray,
    target_z: np.ndarray,
    vertices: np.ndarray,
    *,
    expansion_point: np.ndarray | tuple[float, float] | None = None,
    nodes: int = _NODES,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return exact ``(G_0, G_R, G_Z)`` blocks for ``B_R`` and ``B_Z``.

    Direct source-coordinate antiderivatives carry the two weighted field rows
    through the same ninth-order Part V harmonic, pole and graded-residual channel
    as the flux rows.  Central companions are cached once about the polygon area
    centroid, then translated algebraically.
    """
    area_centroid = _section_centroid(vertices)
    requested_centre = (
        area_centroid
        if expansion_point is None
        else np.asarray(expansion_point, dtype=np.float64)
    )
    if requested_centre.shape != (2,) or not np.all(np.isfinite(requested_centre)):
        raise ValueError("expansion_point must be a finite (R, Z) pair")

    signed = np.asarray(target_r, dtype=np.float64)
    height = np.asarray(target_z, dtype=np.float64)
    shape = signed.shape
    z = np.broadcast_to(height, shape).ravel()
    signed_flat = signed.ravel()
    if np.any(signed_flat == 0.0):
        raise ValueError("field moment blocks require nonzero target radius")
    radial_central, vertical_central = _central_field_moments_direct(
        tuple(float(value) for value in signed_flat),
        tuple(float(value) for value in z),
        tuple(tuple(float(value) for value in vertex) for vertex in vertices),
        nodes,
    )

    displacement = requested_centre - area_centroid
    radial = (
        radial_central[:, 0],
        radial_central[:, 1] - displacement[0] * radial_central[:, 0],
        radial_central[:, 2] - displacement[1] * radial_central[:, 0],
    )
    vertical = (
        vertical_central[:, 0],
        vertical_central[:, 1] - displacement[0] * vertical_central[:, 0],
        vertical_central[:, 2] - displacement[1] * vertical_central[:, 0],
    )
    return tuple(row.reshape(shape) for row in radial), tuple(
        row.reshape(shape) for row in vertical
    )


def packed_analytic_greens(
    xp,
    target_r,
    target_z,
    edge,
    weight,
    norm,
    *,
    nodes: int = _NODES,
):
    """Return ``(psi, B_R, B_Z)`` per pair from the PACKED section form, unbranched.

    The same reduction as :func:`polygon_analytic_greens`, driven over the packed
    arrays :func:`nova.biot.polygon.pack_section` and
    :func:`~nova.biot.polygon.pad_batch` produce -- ``edge`` ``(E, 4, ...)``,
    ``weight`` ``(E, ...)`` and ``norm`` ``(...)``.  A dropped horizontal edge
    carries positive zero and a batch pad negative zero.  Both are arithmetic
    zeros, while the sign bit closes each heterogeneous contour at its own last
    row.  Every trailing axis broadcasts, so ONE call evaluates a whole tile of
    pairs, each pair against its own section.

    Written this way because nothing in it inspects a value.  Three things the host
    driver does with Python control flow are arithmetic here instead:

    * a dead edge is held at finite target-relative geometry BEFORE its slope or
      corner reductions are formed, then multiplied by its zero weight, so the loop
      over edges runs to a STATIC bound without evaluating a masked singularity;
    * real horizontal edges retain their endpoints, while pad corners are held at
      the same benign geometry.  The sign-bit topology makes the last real row wrap
      to row zero independently for every pair;
    * the ``arsinh beta1`` term is still accumulated ONCE per corner against the
      signed number of live edges meeting there, so it still cancels EXACTLY around
      an unbroken chain rather than to round-off.

    What that costs, and it is the whole difference between the two paths: every
    corner's pole families and first residual are formed whether the geometry needs
    them or not, because deciding needs a value.  The arithmetic is otherwise
    identical and the two agree to round-off.
    """
    signed = xp.asarray(target_r)
    radius = xp.abs(signed)
    height = xp.asarray(target_z) + xp.zeros_like(signed)
    sides = edge.shape[0]
    live, present, chain, _ = _packed_topology(xp, weight)
    axis = radius == 0.0
    evaluation_radius = xp.where(axis, xp.ones_like(radius), radius)

    def corner(index: int):
        """Return one topology-correct corner with unused pad lanes held finite."""
        present_here = present[index]
        wrap = (~present_here) & live[index - 1]
        corner_r = xp.where(present_here, edge[index][0], edge[0][0])
        corner_z = xp.where(present_here, edge[index][1], edge[0][1])
        active = present_here | wrap
        return (
            xp.where(active, corner_r, evaluation_radius + 1.0),
            xp.where(active, corner_z, height + 1.0),
        )

    lower_r, lower_z = (
        xp.stack([corner(index)[axis] for index in range(sides)], axis=0)
        for axis in range(2)
    )
    corner_r = xp.stack((lower_r, xp.roll(lower_r, -1, axis=0)), axis=0)
    corner_z = xp.stack((lower_z, xp.roll(lower_z, -1, axis=0)), axis=0)
    held = [
        _held_edge(xp, edge[index], live[index], evaluation_radius, height)
        for index in range(sides)
    ]
    held_edge = tuple(
        xp.stack([one_edge[coordinate] for one_edge in held], axis=0)
        for coordinate in range(4)
    )
    endpoint_shape = (2, sides) + evaluation_radius.shape

    def endpoint_lanes(values):
        repeated = xp.stack((values, values), axis=0)
        return xp.broadcast_to(repeated, endpoint_shape).reshape(-1)

    lane_radius = xp.broadcast_to(evaluation_radius, endpoint_shape).reshape(-1)
    lane_height = xp.broadcast_to(height, endpoint_shape).reshape(-1)
    vertex = _Vertex(
        lane_radius,
        lane_height,
        corner_r.reshape(-1),
        corner_z.reshape(-1),
        nodes,
        residual=True,
        paired=True,
        xp=xp,
    )
    part = _Edge(
        lane_radius,
        lane_height,
        tuple(endpoint_lanes(coordinate) for coordinate in held_edge),
        nodes,
        xp=xp,
    )
    terms = tuple(
        tuple(value.reshape(endpoint_shape) for value in pair)
        for pair in part.terms(vertex, paired=True)
    )
    residual = tuple(value.reshape(endpoint_shape) for value in vertex.arsinh_terms())

    def ordered_edge_sum(values):
        """Match the host contour order without discarding paired residues."""
        total = paired_wrap(xp.zeros_like(values[0][0]))
        for index in range(sides):
            total = paired_add(total, (values[0][index], values[1][index]))
        return total

    rows = []
    for edge_term, corner_term in zip(terms, residual, strict=True):
        # the antiderivative is of order the squared major radius where the flux is
        # not, so each edge's two limits are differenced before the edge axis is
        # reduced.  Only the lower copy owns the corner residual; the two contour
        # passes retain the scalar host's accumulation order.
        edge_total = paired_scale(
            paired_subtract(
                (edge_term[0][0], edge_term[1][0]),
                (edge_term[0][1], edge_term[1][1]),
            ),
            weight,
        )
        corner_total = (chain * corner_term[0], xp.zeros_like(corner_term[0]))
        rows.append(
            paired_value(
                paired_add(ordered_edge_sum(edge_total), ordered_edge_sum(corner_total))
            )
        )
    flux, radial, vertical = rows
    axis_vertical = _packed_axis_vertical_field(xp, height, edge, present, norm)
    return (
        xp.where(axis, 0.0, 0.5 * norm * radius * flux),
        # B_R is ODD in r, which is what makes it exactly zero on the axis
        xp.where(
            axis,
            0.0,
            norm / (4.0 * np.pi) * xp.sign(signed) * radial,
        ),
        xp.where(axis, axis_vertical, norm / (4.0 * np.pi) * vertical),
    )


def _field_line_integral(
    vertex,
    coefficients,
    coordinate,
    squared,
    linear,
    constant,
    gamma,
    split,
    against_arsinh,
):
    """Integrate a cubic source polynomial over the filament distance cubed.

    Write ``D² = A t² + 2 C t + E`` and ``Gamma = A t + C``.
    The elementary primitives are ``Gamma/(B² D)``, ``-1/(A D)``
    and ``asinh(Gamma/B)/sqrt(A)``, where ``B² = A E - C²``.
    Eliminating the quadratic and cubic powers leaves one existing pole
    contraction, one plain contraction and one weighted arsinh contraction.
    """
    zero = range_function([], 0.0 * vertex.one, 0.0 * vertex.one)
    p = list(coefficients) + [zero] * (4 - len(coefficients))
    quadratic = total(p[2], scaled(product(linear, p[3]), -3.0 / squared))
    first = total(
        p[1],
        scaled(product(constant, p[3]), -2.0 / squared),
        scaled(product(linear, quadratic), -2.0 / squared),
    )
    pole = total(
        p[0],
        scaled(product(constant, quadratic), -1.0 / squared),
        scaled(product(linear, first), -1.0 / squared),
    )
    plain = scaled(
        total(product(p[3], product(coordinate, coordinate)), scaled(first, -1.0)),
        1.0 / squared,
    )
    return (4.0 / vertex.span) * (
        vertex.plain(plain) + vertex.across(product(pole, gamma), split)
    ) + 4.0 * against_arsinh(scaled(quadratic, squared**-1.5))


def _field_line_moments(vertex, edge, centre_r, height, *, horizontal=False):
    """Return boundary primitives of both fields and their linear source moments."""
    one = vertex.one

    def constant(value):
        return range_function([], value * one, value * one)

    zero = constant(0.0)
    cosine = vertex.cosine
    if horizontal:
        slope, squared = 1.0, 1.0
        intercept = scaled(cosine, vertex.radius)
        coordinate = vertex.edge_radius
        linear = zero
        denominator = vertex.ring_squared
        gamma = coordinate
        split = vertex.ring
        against_arsinh = vertex.against_first_arsinh
        radial = [
            scaled(product(cosine, intercept), -vertex.level),
            scaled(cosine, -vertex.level),
        ]
        vertical = [zero, intercept, constant(1.0)]
        weights = (
            [constant(1.0)],
            [total(intercept, constant(-centre_r)), constant(1.0)],
            [constant(vertex.level + height)],
        )
    else:
        slope, squared = edge.slope, edge.squared_slope
        intercept = constant(edge.plane_radius_value)
        coordinate = constant(vertex.level)
        linear = scaled(edge.plane_radius, slope)
        denominator = total(
            product(edge.plane_radius, edge.plane_radius),
            range_function([4.0 * vertex.radius**2], 0.0 * one, 0.0 * one),
        )
        gamma = total(scaled(coordinate, squared), linear)
        split = vertex.split(edge.plane_squared)
        residual = edge._second_residual(vertex)
        derivative = product(gamma, edge.edge_slope)

        def against_arsinh(weight):
            series = across_the_range(weight)
            core = sine_squared_times(_oscillatory_primitive(series))
            reduced = (
                series[0] * residual
                + (2.0 * slope * vertex.radius / (edge.axial_slope * vertex.span))
                * vertex.plain(core)
                + (0.5 / (edge.axial_slope * vertex.span))
                * edge._across(vertex, product(core, derivative), split)
            )
            return vertex.xp.where(
                _edge_residual_band(edge),
                edge._second_residual(vertex, weight=weight),
                reduced,
            )

        radial = [
            zero,
            scaled(product(cosine, intercept), -1.0),
            scaled(cosine, -slope),
        ]
        vertical = [
            product(intercept, edge.plane_radius),
            scaled(total(intercept, edge.plane_radius), slope),
            constant(slope * slope),
        ]
        weights = (
            [constant(1.0)],
            [total(intercept, constant(-centre_r)), constant(slope)],
            [constant(height), constant(1.0)],
        )

    def weighted(coefficients, weight):
        result = [zero for _ in range(len(coefficients) + len(weight) - 1)]
        for i, coefficient in enumerate(coefficients):
            for j, factor in enumerate(weight):
                result[i + j] = total(result[i + j], product(coefficient, factor))
        return _field_line_integral(
            vertex,
            result,
            coordinate,
            squared,
            linear,
            denominator,
            gamma,
            split,
            against_arsinh,
        )

    return tuple(
        weighted(row, weight) for row in (radial, vertical) for weight in weights
    )


def _packed_analytic_moments_primal(
    xp,
    target_r,
    target_z,
    edge,
    weight,
    norm,
    section_centre,
    expansion_centre,
    reflection_axis,
    reflection_partner,
    *,
    nodes: int = _NODES,
    negative_field_scale=None,
    stable_poles=False,
    field_derivatives=False,
    components: tuple[str, ...] | None = None,
):
    """Return the requested exact section rows from one static packed reduction.

    Rows are ``(Psi, PsiR, PsiZ, Br, BrR, BrZ, Bz, BzR, BzZ)``; ``components``
    selects and orders the rows to return, and ``None`` returns all nine.  A
    selected row is formed by the expression the nine-row result uses, so a
    subset differs from the same rows of the full result only where the
    compiler fuses a differently shaped program differently: the flux rows come
    back bitwise identical and the field rows agree to a few units in the last
    place of their own magnitude.  The
    reduction is only how much of it is asked for.  The caller selects the rows
    its dataset columns consume, and the rows it does not select cost nothing:
    the companion quadratures, and the whole field contour when only the
    conditioned flux rows are requested, are never formed.  Every
    primitive is the ordinary-fp64 branch used by the production reduction;
    ``xp`` alone places the identical expression graph on NumPy, JAX CPU, or a
    JAX accelerator.  Section and requested expansion centres are ``(2, pair)``
    arrays.  ``reflection_partner`` maps every packed edge to its reflected edge,
    or to itself when the section has no horizontal reflection.

    Flux moments are the area means of K, (R-Rc) K and (Z-Zc) K about the
    requested expansion centre. They accumulate signed triangle integrals of
    local source offsets, avoiding differences of large corner primitives;
    the field rows retain their analytic contour reduction.
    """
    signed = xp.asarray(target_r)
    radius = xp.abs(signed)
    height = xp.asarray(target_z) + xp.zeros_like(signed)
    sides = edge.shape[0]
    live, present, chain, _ = _packed_topology(xp, weight)
    axis = radius == 0.0
    evaluation_radius = xp.where(axis, xp.ones_like(radius), radius)
    request = None if components is None else tuple(components)
    selected = (
        {"Psi", "PsiR", "PsiZ", "Br", "BrR", "BrZ", "Bz", "BzR", "BzZ"}
        if request is None
        else set(request)
    )
    need_field_rows = bool(selected & {"Br", "BrR", "BrZ", "Bz"})
    need_companions = bool(selected & {"BrR", "BrZ", "BzR", "BzZ"})
    if not need_field_rows and not need_companions:
        conditioned = _conditioned_flux_moments(
            xp, signed, height, edge, weight, norm, section_centre, expansion_centre
        )
        flux_rows = dict(zip(("Psi", "PsiR", "PsiZ"), conditioned, strict=True))
        return tuple(flux_rows[name] for name in request)

    def corner(index: int):
        present_here = present[index]
        wrap = (~present_here) & live[index - 1]
        corner_r = xp.where(present_here, edge[index][0], edge[0][0])
        corner_z = xp.where(present_here, edge[index][1], edge[0][1])
        active = present_here | wrap
        return (
            xp.where(active, corner_r, evaluation_radius + 1.0),
            xp.where(active, corner_z, height + 1.0),
        )

    lower_r, lower_z = (
        xp.stack([corner(index)[coordinate] for index in range(sides)], axis=0)
        for coordinate in range(2)
    )
    corner_r = xp.stack((lower_r, xp.roll(lower_r, -1, axis=0)), axis=0)
    corner_z = xp.stack((lower_z, xp.roll(lower_z, -1, axis=0)), axis=0)
    held = [
        _held_edge(xp, edge[index], live[index], evaluation_radius, height)
        for index in range(sides)
    ]
    held_edge = tuple(
        xp.stack([one_edge[coordinate] for one_edge in held], axis=0)
        for coordinate in range(4)
    )
    endpoint_shape = (2, sides) + evaluation_radius.shape

    def endpoint_edges(values):
        repeated = xp.stack((values, values), axis=0)
        return xp.broadcast_to(repeated, endpoint_shape).reshape(-1)

    def endpoint_pairs(values):
        repeated = xp.stack((values, values), axis=0)
        return xp.broadcast_to(repeated[:, None], endpoint_shape).reshape(-1)

    lane_radius = xp.broadcast_to(evaluation_radius, endpoint_shape).reshape(-1)
    lane_height = xp.broadcast_to(height, endpoint_shape).reshape(-1)
    centre_r = endpoint_pairs(section_centre[0])
    centre_z = endpoint_pairs(section_centre[1])
    vertex = _Vertex(
        lane_radius,
        lane_height,
        corner_r.reshape(-1),
        corner_z.reshape(-1),
        nodes,
        residual=True,
        paired=False,
        xp=xp,
        stable_poles=stable_poles,
    )
    part = _Edge(
        lane_radius,
        lane_height,
        tuple(endpoint_edges(coordinate) for coordinate in held_edge),
        nodes,
        xp=xp,
        stable_poles=stable_poles,
    )

    def shaped(values):
        return tuple(value.reshape(endpoint_shape) for value in values)

    field_terms = shaped(part.terms(vertex, paired=False))
    if need_companions:
        flux_terms = shaped(
            part.flux_and_moment_terms(vertex, centre_r, lane_height - centre_z)
        )
        line_terms = shaped(
            part.flux_line_moments(vertex, centre_r, lane_height - centre_z)
        )
    corner_field = shaped(vertex.arsinh_terms())
    if need_companions:
        corner_flux = shaped(
            vertex.flux_moment_residuals(centre_r, lane_height - centre_z)
        )
        corner_line = shaped(
            vertex.horizontal_flux_line_moments(centre_r, lane_height - centre_z)
        )
    if field_derivatives:
        field_line = shaped(
            _field_line_moments(
                vertex,
                part,
                centre_r,
                lane_height - centre_z,
            )
        )
        horizontal_field_line = shaped(
            _field_line_moments(
                vertex,
                part,
                centre_r,
                lane_height - centre_z,
                horizontal=True,
            )
        )
        height_contour = [xp.zeros_like(radius) for _ in range(6)]
    slope = part.slope.reshape(endpoint_shape)[0]
    plane_radius = part.plane_radius_value.reshape(endpoint_shape)[0]
    corner_level = vertex.level.reshape(endpoint_shape)[0]

    field_contour = [xp.zeros_like(radius) for _ in range(3)]
    if need_companions:
        flux_contour = [xp.zeros_like(radius) for _ in range(3)]
        boundary_vertical = [xp.zeros_like(radius) for _ in range(3)]
        boundary_radial = [xp.zeros_like(radius) for _ in range(3)]
        per_edge_flux = []
    for index in range(sides):
        edge_weight = weight[index]
        if field_derivatives:
            for component in range(6):
                height_contour[component] = (
                    height_contour[component]
                    + slope[index]
                    * edge_weight
                    * (
                        field_line[component][1, index]
                        - field_line[component][0, index]
                    )
                    + chain[index] * horizontal_field_line[component][0, index]
                )
        for component in range(3):
            field_contour[component] = (
                field_contour[component]
                + edge_weight
                * (field_terms[component][0, index] - field_terms[component][1, index])
                + chain[index] * corner_field[component][0, index]
            )
            if not need_companions:
                continue
            flux_channel = field_terms[0] if component == 0 else flux_terms[component]
            flux_difference = edge_weight * (
                flux_channel[0, index] - flux_channel[1, index]
            )
            flux_contour[component] = (
                flux_contour[component]
                + flux_difference
                + chain[index]
                * (
                    corner_field[0][0, index]
                    if component == 0
                    else corner_flux[component - 1][0, index]
                )
            )
            line_difference = edge_weight * (
                line_terms[component][1, index] - line_terms[component][0, index]
            )
            boundary_vertical[component] = (
                boundary_vertical[component]
                - slope[index] * line_difference
                - chain[index] * corner_line[component][0, index]
            )
            boundary_radial[component] = (
                boundary_radial[component]
                + plane_radius[index] * line_difference
                - corner_level[index] * chain[index] * corner_line[component][0, index]
            )
        if need_companions:
            per_edge_flux.append(
                weight[index] * (field_terms[0][0, index] - field_terms[0][1, index])
            )

    if not need_companions:
        uniform_radial = norm / (4.0 * np.pi) * xp.sign(signed) * field_contour[1]
        uniform_vertical = norm / (4.0 * np.pi) * xp.sign(signed) * field_contour[2]
        axis_vertical = _packed_axis_vertical_field(xp, height, edge, present, norm)
        uniform_radial = xp.where(axis, 0.0, uniform_radial)
        uniform_vertical = xp.where(axis, axis_vertical, uniform_vertical)
        conditioned_flux = _conditioned_flux_moments(
            xp, signed, height, edge, weight, norm, section_centre, expansion_centre
        )
        field_rows = {
            "Psi": conditioned_flux[0],
            "PsiR": conditioned_flux[1],
            "PsiZ": conditioned_flux[2],
            "Br": uniform_radial,
            "Bz": uniform_vertical,
        }
        return tuple(field_rows[name] for name in request)

    edge_flux = xp.stack(per_edge_flux, axis=0)
    partner_flux = xp.take_along_axis(edge_flux, reflection_partner, axis=0)
    edge_index = xp.arange(sides).reshape((sides,) + (1,) * radius.ndim)
    pair_weight = 0.5 * (1.0 + (reflection_partner == edge_index))
    reflected_vertical = xp.sum(
        pair_weight
        * (reflection_axis - section_centre[1])
        * (edge_flux + partner_flux),
        axis=0,
    )
    symmetric = xp.isfinite(reflection_axis) & xp.all(live, axis=0)
    on_reflection = symmetric & (height == reflection_axis)
    flux_contour[2] = xp.where(on_reflection, reflected_vertical, flux_contour[2])

    scale = 0.5 * norm * radius
    uniform_flux = scale * flux_contour[0]
    radial_flux = scale * flux_contour[1]
    vertical_flux = scale * flux_contour[2]
    sign = xp.sign(signed)
    uniform_radial = norm / (4.0 * np.pi) * sign * field_contour[1]
    uniform_vertical = norm / (4.0 * np.pi) * field_contour[2]
    if negative_field_scale is None:
        negative_field_scale = -norm / (4.0 * np.pi)
    radial_central = negative_field_scale * sign * boundary_vertical[1]
    vertical_central = (
        sign
        * (-scale * boundary_vertical[2] - uniform_flux)
        / (2.0 * np.pi * evaluation_radius)
    )
    vertical_radial_central = (
        4.0 * radial_flux
        + section_centre[0] * uniform_flux
        + scale * boundary_radial[1]
    ) / (2.0 * np.pi * evaluation_radius**2)
    vertical_vertical_central = (
        4.0 * vertical_flux
        - (height - section_centre[1]) * uniform_flux
        + scale * boundary_radial[2]
    ) / (2.0 * np.pi * evaluation_radius**2)
    displacement_r = expansion_centre[0] - section_centre[0]
    displacement_z = expansion_centre[1] - section_centre[1]
    axis_vertical = _packed_axis_vertical_field(xp, height, edge, present, norm)
    uniform_flux = xp.where(axis, 0.0, uniform_flux)
    uniform_radial = xp.where(axis, 0.0, uniform_radial)
    uniform_vertical = xp.where(axis, axis_vertical, uniform_vertical)
    conditioned_flux = _conditioned_flux_moments(
        xp, signed, height, edge, weight, norm, section_centre, expansion_centre
    )
    rows = (
        *conditioned_flux,
        uniform_radial,
        xp.where(axis, 0.0, radial_central - displacement_r * uniform_radial),
        xp.where(axis, 0.0, vertical_central - displacement_z * uniform_radial),
        uniform_vertical,
        xp.where(
            axis,
            0.0,
            vertical_radial_central - displacement_r * uniform_vertical,
        ),
        xp.where(
            axis,
            0.0,
            vertical_vertical_central - displacement_z * uniform_vertical,
        ),
    )
    nine = dict(
        zip(
            MOMENT_ROW_NAMES,
            rows,
            strict=True,
        )
    )
    if not field_derivatives:
        return rows if request is None else tuple(nine[name] for name in request)
    # Translation in height transfers the target derivative to the boundary.
    # A vertical source weight also contributes its unweighted area field.
    scale = -norm / (4.0 * np.pi)
    height_radial = [scale * sign * value for value in height_contour[:3]]
    height_vertical = [scale * value for value in height_contour[3:]]
    height_radial[2] = height_radial[2] + uniform_radial
    height_vertical[2] = height_vertical[2] + uniform_vertical
    for values in (height_radial, height_vertical):
        values[1] = values[1] - displacement_r * values[0]
        values[2] = values[2] - displacement_z * values[0]
    # Cylindrical divergence fixes the other independent radial-field derivative.
    radial_radial = [
        -sign * radial / evaluation_radius - vertical
        for radial, vertical in zip(rows[3:6], height_vertical, strict=True)
    ]
    return (*rows, *radial_radial, *height_radial)


@partial(jax.custom_jvp, nondiff_argnums=(9,))
def _packed_moments_with_stable_height(
    target_r,
    target_z,
    edge,
    weight,
    norm,
    section_centre,
    expansion_centre,
    reflection_axis,
    reflection_partner,
    nodes,
):
    return _packed_analytic_moments_primal(
        jnp,
        target_r,
        target_z,
        edge,
        weight,
        norm,
        section_centre,
        expansion_centre,
        reflection_axis,
        reflection_partner,
        nodes=nodes,
    )


@_packed_moments_with_stable_height.defjvp
def _packed_moments_height_tangent(nodes, primals, tangents):
    """Differentiate stable pole products, with symmetric corner-height samples.

    The edge arctangent's ring-pole contraction has a finite total limit, but
    its separate pole and endpoint derivatives lose that limit when the target
    is within round-off of a corner's height. Values retain their original
    arithmetic; every tangent uses the stable pole product. The selected field
    height derivative uses sixth-order Richardson extrapolation.
    """

    staged = any(_is_staged(value) for value in jax.tree.leaves(primals))
    if staged:
        scale, d_scale = jax.jvp(
            lambda value: -value / (4.0 * np.pi), (primals[4],), (tangents[4],)
        )
        primals = (*primals, scale)
        tangents = (*tangents, d_scale)

    def evaluate(*arguments):
        if staged:
            return _packed_analytic_moments_primal(
                jnp, *arguments[:9], nodes=nodes, negative_field_scale=arguments[9]
            )
        return _packed_analytic_moments_primal(jnp, *arguments, nodes=nodes)

    def tangent_expression(*arguments):
        if staged:
            return _packed_analytic_moments_primal(
                jnp,
                *arguments[:9],
                nodes=nodes,
                negative_field_scale=arguments[9],
                stable_poles=True,
            )
        return _packed_analytic_moments_primal(
            jnp, *arguments, nodes=nodes, stable_poles=True
        )

    target_z = primals[1]
    edge = primals[2]
    nearest = jnp.minimum(
        jnp.min(jnp.abs(edge[:, 1] - target_z), axis=0),
        jnp.min(jnp.abs(edge[:, 3] - target_z), axis=0),
    )
    near_corner = nearest <= 1e-7

    def directional(include_height):
        direction = (
            *tangents[:1],
            jnp.where(include_height, tangents[1], jnp.zeros_like(target_z)),
            *tangents[2:],
        )
        return jax.jvp(tangent_expression, primals, direction)[1]

    def ordered_direction(carry, include_height):
        return carry, directional(include_height)

    if staged:
        _, derivatives = jax.lax.scan(
            ordered_direction, None, jnp.asarray((True, False)), unroll=2
        )
        ordinary = tuple(row[0] for row in derivatives)
        other = tuple(row[1] for row in derivatives)
    else:
        _, ordinary = jax.jvp(tangent_expression, primals, tangents)
        without_height = (*tangents[:1], jnp.zeros_like(target_z), *tangents[2:])
        _, other = jax.jvp(tangent_expression, primals, without_height)

    value = evaluate(*primals)
    shifts = jnp.asarray(
        (1e-3, -1e-3, 5e-4, -5e-4, 2.5e-4, -2.5e-4), dtype=target_z.dtype
    )
    if staged:
        shifted = jax.lax.map(
            lambda shift: tangent_expression(
                primals[0], target_z + shift, *primals[2:]
            ),
            shifts,
        )
    else:
        samples = tuple(
            tangent_expression(primals[0], target_z + shift, *primals[2:])
            for shift in shifts
        )
        shifted = tuple(jnp.stack(rows) for rows in zip(*samples, strict=True))
    coarse = tuple((row[0] - row[1]) / (2.0 * shifts[0]) for row in shifted)
    middle = tuple((row[2] - row[3]) / (2.0 * shifts[2]) for row in shifted)
    fine = tuple((row[4] - row[5]) / (2.0 * shifts[4]) for row in shifted)
    stable = tuple(
        (64.0 * a - 20.0 * b + c) / 45.0
        for a, b, c in zip(fine, middle, coarse, strict=True)
    )
    result = tuple(
        jnp.where(
            near_corner, other[index] + tangents[1] * stable[index], ordinary[index]
        )
        if index >= 3
        else ordinary[index]
        for index in range(len(value))
    )
    return value, result


def packed_analytic_moments(
    xp,
    target_r,
    target_z,
    edge,
    weight,
    norm,
    section_centre,
    expansion_centre,
    reflection_axis,
    reflection_partner,
    *,
    nodes: int = _NODES,
    field_derivatives: bool = False,
    components: tuple[str, ...] | None = None,
):
    """Return the requested packed section moments, with tangents for all nine.

    With ``field_derivatives=True``, append ``d_r Br`` and ``d_z Br`` triplets
    in the same uniform, radial and vertical source-moment order as the fields.
    They are ordinary boundary-reduction values, with no differentiation of
    the packed kernel. The default nine rows retain their arithmetic.
    """
    if components is not None and tuple(components) != MOMENT_ROW_NAMES:
        # A selected subset carries the rows themselves, which the nine-row
        # form builds by the same expressions, without the stable-height
        # tangent rule that the full reduction carries.
        if field_derivatives:
            raise ValueError("field derivatives require all nine moment rows")
        return _packed_analytic_moments_primal(
            xp,
            target_r,
            target_z,
            edge,
            weight,
            norm,
            section_centre,
            expansion_centre,
            reflection_axis,
            reflection_partner,
            nodes=nodes,
            components=tuple(components),
        )
    if xp is jnp and not field_derivatives:
        return _packed_moments_with_stable_height(
            target_r,
            target_z,
            edge,
            weight,
            norm,
            section_centre,
            expansion_centre,
            reflection_axis,
            reflection_partner,
            nodes,
        )
    return _packed_analytic_moments_primal(
        xp,
        target_r,
        target_z,
        edge,
        weight,
        norm,
        section_centre,
        expansion_centre,
        reflection_axis,
        reflection_partner,
        nodes=nodes,
        field_derivatives=field_derivatives,
    )


# Tangents of the corner's reduction, written as the primal forms each quantity:
# every product is differentiated by its own product rule and every recurrence
# by the recurrence the elliptic, moment-channel, graded-residual and
# range-function modules already carry, so nothing here differentiates the
# primal program.  ``None`` is a tangent known to be zero, as in
# :mod:`nova.biot.rangefunction`; the moment channel's contractions take dense
# tangents, which :func:`_dense_range` supplies.  Each returns its primal --
# formed by the primal method itself, so it is bit-identical -- beside a tangent
# of the same structure.


def _dense(value, tangent, xp):
    """Return a tangent as an array, a known zero as zeros of the value's shape."""
    return xp.zeros_like(xp.asarray(value)) if tangent is None else tangent


def _dense_range(term: tuple, d_term: tuple, xp) -> tuple:
    """Return a range function's tangent with every known zero made explicit."""
    bulk, near, far = term
    d_bulk, d_near, d_far = d_term
    d_bulk = [None] * len(bulk) if d_bulk is None else d_bulk
    return (
        [_dense(c, d, xp) for c, d in zip(bulk, d_bulk, strict=True)],
        _dense(near, d_near, xp),
        _dense(far, d_far, xp),
    )


def _constant_range(value, d_value, one):
    """Return ``range_function([], value one, value one)`` and its tangent."""
    end = value * one
    d_end = None if d_value is None else d_value * one
    return range_function([], end, end), ([], d_end, d_end)


def _vertex_tangent(
    r, z, corner_r, corner_z, d_r, d_z, d_corner_r, d_corner_z, nodes, *,
    residual: bool, xp=np,
):  # fmt: skip
    """Return a :class:`_Vertex` and the tangents of its floating quantities.

    The tangent is a dict keyed by the vertex attribute it differentiates:
    the geometry, the modulus and its complement, the harmonic and root moment
    stacks, the corner's three range functions, the ring denominator's split
    ``(factors, poles)`` and, when formed, the first residual integral.
    """
    vertex = _Vertex(
        r, z, corner_r, corner_z, nodes, residual=residual, paired=False, xp=xp
    )
    r = xp.asarray(r)
    u, offset, radius_sum = vertex.level, vertex.offset, vertex.radius_sum
    d_u = d_corner_z - d_z
    d_offset = d_corner_r - d_r
    rp = offset + r
    d_rp = d_offset + d_r
    d_radius_sum = d_r + d_rp
    a2 = u * u + radius_sum**2
    d_a2 = _product_tangent(u, d_u, u, d_u) + 2.0 * radius_sum * d_radius_sum
    d_span = d_a2 * (0.5 / vertex.span)
    product_r = 4.0 * r
    d_parameter = _quotient_tangent(
        product_r * rp,
        _product_tangent(product_r, 4.0 * d_r, rp, d_rp),
        a2,
        d_a2,
    )
    d_complement = _quotient_tangent(
        u * u + offset**2,
        _product_tangent(u, d_u, u, d_u) + 2.0 * offset * d_offset,
        a2,
        d_a2,
    )
    parameter, complement = vertex.parameter, vertex.parameter_complement
    _, d_moments = _harmonic_moments_tangent(
        parameter,
        d_parameter,
        _HARMONICS + POLE_HEADROOM + 2,
        complement=complement,
        d_complement=d_complement,
        xp=xp,
    )
    _, d_root_moments = _harmonic_root_moments_tangent(
        vertex.moments, d_moments, parameter, d_parameter, xp=xp
    )
    d_u_squared = _product_tangent(u, d_u, u, d_u)
    d_ring_squared = (
        [_product_tangent(4.0 * r, 4.0 * d_r, r, d_r)],
        d_u_squared,
        d_u_squared,
    )
    _, d_factors = _factorise_tangent(
        vertex.ring_squared, _dense_range(vertex.ring_squared, d_ring_squared, xp), xp
    )
    factors, poles, _ = vertex.ring
    d_poles = []
    for shift, d_shift, seed_tangent in (
        (factors[3], d_factors[3], _cn_pole_moment_tangent),
        (factors[4], d_factors[4], _sn_pole_moment_tangent),
    ):
        # the cap's tangent, balanced where the shift sits on it as jax.lax.min is
        capped = xp.minimum(shift, POLE_CEILING)
        d_capped = xp.where(
            shift < POLE_CEILING,
            d_shift,
            xp.where(shift == POLE_CEILING, 0.5 * d_shift, 0.0),
        )
        _, d_seed = seed_tangent(
            capped,
            d_capped,
            parameter,
            d_parameter,
            parameter_complement=complement,
            d_parameter_complement=d_complement,
            xp=xp,
        )
        d_poles.append((capped, d_capped, d_seed))
    d_families = []
    for (capped, d_capped, d_seed), seed, family, mirrored in zip(
        d_poles, poles[:2], poles[2:], (False, True), strict=True
    ):
        if family is None:
            d_families.append(None)
            continue
        _, d_family = _harmonic_pole_moments_tangent(
            capped,
            d_capped,
            seed,
            d_seed,
            vertex.moments,
            d_moments,
            _HARMONICS + 1,
            mirrored=mirrored,
        )
        d_families.append(d_family)
    tangent = {
        "level": d_u,
        "offset": d_offset,
        "radius": d_r,
        "radius_sum": d_radius_sum,
        "span": d_span,
        "parameter": d_parameter,
        "parameter_complement": d_complement,
        "moments": d_moments,
        "root_moments": d_root_moments,
        "cosine": ([], None, None),
        "edge_radius": ([], d_offset, d_radius_sum),
        "ring_squared": d_ring_squared,
        "ring": (
            d_factors,
            (d_poles[0][2], d_poles[1][2], d_families[0], d_families[1]),
        ),
        "ring_residual": None,
    }
    if residual:
        tangent["ring_residual"] = _first_residual_tangent(vertex, tangent, nodes)
    return vertex, tangent


def _first_residual_tangent(
    vertex: _Vertex, d_vertex: dict, nodes: int, *, weight=None, d_weight=None
):
    """Return the tangent of :meth:`_Vertex._first_residual`."""
    xp = vertex.xp
    radius, level, offset = vertex.radius, vertex.level, vertex.offset
    d_radius, d_level, d_offset = (
        d_vertex["radius"],
        d_vertex["level"],
        d_vertex["offset"],
    )
    span = 2.0 * xp.where(radius > 0.0, radius, 1.0)
    d_span = 2.0 * xp.where(radius > 0.0, d_radius, 0.0)
    level_offset = xp.abs(level)
    d_level_offset = xp.where(level >= 0.0, d_level, -d_level)
    zero = xp.zeros_like(radius)
    panels = (
        (level_offset, vertex.radius_sum, span, *vertex.panels[0]),
        (level_offset, offset, span, *vertex.panels[1]),
    )
    panels = tuple(
        tuple(value + zero for value in panel) for panel in panels
    )  # the constant panel bounds broadcast as the primal broadcasts them
    d_panels = (
        (d_level_offset, d_vertex["radius_sum"], d_span, zero, zero),
        (d_level_offset, d_offset, d_span, zero, zero),
    )
    r, u, o = radius[:, None], level[:, None], offset[:, None]
    d_r, d_u, d_o = d_radius[:, None], d_level[:, None], d_offset[:, None]

    def pieces_tangent(x, d_x, y, d_y):
        twice = 2.0 * r
        d_numerator = d_o + _product_tangent(twice, 2.0 * d_r, y, d_y)
        quadruple = 4.0 * r**2
        d_quadruple = 4.0 * (d_r * (2.0 * r))
        cross = quadruple * x
        d_cross = _product_tangent(quadruple, d_quadruple, x, d_x)
        d_cross = _product_tangent(cross, d_cross, y, d_y)
        cross = cross * y
        denominator = xp.sqrt(u**2 + cross)
        d_denominator = (d_u * (2.0 * u) + d_cross) * (0.5 / denominator)
        return (o + twice * y, denominator), (d_numerator, d_denominator)

    _, d_residual = _graded_residual_tangent(
        panels,
        d_panels,
        pieces_tangent,
        nodes,
        xp,
        weight=weight,
        d_weight=(None if weight is None else _dense_range(weight, d_weight, xp)),
    )
    return d_residual


def _vertex_across_tangent(vertex: _Vertex, d_vertex: dict, numerator, d_numerator):
    """Return :meth:`_Vertex.across` over the ring split and its tangent."""
    xp = vertex.xp
    factors, poles, _ = vertex.ring
    d_factors, d_poles = d_vertex["ring"]
    d_poles = tuple(
        tangent if tangent is not None or value is None else xp.zeros_like(value)
        for value, tangent in zip(poles, d_poles, strict=True)
    )
    return _across_tangent(
        numerator, _dense_range(numerator, d_numerator, xp),
        factors, d_factors, poles, d_poles,
        vertex.moments, d_vertex["moments"], xp=xp,
    )  # fmt: skip


def _vertex_against_root_tangent(
    vertex: _Vertex, d_vertex: dict, term, d_term, *, stable=False
):
    """Return :meth:`_Vertex.against_root` and its tangent."""
    series, d_series = _across_the_range_tangent(term, d_term)
    d_series = _series_list(series, d_series)
    moments, d_moments = vertex.root_moments, d_vertex["root_moments"]
    total_value = d_total = 0.0
    for order, coefficient in enumerate(series):
        total_value = total_value + coefficient * moments[order]
        d_total = d_total + _product_tangent(
            coefficient, d_series[order], moments[order], d_moments[order]
        )
    if stable:
        near = _corner_remainder_band(
            vertex.radius, vertex.level, vertex.offset, vertex.xp
        )
        root_tangent = _weighted_root(
            vertex,
            term,
            differential=(
                {key: d_vertex[key] for key in ("radius", "level", "offset", "span")},
                _dense_range(term, d_term, vertex.xp),
            ),
        )
        d_total = vertex.xp.where(near, root_tangent[1], d_total)
    return vertex.against_root(term, stable=stable), d_total


def _series_list(series: list, d_series) -> list:
    """Return a series' tangent as a list of its length."""
    return [None] * len(series) if d_series is None else list(d_series)


def _ring_core_tangent(vertex: _Vertex, d_vertex: dict):
    """Return ``ring_squared - r cos (edge_radius cos)`` and its tangent.

    The numerator the ring denominator's derivative leaves, common to the
    corner's arsinh term and every weight integrated against it.
    """
    edge_cosine, d_edge_cosine = _product_range_tangent(
        vertex.edge_radius, d_vertex["edge_radius"], vertex.cosine, d_vertex["cosine"]
    )
    scaled_term, d_scaled_term = _scaled_tangent(
        edge_cosine, d_edge_cosine, -vertex.radius, -d_vertex["radius"]
    )
    return _total_tangent(
        (vertex.ring_squared, scaled_term), (d_vertex["ring_squared"], d_scaled_term)
    )


def _ring_ratio_tangent(vertex: _Vertex, d_vertex: dict, factor: float):
    """Return ``factor r / span`` and its tangent."""
    lever = factor * vertex.radius
    return lever / vertex.span, _quotient_tangent(
        lever, factor * d_vertex["radius"], vertex.span, d_vertex["span"]
    )


def _arsinh_terms_tangent(vertex: _Vertex, d_vertex: dict):
    """Return :meth:`_Vertex.arsinh_terms` and its tangent."""
    r, u = vertex.radius, vertex.level
    d_r, d_u = d_vertex["radius"], d_vertex["level"]
    inner, d_inner = _ring_core_tangent(vertex, d_vertex)
    core, d_core = _product_range_tangent(
        vertex.cosine, d_vertex["cosine"], inner, d_inner
    )
    core, d_core = _scaled_tangent(core, d_core, -1.0, None)
    series, d_series = _across_the_range_tangent(core, d_core)
    numerator, d_numerator = _sine_squared_times_tangent(series, d_series)
    across, d_across = _vertex_across_tangent(vertex, d_vertex, numerator, d_numerator)
    ratio, d_ratio = _ring_ratio_tangent(vertex, d_vertex, 0.5)
    residual, d_residual = vertex.ring_residual, d_vertex["ring_residual"]
    first = 0.5 * residual + ratio * across
    d_first = 0.5 * d_residual + _product_tangent(ratio, d_ratio, across, d_across)
    near = _corner_remainder_band(r, u, vertex.offset, vertex.xp)
    remainder = _corner_arsinh_remainder(r, u, vertex.offset, vertex.nodes, vertex.xp)
    d_remainder = _corner_arsinh_remainder_tangent(vertex, d_vertex)
    first = vertex.xp.where(near, residual - 4.0 * remainder, first)
    d_first = vertex.xp.where(near, d_residual - 4.0 * d_remainder, d_first)
    (small_first, small_residual), (d_small_first, d_small_residual) = (
        _small_corner_arsinh(vertex, d_vertex)
    )
    small = _small_corner_band(vertex)
    first = vertex.xp.where(small, small_first, first)
    d_first = vertex.xp.where(small, d_small_first, d_first)
    residual = vertex.xp.where(small, small_residual, residual)
    d_residual = vertex.xp.where(small, d_small_residual, d_residual)
    four_u = 4.0 * u
    d_four_u = 4.0 * d_u
    four_ur = four_u * r
    d_four_ur = _product_tangent(four_u, d_four_u, r, d_r)
    four_r = 4.0 * r
    return vertex.arsinh_terms(), (
        _product_tangent(four_ur, d_four_ur, first, d_first),
        _product_tangent(four_r, 4.0 * d_r, first, d_first),
        _product_tangent(four_u, d_four_u, residual, d_residual),
    )


def _against_first_arsinh_tangent(vertex: _Vertex, d_vertex: dict, weight, d_weight):
    """Return :meth:`_Vertex.against_first_arsinh` and its tangent."""
    xp = vertex.xp
    series, d_series = _across_the_range_tangent(weight, d_weight)
    d_series = [
        _dense(value, tangent, xp)
        for value, tangent in zip(series, _series_list(series, d_series), strict=True)
    ]
    primitive = _oscillatory_primitive(series)
    # the primitive is linear in the series, so its tangent is the same map
    d_primitive = _oscillatory_primitive(d_series)
    derivative, d_derivative = _ring_core_tangent(vertex, d_vertex)
    raised, d_raised = _sine_squared_times_tangent(primitive, d_primitive)
    core, d_core = _product_range_tangent(raised, d_raised, derivative, d_derivative)
    across, d_across = _vertex_across_tangent(vertex, d_vertex, core, d_core)
    ratio, d_ratio = _ring_ratio_tangent(vertex, d_vertex, 2.0)
    reduced = _product_tangent(
        series[0], d_series[0], vertex.ring_residual, d_vertex["ring_residual"]
    ) + _product_tangent(ratio, d_ratio, across, d_across)

    near = _corner_remainder_band(vertex.radius, vertex.level, vertex.offset, xp)
    stable = _first_residual_tangent(
        vertex,
        {key: d_vertex[key] for key in ("radius", "level", "offset", "radius_sum")},
        vertex.nodes,
        weight=weight,
        d_weight=d_weight,
    )
    return vertex.against_first_arsinh(weight), xp.where(near, stable, reduced)


def _flux_moment_residuals_tangent(
    vertex: _Vertex, d_vertex: dict, expansion_r, d_expansion_r,
    target_z_minus_expansion_z, d_target_z_minus_expansion_z,
):  # fmt: skip
    """Return :meth:`_Vertex.flux_moment_residuals` and its tangent."""
    r, u, one = vertex.radius, vertex.level, vertex.one
    d_r, d_u = d_vertex["radius"], d_vertex["level"]
    cosine, d_cosine = vertex.cosine, d_vertex["cosine"]
    ring_squared, d_ring_squared = vertex.ring_squared, d_vertex["ring_squared"]
    source_cosine, d_source_cosine = _scaled_tangent(cosine, d_cosine, r, d_r)
    minus_u = -u
    level_squared, d_level_squared = _constant_range(
        minus_u * u, _product_tangent(minus_u, -d_u, u, d_u), one
    )
    sine_squared, d_sine_squared = _total_tangent(
        (ring_squared, level_squared), (d_ring_squared, d_level_squared)
    )
    shifted, d_shifted = _total_tangent(
        (source_cosine, *_constant_range(-expansion_r, -d_expansion_r, one)[:1]),
        (d_source_cosine, _constant_range(-expansion_r, -d_expansion_r, one)[1]),
    )
    squared, d_squared = _product_range_tangent(
        source_cosine, d_source_cosine, shifted, d_shifted
    )
    half_sine, d_half_sine = _scaled_tangent(sine_squared, d_sine_squared, -0.5, None)
    bracket, d_bracket = _total_tangent((squared, half_sine), (d_squared, d_half_sine))
    bracket, d_bracket = _scaled_tangent(bracket, d_bracket, u, d_u)
    cube = -(u**3) * one / 6.0
    d_cube = -(3.0 * u**2 * d_u) * one / 6.0
    radial_coefficient, d_radial_coefficient = _total_tangent(
        (bracket, range_function([], cube, cube)), (d_bracket, ([], d_cube, d_cube))
    )
    half_ring, d_half_ring = _scaled_tangent(ring_squared, d_ring_squared, 0.5, None)
    vertical_coefficient, d_vertical_coefficient = _product_range_tangent(
        source_cosine, d_source_cosine, half_ring, d_half_ring
    )
    rows = []
    for coefficient, d_coefficient in (
        (radial_coefficient, d_radial_coefficient),
        (vertical_coefficient, d_vertical_coefficient),
    ):
        weight, d_weight = _product_range_tangent(
            cosine, d_cosine, coefficient, d_coefficient
        )
        _, d_row = _against_first_arsinh_tangent(vertex, d_vertex, weight, d_weight)
        rows.append(4.0 * d_row)
    base_flux, d_base_flux = _arsinh_terms_tangent(vertex, d_vertex)
    return vertex.flux_moment_residuals(expansion_r, target_z_minus_expansion_z), (
        rows[0],
        rows[1]
        + _product_tangent(
            target_z_minus_expansion_z,
            d_target_z_minus_expansion_z,
            base_flux[0],
            d_base_flux[0],
        ),
    )


def _horizontal_flux_line_moments_tangent(
    vertex: _Vertex, d_vertex: dict, expansion_r, d_expansion_r,
    target_z_minus_expansion_z, d_target_z_minus_expansion_z,
):  # fmt: skip
    """Return :meth:`_Vertex.horizontal_flux_line_moments` and its tangent."""
    one, r, a = vertex.one, vertex.radius, vertex.span
    d_r, d_a = d_vertex["radius"], d_vertex["span"]
    outer, d_outer = vertex.cosine, d_vertex["cosine"]
    source_cosine, d_source_cosine = _scaled_tangent(outer, d_outer, r, d_r)
    centre, d_centre = _constant_range(-expansion_r, -d_expansion_r, one)
    four_a = 4.0 * a
    d_four_a = 4.0 * d_a

    def rooted(root_weight, d_root_weight, arsinh_weight, d_arsinh_weight):
        _, d_root = _vertex_against_root_tangent(
            vertex, d_vertex, root_weight, d_root_weight, stable=True
        )
        _, d_first = _against_first_arsinh_tangent(
            vertex, d_vertex, arsinh_weight, d_arsinh_weight
        )
        return (
            _product_tangent(
                four_a, d_four_a, vertex.against_root(root_weight, stable=True), d_root
            )
            + 4.0 * d_first
        )

    base_weight, d_base_weight = _product_range_tangent(
        outer, d_outer, source_cosine, d_source_cosine
    )
    d_base = rooted(outer, d_outer, base_weight, d_base_weight)
    half_edge, d_half_edge = _scaled_tangent(
        vertex.edge_radius, d_vertex["edge_radius"], 0.5, None
    )
    twice_source, d_twice_source = _scaled_tangent(
        source_cosine, d_source_cosine, 2.0, None
    )
    radial_root_sum, d_radial_root_sum = _total_tangent(
        (half_edge, twice_source, centre), (d_half_edge, d_twice_source, d_centre)
    )
    radial_root_weight, d_radial_root_weight = _product_range_tangent(
        outer, d_outer, radial_root_sum, d_radial_root_sum
    )
    shifted, d_shifted = _total_tangent(
        (source_cosine, centre), (d_source_cosine, d_centre)
    )
    squared, d_squared = _product_range_tangent(
        source_cosine, d_source_cosine, shifted, d_shifted
    )
    half_ring, d_half_ring = _scaled_tangent(
        vertex.ring_squared, d_vertex["ring_squared"], -0.5, None
    )
    radial_arsinh_sum, d_radial_arsinh_sum = _total_tangent(
        (squared, half_ring), (d_squared, d_half_ring)
    )
    radial_arsinh_weight, d_radial_arsinh_weight = _product_range_tangent(
        outer, d_outer, radial_arsinh_sum, d_radial_arsinh_sum
    )
    d_radial = rooted(
        radial_root_weight, d_radial_root_weight,
        radial_arsinh_weight, d_radial_arsinh_weight,
    )  # fmt: skip
    primal = vertex.horizontal_flux_line_moments(
        expansion_r, target_z_minus_expansion_z
    )
    lever = vertex.level + target_z_minus_expansion_z
    d_lever = d_vertex["level"] + d_target_z_minus_expansion_z
    reduced = (
        d_base,
        d_radial,
        _product_tangent(lever, d_lever, primal[0], d_base),
    )
    _, direct = _small_corner_horizontal(
        vertex,
        expansion_r,
        target_z_minus_expansion_z,
        differential=(d_vertex, d_expansion_r, d_target_z_minus_expansion_z),
    )
    return primal, tuple(
        vertex.xp.where(_small_corner_band(vertex), d, v)
        for d, v in zip(direct, reduced, strict=True)
    )


def _edge_tangent(r, z, edge, d_r, d_z, d_edge, nodes, *, xp=np):
    """Return an :class:`_Edge` and the tangents of its floating quantities.

    The tangent is a dict keyed by the ``_Edge`` attribute it differentiates:
    the slope and its derived scalars, the plane offset and radius value, and the
    four range functions the edge forms once for the pair.  Every term is a
    product, quotient or sqrt of the inputs, written so the value matches the
    primal construction exactly and the derivative carries each input's own
    dependence.
    """
    part = _Edge(r, z, edge, nodes, xp=xp)
    d_ra, d_za, d_rb, d_zb = d_edge
    r = xp.asarray(r)
    ra, za, rb, zb = (xp.asarray(value) for value in edge)
    height = zb - za
    d_height = d_zb - d_za
    b1 = part.slope
    d_b1 = _quotient_tangent(rb - ra, d_rb - d_ra, height, d_height)
    d_b1_squared = _product_tangent(b1, d_b1, b1, d_b1)
    a0 = part.axial_slope
    d_a0 = d_b1_squared * (0.5 / a0)
    first_value = (ra - r) * (zb - z)
    d_first = _product_tangent(ra - r, d_ra - d_r, zb - z, d_zb - d_z)
    second_value = (rb - r) * (za - z)
    d_second = _product_tangent(rb - r, d_rb - d_r, za - z, d_za - d_z)
    plane_offset = part.plane_offset
    d_plane_offset = _quotient_tangent(
        first_value - second_value, d_first - d_second, height, d_height
    )
    r1 = part.plane_radius_value
    d_r1 = d_r + d_plane_offset
    d_plane_radius = ([], d_plane_offset, d_r1 + d_r)
    # Preserve the left-associated products: their tangents can nearly cancel.
    four_b1_squared = 4.0 * b1 * b1
    d_four_b1_squared = _product_tangent(4.0 * b1, 4.0 * d_b1, b1, d_b1)
    four_b1_squared_r = four_b1_squared * r
    d_four_b1_squared_r = _product_tangent(four_b1_squared, d_four_b1_squared, r, d_r)
    d_four_b1_squared_rr = _product_tangent(
        four_b1_squared_r, d_four_b1_squared_r, r, d_r
    )
    d_plane_squared = (
        [d_four_b1_squared_rr],
        d_plane_offset * (2.0 * plane_offset),
        (d_r1 + d_r) * (2.0 * (r1 + r)),
    )
    d_radius_product = _product_tangent(-4.0 * r1, -4.0 * d_r1, r, d_r)
    d_edge_slope = (
        [],
        d_radius_product - d_four_b1_squared_rr,
        d_radius_product + d_four_b1_squared_rr,
    )
    d_edge_slope_over_radius = (
        [],
        -4.0 * d_r1 - d_four_b1_squared_r,
        -4.0 * d_r1 + d_four_b1_squared_r,
    )
    return part, {
        "radius": d_r,
        "slope": d_b1,
        "squared_slope": d_b1_squared,
        "axial_slope": d_a0,
        "plane_offset": d_plane_offset,
        "plane_radius_value": d_r1,
        "plane_radius": d_plane_radius,
        "plane_squared": d_plane_squared,
        "edge_slope": d_edge_slope,
        "edge_slope_over_radius": d_edge_slope_over_radius,
    }


class _EdgeScalar:
    """A value/tangent pair composing the shared scalar derivative algebra.

    The explicit endpoint formulas use this notation. Primal methods
    receive ordinary arrays; no primal program is traced or transformed here.
    ``None`` retains a structural zero through the shared range helpers.
    """

    def __init__(self, value, tangent=None):
        self.value, self.tangent = value, tangent

    @staticmethod
    def lift(value):
        return value if isinstance(value, _EdgeScalar) else _EdgeScalar(value)

    def __add__(self, other):
        other = self.lift(other)
        return _EdgeScalar(
            self.value + other.value, _tangent_sum(self.tangent, other.tangent)
        )

    __radd__ = __add__

    def __neg__(self):
        return _EdgeScalar(-self.value, None if self.tangent is None else -self.tangent)

    def __sub__(self, other):
        other = self.lift(other)
        return _EdgeScalar(
            self.value - other.value,
            _tangent_difference(self.tangent, other.tangent),
        )

    def __rsub__(self, other):
        return self.lift(other) - self

    def __mul__(self, other):
        other = self.lift(other)
        return _EdgeScalar(
            self.value * other.value,
            _product_tangent(self.value, self.tangent, other.value, other.tangent),
        )

    def __rmul__(self, other):
        return self.lift(other) * self

    def __truediv__(self, other):
        other = self.lift(other)
        return _EdgeScalar(
            self.value / other.value,
            _quotient_tangent(self.value, self.tangent, other.value, other.tangent),
        )

    def __rtruediv__(self, other):
        return self.lift(other) / self

    def __pow__(self, exponent):
        return _EdgeScalar(
            self.value**exponent,
            None
            if self.tangent is None
            else self.tangent * (exponent * self.value ** (exponent - 1)),
        )

    def column(self):
        return _EdgeScalar(
            self.value[..., None],
            None if self.tangent is None else self.tangent[..., None],
        )

    def root(self, xp):
        value = xp.sqrt(self.value)
        return _EdgeScalar(
            value, None if self.tangent is None else self.tangent * (0.5 / value)
        )

    def absolute(self, xp):
        return _EdgeScalar(
            xp.abs(self.value),
            None
            if self.tangent is None
            else xp.where(self.value >= 0.0, self.tangent, -self.tangent),
        )


def _edge_select(condition, yes, no, xp):
    yes, no = _EdgeScalar.lift(yes), _EdgeScalar.lift(no)
    return _EdgeScalar(
        xp.where(condition, yes.value, no.value),
        xp.where(
            condition,
            _dense(yes.value, yes.tangent, xp),
            _dense(no.value, no.tangent, xp),
        ),
    )


def _edge_range(bulk, near, far):
    """Pack explicit scalar derivatives in the range helper's pair convention."""
    bulk = [_EdgeScalar.lift(value) for value in bulk]
    near, far = _EdgeScalar.lift(near), _EdgeScalar.lift(far)
    return (
        range_function([v.value for v in bulk], near.value, far.value),
        ([v.tangent for v in bulk], near.tangent, far.tangent),
    )


def _edge_product(left, right):
    return _product_range_tangent(left[0], left[1], right[0], right[1])


def _edge_total(*terms):
    return _total_tangent(tuple(t[0] for t in terms), tuple(t[1] for t in terms))


def _edge_scaled(term, factor):
    factor = _EdgeScalar.lift(factor)
    return _scaled_tangent(term[0], term[1], factor.value, factor.tangent)


def _second_residual_tangent(
    edge: _Edge,
    d_edge: dict,
    vertex: _Vertex,
    d_vertex: dict,
    *,
    weight=None,
    d_weight=None,
):
    """Differentiate both graded panels, their curvature and moving nodes."""
    xp = edge.xp
    r = _EdgeScalar(edge.radius, d_edge["radius"])
    u = _EdgeScalar(vertex.level, d_vertex["level"])
    offset = _EdgeScalar(vertex.offset, d_vertex["offset"])
    r1 = _EdgeScalar(edge.plane_radius_value, d_edge["plane_radius_value"])
    plane_offset = _EdgeScalar(edge.plane_offset, d_edge["plane_offset"])
    slope = _EdgeScalar(xp.asarray(edge.slope), xp.asarray(d_edge["slope"]))
    squared = _EdgeScalar(
        xp.asarray(edge.squared_slope), xp.asarray(d_edge["squared_slope"])
    )
    axial = _EdgeScalar(edge.axial_slope, d_edge["axial_slope"])
    held = _edge_select(r.value > 0.0, r, 1.0, xp)

    def curvature(coefficient):
        return _edge_select(
            coefficient.value > 0.0,
            2.0 * (held * coefficient).absolute(xp).root(xp),
            2.0 * axial * held,
            xp,
        )

    panels = (
        (
            (r1 + r).absolute(xp),
            u + slope * _EdgeScalar(vertex.radius_sum, d_vertex["radius_sum"]),
            curvature(slope * slope * held - r1),
        ),
        (
            plane_offset.absolute(xp),
            u + slope * offset,
            curvature(r1 + slope * slope * held),
        ),
    )
    zero = xp.zeros_like(r.value)
    values, tangents = [], []
    for panel, bounds in zip(panels, vertex.panels, strict=True):
        values.append(
            tuple(v.value + zero for v in panel) + tuple(b + zero for b in bounds)
        )
        tangents.append(
            tuple(_dense(v.value, v.tangent, xp) + zero for v in panel) + (zero, zero)
        )

    def pieces(x, d_x, y, d_y):
        x, y = _EdgeScalar(x, d_x), _EdgeScalar(y, d_y)
        radius, b1 = r.column(), slope.column()
        numerator = u.column() + b1 * offset.column() + 2.0 * b1 * radius * y
        denominator = (
            (plane_offset.column() + 2.0 * radius * y) ** 2
            + 4.0 * squared.column() * radius**2 * x * y
        ).root(xp)
        return (numerator.value, denominator.value), (
            numerator.tangent,
            denominator.tangent,
        )

    _, tangent = _graded_residual_tangent(
        tuple(values),
        tuple(tangents),
        pieces,
        edge.nodes,
        xp,
        weight=weight,
        d_weight=(None if weight is None else _dense_range(weight, d_weight, xp)),
    )
    return edge._second_residual(vertex), tangent


class _EdgeReductionTangent:
    """Common differentiated contractions for the three explicit edge formulas."""

    def __init__(self, edge, d_edge, vertex, d_vertex):
        self.edge, self.vertex, self.d_vertex = edge, vertex, d_vertex
        self.d_edge = d_edge
        self.r = _EdgeScalar(edge.radius, d_edge["radius"])
        self.u = _EdgeScalar(vertex.level, d_vertex["level"])
        self.b = _EdgeScalar(edge.slope, d_edge["slope"])
        self.a = _EdgeScalar(vertex.span, d_vertex["span"])
        self.axial = _EdgeScalar(edge.axial_slope, d_edge["axial_slope"])
        self.squared = _EdgeScalar(edge.squared_slope, d_edge["squared_slope"])
        self.r1 = _EdgeScalar(edge.plane_radius_value, d_edge["plane_radius_value"])
        self.offset = _EdgeScalar(edge.plane_offset, d_edge["plane_offset"])
        self.cosine = vertex.cosine, d_vertex["cosine"]
        self.plane_radius = edge.plane_radius, d_edge["plane_radius"]
        self.plane_squared = edge.plane_squared, d_edge["plane_squared"]
        self.gamma = _edge_range(
            [],
            self.u + self.b * _EdgeScalar(vertex.offset, d_vertex["offset"]),
            self.u + self.b * _EdgeScalar(vertex.radius_sum, d_vertex["radius_sum"]),
        )
        self.plane = _channel_split_tangent(
            vertex.channel,
            edge.plane_squared,
            _dense_range(edge.plane_squared, d_edge["plane_squared"], edge.xp),
            vertex.moments,
            d_vertex["moments"],
            vertex.parameter,
            d_vertex["parameter"],
            vertex.parameter_complement,
            d_vertex["parameter_complement"],
            edge.xp,
        )
        self.residual = _EdgeScalar(
            *_second_residual_tangent(edge, d_edge, vertex, d_vertex)
        )
        self.derivative = _edge_product(
            self.gamma, (edge.edge_slope, d_edge["edge_slope"])
        )
        numerator = _edge_range(
            [-4.0 * self.b * self.r * self.r],
            self.u * self.offset,
            self.u * (self.r1 + self.r),
        )
        self.arctan_slope = _edge_range(
            [],
            -2.0 * self.u + 4.0 * self.b * self.r,
            -2.0 * self.u - 4.0 * self.b * self.r,
        )
        self.over_ring = _edge_product(
            numerator, (_RING_SLOPE_OVER_RADIUS_SQUARED, ([], None, None))
        )
        self.over_plane = _edge_product(
            numerator, (edge.edge_slope_over_radius, d_edge["edge_slope_over_radius"])
        )

    def constant(self, value):
        value = _EdgeScalar.lift(value) * self.vertex.one
        return _edge_range([], value, value)

    def plain(self, term):
        series, d_series = _across_the_range_tangent(*term)
        return _EdgeScalar(
            *_contract_tangent(
                series, d_series, self.vertex.moments, self.d_vertex["moments"]
            )
        )

    def root(self, term, *, stable=False):
        return _EdgeScalar(
            *_vertex_against_root_tangent(
                self.vertex, self.d_vertex, *term, stable=stable
            )
        )

    def across(self, term, split):
        factors, poles, _ = split[0]
        d_factors, d_poles, _ = split[1]
        return _EdgeScalar(
            *_across_tangent(
                term[0],
                _dense_range(*term, self.edge.xp),
                factors,
                d_factors,
                poles,
                d_poles,
                self.vertex.moments,
                self.d_vertex["moments"],
                xp=self.edge.xp,
            )
        )

    def second(self, term, *, padded=False, stable=False):
        series, d_series = _across_the_range_tangent(*term)
        if padded:
            series = series + [0.0 * self.vertex.one] * 4
            d_series = _series_list(series[: len(series) - 4], d_series) + [None] * 4
            weight = [_EdgeScalar(v, d) for v, d in zip(series, d_series, strict=True)]
            primitive = [
                0.5 * weight[1] + weight[3] / 6.0,
                0.5 * weight[2],
                weight[3] / 3.0,
            ]
            core = _sine_squared_times_tangent(
                [v.value for v in primitive], [v.tangent for v in primitive]
            )
        else:
            primitive = _oscillatory_primitive(series)
            d_primitive = _oscillatory_primitive(
                [
                    _dense(v, d, self.edge.xp)
                    for v, d in zip(series, _series_list(series, d_series), strict=True)
                ]
            )
            core = _sine_squared_times_tangent(primitive, d_primitive)
        mean = _EdgeScalar(series[0], _series_list(series, d_series)[0])
        reduced = (
            mean * self.residual
            + (2.0 * self.b * self.r / (self.axial * self.a)) * self.plain(core)
            + (0.5 / (self.axial * self.a))
            * self.across(_edge_product(core, self.derivative), self.plane)
        )

        if stable:
            weighted = _EdgeScalar(
                *_second_residual_tangent(
                    self.edge,
                    self.d_edge,
                    self.vertex,
                    self.d_vertex,
                    weight=term[0],
                    d_weight=term[1],
                )
            )
            return _edge_select(
                _edge_residual_band(self.edge), weighted, reduced, self.edge.xp
            )
        return reduced

    def arctan(self, weighting):
        xp = self.edge.xp
        at_zero = _EdgeScalar(
            0.5 * np.pi * xp.sign((self.u * (self.r1 + self.r)).value)
        )
        at_half = _edge_select(
            self.vertex.parameter_complement > 0.0,
            0.5 * np.pi * xp.sign((self.u * self.offset).value),
            _EdgeScalar(
                -xp.arctan(self.b.value), -self.b.tangent / (1.0 + self.b.value**2)
            )
            * self.vertex.one,
            xp,
        )
        primitive = [_EdgeScalar(0.0)] + [
            _EdgeScalar.lift(value) / (order + 1.0)
            for order, value in enumerate(weighting)
        ]
        upper = sum(primitive)
        lower = sum(value * (-1.0) ** order for order, value in enumerate(primitive))
        boundary = -0.5 * (lower * at_half - upper * at_zero)
        weight = _edge_range([], 0.0, 0.0)
        for coefficient in reversed(primitive):
            weight = _edge_total(
                _edge_product(weight, (_VARIABLE, ([], None, None))),
                _edge_range([], coefficient, coefficient),
            )
        ring = self.vertex.ring, (*self.d_vertex["ring"], None)
        return boundary + (0.25 / self.a) * (
            2.0 * self.plain(_edge_product(weight, self.arctan_slope))
            - self.r * self.across(_edge_product(weight, self.over_ring), ring)
            - self.across(_edge_product(weight, self.over_plane), self.plane)
        )


def _edge_integrands_tangent(edge, d_edge, vertex, d_vertex):
    """Return ``_Edge.terms`` and the derivative of each endpoint integrand."""
    c = _EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
    p, s, t = _edge_product, _edge_scaled, _edge_total
    r, b, a, a0, a02, r1 = c.r, c.b, c.a, c.axial, c.squared, c.r1
    one, outer = vertex.one, c.cosine
    flux = (
        (2.0 * a / a02) * c.root(p(outer, c.gamma))
        + 4.0
        * c.second(
            s(
                p(
                    outer,
                    t(c.plane_squared, s(p(outer, c.plane_radius), 2.0 * a02 * r)),
                ),
                0.5 / (a02 * a0),
            ),
            padded=True,
        )
        - 4.0 * r * r * c.arctan([0.0 * one, 0.0 * one, one])
    )
    radial = (4.0 * a / a02) * c.root(outer) + 4.0 * c.second(
        s(p(outer, t(c.constant(r1), s(outer, b * b * r))), -b / (a02 * a0)),
        padded=True,
    )
    vertical = (
        4.0
        * c.second(
            s(
                t(c.constant(b * b * r1), s(outer, -(2.0 * a02 - 1.0) * r)),
                1.0 / (a02 * a0),
            ),
            padded=True,
        )
        - 4.0 * r * c.arctan([one])
        - (4.0 * b / a02)
        * a
        * _EdgeScalar(vertex.root_moments[0], d_vertex["root_moments"][0])
    )
    return edge.terms(vertex), tuple(
        value.tangent for value in (flux, radial, vertical)
    )


def _edge_flux_line_moments_tangent(
    edge,
    d_edge,
    vertex,
    d_vertex,
    expansion_r,
    d_expansion_r,
    target_z_minus_expansion_z,
    d_target_z_minus_expansion_z,
):
    """Differentiate the flux line primitive and both moving expansion centres."""
    c = _EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
    weights = _flux_line_weights(
        edge,
        vertex,
        expansion_r,
        target_z_minus_expansion_z,
        differential=(d_edge, d_vertex, d_expansion_r, d_target_z_minus_expansion_z),
    )
    a = c.a

    def full_turn(root, arsinh):
        return 4.0 * a * c.root(
            _edge_product(c.cosine, root), stable=True
        ) + 4.0 * c.second(_edge_product(c.cosine, arsinh), stable=True)

    rows = tuple(full_turn(root, residual) for root, residual in weights)
    return edge.flux_line_moments(
        vertex, expansion_r, target_z_minus_expansion_z
    ), tuple(row.tangent for row in rows)


def _edge_flux_and_moment_terms_tangent(
    edge,
    d_edge,
    vertex,
    d_vertex,
    expansion_r,
    d_expansion_r,
    target_z_minus_expansion_z,
    d_target_z_minus_expansion_z,
):
    """Differentiate the three flux endpoint integrals through shared contractions."""
    c = _EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
    p, s, t = _edge_product, _edge_scaled, _edge_total
    r, u, b, a, a0, a02 = c.r, c.u, c.b, c.a, c.axial, c.squared
    outer, plane, squared, gamma = c.cosine, c.plane_radius, c.plane_squared, c.gamma
    centre = _EdgeScalar(expansion_r, d_expansion_r)
    height = _EdgeScalar(target_z_minus_expansion_z, d_target_z_minus_expansion_z)
    source = s(outer, r)
    base = (
        (2.0 * a / a02) * c.root(p(outer, gamma))
        + 4.0
        * c.second(
            s(p(outer, t(squared, s(p(outer, plane), 2.0 * a02 * r))), 0.5 / (a02 * a0))
        )
        - 4.0 * r * r * c.arctan([0.0 * vertex.one, 0.0 * vertex.one, vertex.one])
    )
    ring = vertex.ring_squared, d_vertex["ring_squared"]
    edge_radius = vertex.edge_radius, d_vertex["edge_radius"]
    sine_squared = t(ring, c.constant(-(u**2)))
    distance_squared = t(ring, p(edge_radius, edge_radius))
    vertical_root = t(
        s(p(outer, distance_squared), 1.0 / (3.0 * a02)),
        s(p(outer, p(plane, gamma)), -b / (2.0 * a02 * a02)),
        s(p(outer, p(source, plane)), 1.0 / (2.0 * a02)),
    )
    vertical_arsinh = s(
        p(
            outer,
            p(
                squared,
                t(s(plane, -b / (2.0 * a02 * a02 * a0)), s(source, -b / (2.0 * a0**3))),
            ),
        ),
        1.0,
    )
    vertical = (
        height * base
        + 4.0 * a * c.root(vertical_root)
        + 4.0 * c.second(vertical_arsinh)
    )
    radial_offset = t(s(plane, 0.5), s(source, 2.0), c.constant(-centre))
    radial_root = t(
        s(p(outer, p(radial_offset, gamma)), 1.0 / (2.0 * a02)),
        s(p(outer, distance_squared), b / (6.0 * a02)),
        s(p(outer, p(plane, gamma)), -(3.0 * b * b + 1.0) / (12.0 * a02 * a02)),
        s(p(outer, p(plane, plane)), b / (3.0 * a02 * a02)),
        s(p(outer, sine_squared), b / (6.0 * a02)),
    )
    radial_arsinh = t(
        s(p(outer, p(radial_offset, squared)), 1.0 / (2.0 * a0**3)),
        s(p(outer, p(plane, squared)), -(b * b) / (4.0 * a02 * a02 * a0)),
        s(
            p(
                outer,
                p(
                    t(p(source, t(source, c.constant(-centre))), s(sine_squared, -0.5)),
                    plane,
                ),
            ),
            1.0 / a0,
        ),
        s(
            p(outer, p(plane, t(s(p(plane, plane), b * b), s(squared, -0.5)))),
            -1.0 / (6.0 * a02 * a02 * a0),
        ),
        s(
            p(outer, p(plane, sine_squared)),
            -(b * b) / (6.0 * a0**3) + 1.0 / (6.0 * a0),
        ),
    )
    radial = (
        4.0 * a * c.root(radial_root)
        + 4.0 * c.second(radial_arsinh)
        + 4.0
        * c.arctan(
            [
                0.0 * vertex.one,
                -(r**3) / 3.0,
                r * r * centre,
                4.0 * r**3 / 3.0,
            ]
        )
    )
    return edge.flux_and_moment_terms(
        vertex, expansion_r, target_z_minus_expansion_z
    ), tuple(row.tangent for row in (base, radial, vertical))


def _edge_terms_tangent(r, z, edge, d_r, d_z, d_edge, which, nodes, *, xp=np):
    """Return the whole endpoint value and tangent, including its corner term."""
    corner_r, corner_z = edge[2:] if which else edge[:2]
    d_corner_r, d_corner_z = d_edge[2:] if which else d_edge[:2]
    vertex, d_vertex = _vertex_tangent(
        r,
        z,
        corner_r,
        corner_z,
        d_r,
        d_z,
        d_corner_r,
        d_corner_z,
        nodes,
        residual=True,
        xp=xp,
    )
    part, d_part = _edge_tangent(r, z, edge, d_r, d_z, d_edge, nodes, xp=xp)
    value, tangent = _edge_integrands_tangent(part, d_part, vertex, d_vertex)
    corner, d_corner = _arsinh_terms_tangent(vertex, d_vertex)
    return tuple(a + b for a, b in zip(value, corner, strict=True)), tuple(
        a + b for a, b in zip(tangent, d_corner, strict=True)
    )
