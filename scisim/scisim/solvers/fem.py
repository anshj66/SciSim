"""Finite elements: linear and quadratic in one dimension, linear triangles in two."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(4)


class FEM1D:
    r"""Galerkin discretisation of :math:`-(k u')' + q u = f` on an interval.

    ``degree`` is 1 (hat functions) or 2 (hat functions plus one bubble node per element).
    Natural boundary conditions are free; prescribed values are imposed on the matrix.
    """

    def __init__(self, a, b, elements, degree=1):
        if degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        self.degree, self.elements = degree, elements
        self.nodes = np.linspace(a, b, elements * degree + 1)
        self.h = (b - a) / elements
        first = degree * np.arange(elements)[:, None]
        self.dofs = first + np.arange(degree + 1)[None, :]
        s = (_GAUSS_X + 1) / 2
        if degree == 1:
            self.N = np.stack([1 - s, s])
            self.dN = np.stack([-np.ones_like(s), np.ones_like(s)]) / self.h
        else:
            self.N = np.stack([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)])
            self.dN = np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1]) / self.h
        self.xq = self.nodes[self.dofs[:, :1]] + s[None, :] * self.h
        self.wq = _GAUSS_W / 2 * self.h

    def _matrix(self, basis, coefficient):
        c = np.broadcast_to(coefficient(self.xq) if callable(coefficient) else coefficient, self.xq.shape)
        local = np.einsum("eq,q,iq,jq->eij", c, self.wq, basis, basis)
        i = np.repeat(self.dofs, self.degree + 1, axis=1).ravel()
        j = np.tile(self.dofs, (1, self.degree + 1)).ravel()
        n = len(self.nodes)
        return sp.csr_matrix((local.ravel(), (i, j)), shape=(n, n))

    def stiffness(self, k=1.0):
        return self._matrix(self.dN, k)

    def mass(self, q=1.0):
        return self._matrix(self.N, q)

    def load(self, f):
        values = np.broadcast_to(f(self.xq) if callable(f) else f, self.xq.shape)
        F = np.zeros(len(self.nodes))
        np.add.at(F, self.dofs, np.einsum("eq,q,iq->ei", values, self.wq, self.N))
        return F

    def solve(self, f, k=1.0, q=0.0, left=("dirichlet", 0.0), right=("dirichlet", 0.0)):
        """Solve the boundary-value problem; Neumann data are the outward flux k du/dn."""
        A = (self.stiffness(k) + self.mass(q)).tolil()
        F = self.load(f)
        u, known = np.zeros(len(self.nodes)), np.zeros(len(self.nodes), dtype=bool)
        for end, (kind, value) in ((0, left), (-1, right)):
            if kind == "dirichlet":
                known[end], u[end] = True, value
            else:
                F[end] += value
        A, free = A.tocsr(), ~known
        u[free] = spla.spsolve(A[free][:, free].tocsc(), F[free] - A[free][:, known] @ u[known])
        return u

    def evaluate(self, u):
        """Value and derivative at the quadrature points."""
        local = u[self.dofs]
        return local @ self.N, local @ self.dN

    def errors(self, u, exact, dexact):
        """L2 error and H1 seminorm error against an exact solution."""
        v, dv = self.evaluate(u)
        return (
            float(np.sqrt(((v - exact(self.xq)) ** 2 @ self.wq).sum())),
            float(np.sqrt(((dv - dexact(self.xq)) ** 2 @ self.wq).sum())),
        )


@dataclass
class TriMesh:
    """Triangulation with named boundary node sets and boundary edges."""

    nodes: np.ndarray
    triangles: np.ndarray
    boundary: dict = field(default_factory=dict)  # name -> node indices along the boundary part

    @property
    def areas(self):
        p = self.nodes[self.triangles]
        return 0.5 * (
            (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
        )


def _split_quads(index):
    a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])


def rectangle_mesh(nx, ny, Lx=1.0, Ly=1.0) -> TriMesh:
    """``nx`` by ``ny`` cells, each cut into two triangles."""
    X, Y = np.meshgrid(np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1), indexing="ij")
    index = np.arange(X.size).reshape(X.shape)
    return TriMesh(
        np.stack([X.ravel(), Y.ravel()], axis=1),
        _split_quads(index),
        {"left": index[0], "right": index[-1], "bottom": index[:, 0], "top": index[:, -1]},
    )


def annulus_mesh(r_in, r_out, n_r, n_phi) -> TriMesh:
    """Ring between two circles: a shape finite differences on a square grid handle badly."""
    r = r_in * (r_out / r_in) ** np.linspace(0, 1, n_r + 1)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    R, P = np.meshgrid(r, phi, indexing="ij")
    index = np.arange(R.size).reshape(R.shape)
    wrapped = np.concatenate([index, index[:, :1]], axis=1)
    return TriMesh(
        np.stack([(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()], axis=1),
        _split_quads(wrapped),
        {"inner": wrapped[0], "outer": wrapped[-1]},
    )


class FEM2D:
    r"""Linear triangles for :math:`-\nabla\cdot(k\nabla u) = f`."""

    # three-point rule, exact for quadratics
    _BARY = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])

    def __init__(self, mesh: TriMesh):
        self.mesh = mesh
        p = mesh.nodes[mesh.triangles]
        self.area = np.abs(mesh.areas)
        if np.any(self.area <= 0):
            raise ValueError("the mesh has degenerate triangles")
        e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)
        self.grads = np.stack([-e[..., 1], e[..., 0]], axis=2) / (2 * mesh.areas)[:, None, None]
        self.quad = np.einsum("qi,tid->tqd", self._BARY, p)

    def _assemble(self, local):
        tri, n = self.mesh.triangles, len(self.mesh.nodes)
        i, j = np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel()
        return sp.csr_matrix((local.ravel(), (i, j)), shape=(n, n))

    def stiffness(self, k=1.0):
        kq = np.broadcast_to(k(self.quad[..., 0], self.quad[..., 1]) if callable(k) else k, self.quad.shape[:2]).mean(
            axis=1
        )
        return self._assemble(np.einsum("t,tid,tjd->tij", kq * self.area, self.grads, self.grads))

    def mass(self):
        return self._assemble(self.area[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3)))

    def load(self, f):
        fq = np.broadcast_to(f(self.quad[..., 0], self.quad[..., 1]) if callable(f) else f, self.quad.shape[:2])
        F = np.zeros(len(self.mesh.nodes))
        np.add.at(F, self.mesh.triangles, np.einsum("tq,qi,t->ti", fq, self._BARY, self.area / 3))
        return F

    def solve(self, f=0.0, dirichlet=None, neumann=None, k=1.0):
        """``dirichlet`` and ``neumann`` map boundary names to values (constant or function of x, y)."""
        A, F = self.stiffness(k), self.load(f)
        n = len(self.mesh.nodes)
        u, known = np.zeros(n), np.zeros(n, dtype=bool)

        def values(g, idx):
            xy = self.mesh.nodes[idx]
            return np.broadcast_to(g(xy[:, 0], xy[:, 1]) if callable(g) else g, len(idx)).astype(float)

        for name, g in (neumann or {}).items():
            idx = self.mesh.boundary[name]
            gv = values(g, idx)
            length = np.linalg.norm(np.diff(self.mesh.nodes[idx], axis=0), axis=1)
            np.add.at(F, idx[:-1], length * (2 * gv[:-1] + gv[1:]) / 6)
            np.add.at(F, idx[1:], length * (gv[:-1] + 2 * gv[1:]) / 6)
        for name, g in (dirichlet or {}).items():
            idx = self.mesh.boundary[name]
            u[idx], known[idx] = values(g, idx), True
        if not known.any():
            raise ValueError("prescribe the value on at least one boundary part")
        free = ~known
        u[free] = spla.spsolve(A[free][:, free].tocsc(), F[free] - A[free][:, known] @ u[known])
        return u

    def energy(self, u, k=1.0) -> float:
        """Dirichlet energy, one half of the integral of k |grad u|^2."""
        return 0.5 * float(u @ (self.stiffness(k) @ u))

    def errors(self, u, exact, grad=None):
        local = u[self.mesh.triangles]
        diff = local @ self._BARY.T - exact(self.quad[..., 0], self.quad[..., 1])
        l2 = float(np.sqrt((diff**2 * self.area[:, None] / 3).sum()))
        if grad is None:
            return l2, None
        gu = np.einsum("ti,tid->td", local, self.grads)
        gx, gy = grad(self.quad[..., 0], self.quad[..., 1])
        d2 = (gu[:, None, 0] - gx) ** 2 + (gu[:, None, 1] - gy) ** 2
        return l2, float(np.sqrt((d2 * self.area[:, None] / 3).sum()))
