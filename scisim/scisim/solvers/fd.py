"""Finite-difference stencils, matrices and elliptic solvers."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def fd_weights(x0, nodes, derivative) -> np.ndarray:
    """Finite-difference weights on arbitrary nodes (Fornberg's algorithm, 1988)."""
    nodes = np.asarray(nodes, dtype=float)
    n, m = len(nodes), derivative
    if n <= m:
        raise ValueError("need more nodes than the derivative order")
    C = np.zeros((n, m + 1))
    C[0, 0] = 1.0
    c1, c4 = 1.0, nodes[0] - x0
    for i in range(1, n):
        mn = min(i, m)
        c2, c5, c4 = 1.0, c4, nodes[i] - x0
        for j in range(i):
            c3 = nodes[i] - nodes[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    C[i, k] = c1 * (k * C[i - 1, k - 1] - c5 * C[i - 1, k]) / c2
                C[i, 0] = -c1 * c5 * C[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                C[j, k] = (c4 * C[j, k] - k * C[j, k - 1]) / c3
            C[j, 0] = c4 * C[j, 0] / c3
        c1 = c2
    return C[:, m]


def central_weights(derivative=2, accuracy=2) -> np.ndarray:
    """Centred stencil on a unit grid, e.g. (1, -2, 1)."""
    half = (derivative + 1) // 2 + accuracy // 2 - 1
    return fd_weights(0.0, np.arange(-half, half + 1), derivative)


def diff_matrix(n, h, derivative=2, accuracy=2, bc="dirichlet") -> sp.csr_matrix:
    """Derivative matrix on ``n`` equally spaced unknowns.

    ``dirichlet``: the unknowns are interior points and the function vanishes at both
    walls; stencils reaching past a wall use the odd mirror image, which keeps the
    matrix symmetric for even derivatives. ``periodic``: the grid wraps round.
    ``one-sided``: the unknowns include the end points, with skewed stencils there.
    """
    w = central_weights(derivative, accuracy) / h**derivative
    half = len(w) // 2
    rows, cols, vals = [], [], []
    if bc == "one-sided":
        size = derivative + accuracy
        for i in range(n):
            if half <= i < n - half:
                idx, ww = np.arange(i - half, i + half + 1), w
            else:
                start = min(max(i - half, 0), n - size) if i < half else n - size
                idx = np.arange(start, start + size)
                ww = fd_weights(i, idx, derivative) / h**derivative
            rows += [i] * len(idx)
            cols += idx.tolist()
            vals += list(ww)
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    i = np.arange(n)
    for k in range(-half, half + 1):
        j = i + k
        v = np.full(n, w[k + half])
        if bc == "periodic":
            j = j % n
        elif bc == "dirichlet":  # walls sit at index -1 and n
            low, high = j < -1, j > n
            j = np.where(low, -2 - j, np.where(high, 2 * n - j, j))
            v = np.where(low | high, -v, v)
        else:
            raise ValueError(f"unknown boundary condition {bc!r}")
        keep = (j >= 0) & (j < n)
        rows.append(i[keep])
        cols.append(j[keep])
        vals.append(v[keep])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


class PoissonProblem2D:
    r"""Solve :math:`-\nabla^2\phi = s` on a rectangle with the five-point stencil.

    ``sides`` maps ``left, right, bottom, top`` to ``("dirichlet", value)`` or
    ``("neumann", outward derivative)``; a value may be an array along that side.
    ``fixed`` is an optional mask of interior nodes (electrodes) held at ``fixed_value``.
    """

    def __init__(self, nx, ny, Lx=1.0, Ly=1.0, sides=None, source=None, fixed=None, fixed_value=None):
        self.nx, self.ny, self.Lx, self.Ly = nx, ny, Lx, Ly
        self.x, self.y = np.linspace(0, Lx, nx), np.linspace(0, Ly, ny)
        self.hx, self.hy = Lx / (nx - 1), Ly / (ny - 1)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.sides = {s: ("dirichlet", 0.0) for s in ("left", "right", "bottom", "top")} | (sides or {})
        self.source = np.zeros((nx, ny)) if source is None else np.broadcast_to(source, (nx, ny)).astype(float)
        self.known = np.zeros((nx, ny), dtype=bool)
        self.value = np.zeros((nx, ny))
        for side, (kind, val) in self.sides.items():
            if kind == "dirichlet":
                sl = self._side(side)
                self.known[sl] = True
                self.value[sl] = val
        if fixed is not None:
            self.known |= fixed
            self.value = np.where(fixed, fixed_value, self.value)
        if not self.known.any():
            raise ValueError(
                "at least one side or electrode must have a prescribed value, otherwise the solution is not unique"
            )

    @staticmethod
    def _side(side):
        return {
            "left": (0, slice(None)),
            "right": (-1, slice(None)),
            "bottom": (slice(None), 0),
            "top": (slice(None), -1),
        }[side]

    def assemble(self):
        nx, ny = self.nx, self.ny
        index = np.arange(nx * ny).reshape(nx, ny)
        rhs = self.source.copy()
        rows, cols, vals = [], [], []
        diag = np.full((nx, ny), 2 / self.hx**2 + 2 / self.hy**2)
        for axis, h, low, high in ((0, self.hx, "left", "right"), (1, self.hy, "bottom", "top")):
            for shift, side, opposite in ((-1, low, high), (1, high, low)):
                nb = np.roll(index, -shift, axis=axis)
                edge = np.zeros((nx, ny), dtype=bool)
                edge[self._side(side)] = True
                inner = np.roll(index, shift, axis=axis)  # mirror node for a Neumann side
                target = np.where(edge, inner, nb)
                rows.append(index.ravel())
                cols.append(target.ravel())
                vals.append(np.full(nx * ny, -1 / h**2))
                kind, g = self.sides[side]
                if kind == "neumann":  # ghost value: u_ghost = u_mirror + 2 h g
                    rhs[self._side(side)] += 2 * np.asarray(g) / h
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny,) * 2)
        A = A + sp.diags(diag.ravel())
        return A.tocsr(), rhs

    def solve(self) -> np.ndarray:
        """Direct sparse solution, returned on the full grid ``(nx, ny)``."""
        A, rhs = self.assemble()
        known, u = self.known.ravel(), self.value.ravel().copy()
        free = ~known
        b = rhs.ravel()[free] - A[free][:, known] @ u[known]
        u[free] = spla.spsolve(A[free][:, free].tocsc(), b)
        return u.reshape(self.nx, self.ny)

    def residual(self, u) -> float:
        """Largest residual of the discrete equations at the unknown nodes."""
        A, rhs = self.assemble()
        r = (A @ u.ravel() - rhs.ravel())[~self.known.ravel()]
        return float(np.max(np.abs(r))) / float(np.max(np.abs(A.diagonal())) * (np.max(np.abs(u)) or 1.0))

    def iterate(self, method="sor", tol=1e-8, max_iter=50_000, omega=None):
        """Jacobi, Gauss-Seidel (red-black) or SOR; returns the solution and residual history.

        Only for equal spacing and prescribed values on all four sides.
        """
        if any(kind != "dirichlet" for kind, _ in self.sides.values()) or not np.isclose(self.hx, self.hy):
            raise ValueError("the iterative solvers need square cells and prescribed boundary values")
        u, free = self.value.copy(), ~self.known
        f = self.hx**2 * self.source
        parity = np.add.outer(np.arange(self.nx), np.arange(self.ny)) % 2
        colours = [free] if method == "jacobi" else [free & (parity == 0), free & (parity == 1)]
        if omega is None:
            omega = 2 / (1 + np.sin(np.pi / (max(self.nx, self.ny) - 1))) if method == "sor" else 1.0
        history = []
        for _ in range(max_iter):
            change = 0.0
            for mask in colours:
                avg = np.zeros_like(u)
                avg[1:-1, 1:-1] = 0.25 * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] + f[1:-1, 1:-1])
                delta = omega * (avg - u)[mask]
                u[mask] += delta
                change = max(change, float(np.max(np.abs(delta))))
            history.append(change)
            if change < tol:
                break
        return u, np.array(history)


def gradient(u, hx, hy):
    """Second-order gradient on a grid, one-sided at the edges."""
    return np.gradient(u, hx, hy, edge_order=2)
