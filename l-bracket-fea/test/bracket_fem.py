"""L-bracket linear static FEM: gmsh geometry + mesh, scikit-fem solve (10-node tetrahedra).

H1 and H2 hole walls fixed, cosine bearing load on the lower half of H3 in -Y.
Usage:  python bracket_fem.py --load 1000 --thickness 6 --material al
"""
import argparse
import numpy as np
import gmsh
import scipy.sparse.linalg as spla
import pyamg
from skfem import MeshTet, ElementVector, ElementTetP2, Basis, FacetBasis, asm, condense, solve, LinearForm
from skfem.models.elasticity import linear_elasticity, lame_parameters

MATERIALS = {  # E (MPa), Poisson, yield (MPa), density (g/mm3)
    "al": dict(name="6061-T6 aluminium", E=68900., nu=0.33, Sy=276., rho=2.70e-3),
    "steel": dict(name="Structural steel", E=200000., nu=0.30, Sy=250., rho=7.85e-3),
}


def build_mesh(t=6.0, L=100., H=80., W1=20., W2=20., d=8., inset=10., r_in=8., r_out=3., h_glob=2.0, h_loc=0.75):
    """Return node coordinates (n, 3), tetrahedra (m, 4) and volume (mm3)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("l_bracket")
    occ = gmsh.model.occ
    a = occ.addBox(0, 0, 0, L, W1, t)
    b = occ.addBox(0, 0, 0, W2, H, t)
    occ.fuse([(3, a)], [(3, b)])
    occ.removeAllDuplicates()
    occ.synchronize()
    v = gmsh.model.getEntities(3)[0][1]

    def vedge(x, y):  # the z-parallel edge at corner (x, y)
        for dim, tag in gmsh.model.getEntities(1):
            bb = gmsh.model.getBoundingBox(dim, tag)
            if (abs(bb[0] - x) < 1e-6 and abs(bb[3] - x) < 1e-6 and abs(bb[1] - y) < 1e-6
                    and abs(bb[4] - y) < 1e-6 and bb[5] - bb[2] > t - 1e-6):
                return tag
        raise RuntimeError(f"no vertical edge at {(x, y)}")

    vol = occ.fillet([v], [vedge(W2, W1)], [r_in], removeVolume=True)
    occ.synchronize()
    v = vol[0][1]
    outer = [(0, 0), (L, 0), (L, W1), (W2, H), (0, H)]
    vol = occ.fillet([v], [vedge(*p) for p in outer], [r_out], removeVolume=True)
    occ.synchronize()
    v = vol[0][1]
    holes = [(inset, inset), (inset, H - inset), (L - inset, inset)]
    cyl = [(3, occ.addCylinder(x, y, -1, 0, 0, t + 2, d / 2)) for x, y in holes]
    out, _ = occ.cut([(3, v)], cyl)
    occ.synchronize()
    volume = occ.getMass(3, out[0][1])

    near = []  # hole walls and the internal fillet get the fine mesh
    for dim, tag in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(dim, tag)
        if bb[5] - bb[2] < t - 1e-6:
            continue
        cx, cy = (bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2
        is_hole = any(np.hypot(cx - x, cy - y) < 1e-3 for x, y in holes)
        is_fillet = (W2 - 1e-6 <= bb[0] and bb[3] <= W2 + r_in + 1e-6 and W1 - 1e-6 <= bb[1]
                     and bb[4] <= W1 + r_in + 1e-6 and bb[3] - bb[0] > 1 and bb[4] - bb[1] > 1)
        if is_hole or is_fillet:
            near.append(tag)
    f1 = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", near)
    f2 = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f2, "InField", f1)
    for k, val in (("SizeMin", h_loc), ("SizeMax", h_glob), ("DistMin", 1.0), ("DistMax", 6.0)):
        gmsh.model.mesh.field.setNumber(f2, k, val)
    gmsh.model.mesh.field.setAsBackgroundMesh(f2)
    for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(k, 0)
    gmsh.model.mesh.generate(3)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    P = coords.reshape(-1, 3)
    idx = np.zeros(int(tags.max()) + 1, int)
    idx[tags.astype(int)] = np.arange(len(tags))
    _, conn = gmsh.model.mesh.getElementsByType(4)
    T = idx[conn.reshape(-1, 4).astype(int)]
    gmsh.finalize()
    used = np.unique(T)
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    return P[used], remap[T], volume


def solve_bracket(P, T, load_N=1000., E=68900., nu=0.33, t=6.0, H=80., L=100., inset=10., d=8.):
    """Solve and return mesh, displacement and nodal von Mises stress."""
    m = MeshTet(P.T.copy(), T.T.copy())
    e = ElementVector(ElementTetP2())
    ib = Basis(m, e, intorder=4)
    lam, mu = lame_parameters(E, nu)
    K = asm(linear_elasticity(lam, mu), ib)
    r = d / 2

    def on_hole(x, y):  # facet midpoints of a chord sit just inside the radius
        return lambda X: np.abs(np.hypot(X[0] - x, X[1] - y) - r) < 0.15

    fixed = np.concatenate([m.facets_satisfying(on_hole(inset, inset)),
                            m.facets_satisfying(on_hole(inset, H - inset))])
    loaded = m.facets_satisfying(on_hole(L - inset, inset))
    fb = FacetBasis(m, e, facets=loaded, intorder=4)
    p0 = load_N / (r * t * np.pi / 2)  # peak of the cosine pressure; resultant = load_N
    cx, cy = L - inset, inset

    @LinearForm
    def bearing(v, w):
        dx, dy = w.x[0] - cx, w.x[1] - cy
        rr = np.sqrt(dx ** 2 + dy ** 2)
        c = np.clip(-dy / rr, 0, None)  # cosine from -Y, zero on the upper half
        return p0 * c * (dx / rr * v[0] + dy / rr * v[1])

    f = asm(bearing, fb)
    comp = np.zeros(ib.N, int)
    for k in range(3):
        comp[ib.nodal_dofs[k]] = k
        comp[ib.edge_dofs[k]] = k
    f *= load_N / -f[comp == 1].sum()  # faceted hole: scale so the resultant is exactly load_N
    D = ib.get_dofs(fixed).all()
    I = ib.complement_dofs(D)

    def amg_solve(A, b):  # conjugate gradients, smoothed-aggregation AMG with rigid-body modes
        X, c = ib.doflocs[:, I], comp[I]
        B = np.zeros((len(I), 6))
        for k in range(3):
            B[c == k, k] = 1
        B[c == 0, 3], B[c == 1, 3] = -X[1, c == 0], X[0, c == 1]
        B[c == 1, 4], B[c == 2, 4] = -X[2, c == 1], X[1, c == 2]
        B[c == 2, 5], B[c == 0, 5] = -X[0, c == 2], X[2, c == 0]
        ml = pyamg.smoothed_aggregation_solver(A.tocsr(), B=B, symmetry="hermitian")
        x, info = spla.cg(A, b, M=ml.aspreconditioner(), rtol=1e-9, maxiter=500)
        if info:
            raise RuntimeError(f"CG did not converge ({info})")
        return x

    u = solve(*condense(K, f, D=D), solver=amg_solve)

    # stress at each tetrahedron's corners, then averaged at the nodes
    Xv = np.array([[0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    vb = Basis(m, e, quadrature=(Xv, np.full(4, 1 / 24)))
    G = vb.interpolate(u).grad  # (3, 3, elements, 4)
    eps = 0.5 * (G + G.transpose(1, 0, 2, 3))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    s = 2 * mu * eps
    for i in range(3):
        s[i, i] += lam * tr
    vm = np.sqrt(0.5 * ((s[0, 0] - s[1, 1]) ** 2 + (s[1, 1] - s[2, 2]) ** 2 + (s[2, 2] - s[0, 0]) ** 2)
                 + 3 * (s[0, 1] ** 2 + s[1, 2] ** 2 + s[0, 2] ** 2))
    acc = np.zeros(m.nvertices)
    cnt = np.zeros(m.nvertices)
    np.add.at(acc, m.t.T, vm)
    np.add.at(cnt, m.t.T, 1)
    vm_nodal = acc / cnt
    disp = np.sqrt(sum(u[ib.nodal_dofs[i]] ** 2 for i in range(3)))
    return m, u, ib, vm_nodal, disp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", type=float, default=1000.)
    ap.add_argument("--thickness", type=float, default=6.)
    ap.add_argument("--r_in", type=float, default=8.)
    ap.add_argument("--material", choices=MATERIALS, default="al")
    ap.add_argument("--mesh", type=float, default=0.75, help="element size at the holes and fillet (mm)")
    a = ap.parse_args()
    mat = MATERIALS[a.material]
    P, T, V = build_mesh(t=a.thickness, r_in=a.r_in, h_loc=a.mesh)
    m, u, ib, vm, disp = solve_bracket(P, T, a.load, mat["E"], mat["nu"], t=a.thickness)
    fillet = (P[:, 0] > 19) & (P[:, 0] < 30) & (P[:, 1] > 19) & (P[:, 1] < 30)
    s_f = vm[fillet].max()
    print(f"{mat['name']}, {a.thickness} mm, R{a.r_in}, {a.load:.0f} N at H3, {len(T)} tetrahedra")
    print(f"  fillet von Mises  {s_f:.1f} MPa")
    print(f"  max deformation   {disp.max():.3f} mm")
    print(f"  safety factor     {mat['Sy'] / s_f:.2f}  (load for SF 2: {a.load * mat['Sy'] / s_f / 2:.0f} N)")
    print(f"  mass              {V * mat['rho']:.1f} g")


if __name__ == "__main__":
    main()
