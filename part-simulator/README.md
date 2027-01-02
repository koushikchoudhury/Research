# ⚙️ Part Stress Simulator

<p>
  <img src="https://img.shields.io/badge/Built%20with-Claude-D97757?style=for-the-badge&logo=anthropic&logoColor=white"/>
  <img src="https://img.shields.io/badge/Opens-STEP%20%2B%20STL-1f6fb4?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/FEM-Linear%20%2B%20Non--linear-444?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Licence-GPL--3.0-2ea44f?style=for-the-badge"/>
</p>

<p align="center">
  <a href="https://koushikchoudhury.github.io/Research/part-simulator/"><img src="https://img.shields.io/badge/▶%20Run%20it%20in%20your%20browser-1b64be?style=for-the-badge"/></a>
</p>

[![Stress on a spur gear tooth](images/preview.png)](https://koushikchoudhury.github.io/Research/part-simulator/)

**Open a part, or change the dimensions of a ready-made one → click what holds it → click what loads it → Run simulation.** Nothing to install. Your file never leaves your device.

```mermaid
flowchart LR
  A[📦 STEP or STL] --> B[🕸️ Mesh<br/>Gmsh, 4 element types]
  P[📐 Ready-made part<br/>with your dimensions] --> B
  B --> C[🔬 Solve<br/>own C solver in WebAssembly]
  C --> D[📊 Stress, safety factor,<br/>deformation, reactions]
  C -. many small faces .-> B
```

A part with many holes, fillets or teeth is solved twice: a coarser run finds the stressed places, then only those get the fine mesh.

## 📐 Ready-made parts

Every dimension has a slider, a number box and its range. The range follows the other sizes, so the shape always stays valid.

| Part | Dimensions you can change | Load at the start | Peak stress* |
|---|---|---|---:|
| ⚙️ Spur gear | teeth 10–40, module, face width, bore, pressure angle, profile shift, root fillet | 1,000 N near one tooth's tip | 66 MPa |
| 🥚 Camshaft, tangent cam | base circle, nose, lift, cam width, fillet, shaft, bearings, drive end | 1,000 N on the nose | 6 MPa |
| 🔩 Pipe flange | diameter, thickness, hub, height, bore, fillet, bolt circle, number and size of holes | 3,000 N sideways | 46 MPa |
| 📏 Stepped shaft | three diameters and lengths, fillet, keyway | 1,000 N at the end | 135 MPa |
| 📐 Angle bracket with rib | lengths, thickness, rib, holes, inside radius | 600 N | 156 MPa |

<sub>* At the starting dimensions, with 10-node tetrahedra, away from supports. Loads are examples. To try an upload, use a file from [`samples/`](samples).</sub>

## 🕸️ Mesh types

Same shaft, same 1,000 N, sizes set by the page. With finer 10-node and 20-node meshes the peak is about 137 MPa.

| Type | Peak stress | Nodes | Good for |
|---|---:|---:|---|
| **10-node tetrahedra** | 135 MPa | 52,636 | most parts |
| 4-node tetrahedra | 119 MPa | 12,246 | a quick first look, reads low |
| 20-node bricks | 131 MPa | 92,249 | a second opinion |
| 8-node bricks | 125 MPa | 59,451 | small sizes only, reads low |

Bricks are made by splitting each tetrahedron into four, so they fit any shape.

## ✅ Checked against CalculiX

Same mesh and loads in both solvers. These are test loads, not the ones in the table above.

| 10-node tetrahedra, peak stress | This solver | CalculiX |
|---|---:|---:|
| Angle bracket, linear | 419.97 MPa | 419.97 MPa |
| Pipe flange, linear | 62.21 MPa | 62.21 MPa |
| Stepped shaft, linear | 149.11 MPa | 149.11 MPa |
| Angle bracket, non-linear at 1.6× load | 352.1 MPa | 351.8 MPa |

| Angle bracket, largest deformation | This solver | CalculiX |
|---|---:|---:|
| 4-node tetrahedra | 0.5382 mm | 0.5382 mm |
| 10-node tetrahedra | 0.8630 mm | 0.8630 mm |
| 20-node bricks | 0.8753 mm | 0.8753 mm |
| 8-node bricks | 0.8401 mm | 0.8137 mm |
| 20-node bricks, non-linear at 1.6× load | 1.4879 mm | 1.4883 mm |

The 8-node brick here uses another formula than CalculiX's C3D8 and is softer, which is nearer to the 20-node answer. The gear and camshaft were not run in CalculiX.

## 📏 Limits

`1 part` · `300 mm` · `500 faces` · `10 MB` · `150,000 nodes linear` · `100,000 non-linear` (bricks: `300,000` and `150,000`)

Over a limit, the page says which one and what to change. 20-node bricks can be too many for a gear. **Not covered:** two gears in mesh, contact, bolts, buckling, fatigue, impact. These are estimates, so have someone qualified check a design before it is used.

## 🛠️ Build

```bash
npm install && npm run build && npm start   # needs Node 18+ and clang
```

| File | What |
|---|---|
| [`src/fem.c`](src/fem.c) | Solver: conjugate gradients with algebraic multigrid, J2 plasticity |
| [`src/model.mjs`](src/model.mjs) | Opens the part, meshes it, applies supports and loads |
| [`src/parts.cjs`](src/parts.cjs), [`src/makeparts.mjs`](src/makeparts.mjs) | Ready-made parts: dimensions, ranges and shapes |
| [`src/app.js`](src/app.js) | Page, 3D view and results |
| [`build.mjs`](build.mjs) | Build, and every change made to Gmsh |

## 📜 Licence

[GPL-3.0-or-later](LICENSE), because the page includes [Gmsh](https://gmsh.info), with Open CASCADE (LGPL-2.1), in its [WebAssembly build 0.4.0](https://github.com/loumalouomega/GMSH-JS/tree/v0.4.0) (source there), changed to run on one thread.
