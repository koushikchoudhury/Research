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

**Open a part → click what holds it → click what loads it → Run simulation.** Nothing to install. Your file never leaves your device.

```mermaid
flowchart LR
  A[📦 STEP or STL] --> B[🕸️ Mesh<br/>Gmsh, 10-node tets]
  B --> C[🔬 Solve<br/>own C solver in WebAssembly]
  C --> D[📊 Stress, safety factor,<br/>deformation, reactions]
  C -. many small faces .-> B
```

A part with many holes, fillets or teeth is solved twice: a coarser run finds the stressed places, then only those get the fine mesh.

## 🧪 Ready-made parts

| Part | Load | Peak stress* |
|---|---|---:|
| ⚙️ [Spur gear, 13 teeth](samples/spur_gear.step) | 1,000 N near one tooth's tip | 67 MPa, at the tooth root |
| 🥚 [Camshaft, tangent cam](samples/tangent_camshaft.step) | 1,000 N on the cam's nose | 6 MPa |
| 🔩 [Pipe flange](samples/flange.step) | 3,000 N sideways | 45 MPa |
| 📏 [Stepped shaft](samples/shaft.step) | 1,000 N at the end | 133 MPa |
| 📐 [Angle bracket](samples/angle_bracket.step) | 600 N | sharp corner, no true peak |

<sub>* Away from supports, where a rigid hold gives a false peak. Loads are examples.</sub>

## ✅ Checked against CalculiX

Same mesh and loads in both solvers. These are test loads, not the ones in the table above.

| | This solver | CalculiX |
|---|---:|---:|
| Angle bracket, linear | 419.97 MPa | 419.97 MPa |
| Pipe flange, linear | 62.21 MPa | 62.21 MPa |
| Stepped shaft, linear | 149.11 MPa | 149.11 MPa |
| Angle bracket, non-linear at 1.6× load | 352.1 MPa | 351.8 MPa |

The gear and camshaft were not run in CalculiX. On both, a finer mesh changed the peak by less than 1%.

## 📏 Limits

`1 part` · `300 mm` · `500 faces` · `10 MB` · `150,000 nodes linear` · `100,000 non-linear`

Over a limit, the page says which one and suggests a size. **Not covered:** two gears in mesh, contact, bolts, buckling, fatigue, impact. These are estimates, so have someone qualified check a design before it is used.

## 🛠️ Build

```bash
npm install && npm run build && npm start   # needs Node 18+ and clang
```

| File | What |
|---|---|
| [`src/fem.c`](src/fem.c) | Solver: conjugate gradients with algebraic multigrid, J2 plasticity |
| [`src/model.mjs`](src/model.mjs) | Opens the part, meshes it, applies supports and loads |
| [`src/app.js`](src/app.js) | Page, 3D view and results |
| [`build.mjs`](build.mjs) | Build, and every change made to Gmsh |

## 📜 Licence

[GPL-3.0-or-later](LICENSE), because the page includes [Gmsh](https://gmsh.info), with Open CASCADE (LGPL-2.1), in its [WebAssembly build 0.4.0](https://github.com/loumalouomega/GMSH-JS/tree/v0.4.0) (source there), changed to run on one thread.
