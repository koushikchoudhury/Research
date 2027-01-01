# 🔩 L-Bracket: Drawing → CAD → FEM

<p>
  <img src="https://img.shields.io/badge/Built%20with-Claude-D97757?style=for-the-badge&logo=anthropic&logoColor=white"/>
  <img src="https://img.shields.io/badge/FEM-Static%20%2B%20Non--linear-1f6fb4?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Solver-CalculiX-444?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Material-6061--T6-9aa0a6?style=for-the-badge"/>
</p>

![Von Mises stress map](images/l_bracket_stress_map.png)

```mermaid
flowchart LR
  A[📐 PNG drawing] --> B[🧊 Parametric CAD]
  B --> C[🔬 Linear FEM<br/>10-node tets]
  C --> D[📈 Non-linear FEM<br/>CalculiX, to 3 kN]
```

## ⚡ Key results

| | 6061-T6 | Structural steel |
|---|---:|---:|
| Peak stress @ 1 kN | **238 MPa** | 238 MPa |
| Max deflection @ 1 kN | 0.72 mm | 0.25 mm |
| Load at safety factor 2 | **580 N** | 526 N |
| First yield (non-linear) | **1,162 N** | — |
| Fillet stress concentration | 1.57 | 1.56 |
| Mass | 49.5 g | — |

<p align="center">
  <img src="images/l_bracket_3d.png" width="49%"/>
  <img src="images/l_bracket_load_charts.png" width="49%"/>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/koushikchoudhury/Research/blob/main/l-bracket-fea/test/l_bracket_fem_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" height="28"/></a>
  &nbsp;
  <a href="cad/l_bracket_6061T6.stl"><img src="https://img.shields.io/badge/🧊%20Rotate%20the%203D%20model-in%20your%20browser-2ea44f?style=for-the-badge"/></a>
</p>

## 🧪 Test it yourself

**Open in Colab** → pick material, load, thickness, fillet, mesh → **Runtime › Run all** (~1 min). Real FEM solve, no install.

Reference check (defaults, 6061-T6 at 1 kN): **≈ 238 MPa** at the fillet, **SF ≈ 1.16**.

Local: `pip install gmsh scikit-fem pyamg` then `python test/bracket_fem.py --load 800 --thickness 8 --material steel`

## 🧩 Setup

`100 × 80 × 6 mm` · `R8 inner / R3 outer fillet` · `3 × Ø8 holes` · `H1, H2 fixed` · `load on H3 (−Y)` · `54k tets, 0.5 mm at fillet` · `mesh-converged (0.02 %)`

## 📁 Files

| | |
|---|---|
| `cad/l_bracket.partdown` | Parametric CAD source |
| `cad/l_bracket_6061T6.stl` | 3D model (chamfers omitted) |
| `fem/linear_fem_setup.json` | Mesh, loads, supports, materials, all outputs |
| `fem/l_bracket_linear_results.csv` | 100 / 500 / 1,000 N, Al and steel |
| `fem/l_bracket_nonlinear_results.csv` | Elastic-plastic sweep, 1–3 kN |
| `test/l_bracket_fem_colab.ipynb` | Runnable FEM, one click in Colab |
| `test/bracket_fem.py` | Same solver, command line |

## ⚠️ Limits

Hole walls are held rigid, so stress at H1 is not reliable (bolt contact is next). Stress-strain curve is assumed. Not a certified design.

---

<sub>Designed and simulated end-to-end in conversation with <b>Claude</b> (Anthropic): drawing read, CAD built, FEM set up, solved and post-processed by the AI; engineering direction by <a href="https://github.com/koushikchoudhury">Koushik Choudhury</a>.</sub>
