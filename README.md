# 🔀 Binary × Binary AND Logic Visualizer

An interactive simulator that demonstrates how **AND logic between two binary variables** is linearized and solved using Mixed-Integer Linear Programming (MILP).

Built with **Pyomo**, **CBC solver**, and **Streamlit**.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://milp-and-logic-visualizer-hoypx7fxhhnwwad4kojkge.streamlit.app/)

---

## 🎯 What This App Teaches

In mathematical optimization, we often need to express logical conditions such as:

> *"Product 2 can only be produced if **both** Product 1's line is active AND Product 2's own switch is ON."*

This is an **AND condition** between two binary variables ($b_1$ and $b_2$).  
Writing it directly as $z = b_1 \times b_2$ is **non-linear** and cannot be handled by standard LP/MILP solvers.

This app shows how to linearize it using **3 linear inequalities** and an auxiliary variable $z$:

$$z \le b_1, \quad z \le b_2, \quad z \ge b_1 + b_2 - 1$$

---

## 🗂️ App Structure

### Tab 1 — Problem Setup
- Business scenario description
- Full mathematical formulation with LaTeX

### Tab 2 — AND Logic Explorer
- **Truth table**: All 4 states of $(b_1, b_2)$ and the resulting $z$
- **Explanation of 3 constraints**: Why each inequality is needed
- **AND Polytope (3D)**: Interactive visualization of the tetrahedron carved by the constraints from the unit cube
- **Constraint Violation Simulator**: Pick any $(b_1, b_2, z)$ and see which constraints are satisfied or violated in real time

### Tab 3 — Optimization & Sensitivity (4 Steps)
- **Step 1**: Set Product 2's unit cost via slider
- **Step 2**: View optimization result (2×2 metric grid)
- **Step 3**: Get a recommended action (economically justified or not)
- **Step 4**: Cost landscape sweep + **critical threshold** detection — the exact price where AND switches ON/OFF

---

## 🧮 Mathematical Model

$$\min \sum_{i=1}^{3} C_i$$

Subject to:

| Constraint | Meaning |
|---|---|
| $\sum n_i = N_{total}$ | Total production requirement |
| $C_1 = p_1 n_1,\ n_1 \le b_1 \cdot n_{max}$ | Product 1 gated by switch $b_1$ |
| $-zM \le C_2 \le zM$ | C2 = 0 when z = 0 |
| $-(1-z)M \le C_2 - p_2 n_2 \le (1-z)M$ | C2 = cost formula when z = 1 |
| $n_2 \le z \cdot n_{max}$ | Production only when z = 1 |
| $z \le b_1,\ z \le b_2,\ z \ge b_1 + b_2 - 1$ | **AND logic linearization** |
| $C_3 = p_3 n_3$ | Product 3 always available |
| $n_i \in \mathbb{Z}_{\ge 0},\ b_1, b_2, z \in \{0,1\}$ | Integrality constraints |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Optimization Modeling | [Pyomo](http://www.pyomo.org/) |
| Solver | [CBC](https://github.com/coin-or/Cbc) (via `coinor-cbc`) |
| Visualization | [Plotly](https://plotly.com/) |
| UI Framework | [Streamlit](https://streamlit.io/) |

---

## 🚀 Running Locally

### Prerequisites
- Python 3.9+
- CBC solver installed (see below)

### Install CBC (macOS)
```bash
brew install cbc
```

### Install CBC (Ubuntu/Debian)
```bash
sudo apt-get install coinor-cbc coinor-libcbc-dev
```

### Run the App
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Deployment (Streamlit Community Cloud)

This app uses the CBC solver, which requires a system-level package.  
The `packages.txt` file handles this automatically on Streamlit Community Cloud:

```
coinor-cbc
coinor-libcbc-dev
```

---

## 📁 File Structure

```
BinBin_Simulator/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies (version-pinned)
├── packages.txt        # System packages for CBC solver
└── README.md           # This file
```

---

## 🔗 Related Projects

- [Big M Method Visualizer](../BigM/BigM_Simulator/) — The predecessor app demonstrating Big-M for Binary-Continuous constraints

---

## 📚 Background

This simulator is part of a series covering mathematical optimization techniques:

1. **Big-M Method** — Binary × Continuous (Single switch ON/OFF)
2. **Binary × Binary AND** — This app (Two-switch AND dependency)

The Binary × Binary pattern appears frequently in real-world optimization:
- Supply chain: "Use supplier B only if supplier A is also contracted"
- Manufacturing: "Run line 2 only when line 1 is operational"
- Finance: "Apply strategy B only if condition A is met"
