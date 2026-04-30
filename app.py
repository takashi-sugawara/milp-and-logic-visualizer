import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import pandas as pd

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Binary × Binary AND Logic Visualizer", layout="wide")

st.markdown("""
    <style>
    .stMetric {
        background-color: #1e1e2e;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        border: 1px solid #3a3a5c;
    }
    [data-testid="stMetricValue"] { color: #a78bfa !important; font-weight: bold !important; }
    [data-testid="stMetricLabel"] { color: #c4c4d4 !important; font-weight: bold !important; }
    </style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_PAPER_BG = "#0e1117"
PLOTLY_PLOT_BG  = "#161b27"

st.title("🔀 Binary × Binary — AND Logic Visualizer")
st.markdown("Explore how **two binary switches** combine to control a third variable using linear constraints.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("🛠️ Model Parameters")
st.sidebar.subheader("⚙️ Unit Costs")
p1_cost = st.sidebar.slider("Product 1 unit cost ($/unit)", 1.0, 15.0, 2.0, 0.5)
p2_cost = st.sidebar.slider("Product 2 unit cost ($/unit)", 1.0, 15.0, 6.0, 0.5)
p3_cost = st.sidebar.slider("Product 3 unit cost ($/unit)", 1.0, 15.0, 7.0, 0.5)

st.sidebar.subheader("📦 Production")
total_target = st.sidebar.number_input("Total Production Required", value=2100, step=100)
n_max = st.sidebar.slider("Max production per product (units)", 500, 2000, 1000, 100)

# ── Optimization ──────────────────────────────────────────────────────────────
def run_optimization(p1, p2, p3, total_n, n_max_val):
    # Fix #2: Tight Big-M — just large enough to cover the actual cost range
    M = max(p1, p2, p3) * n_max_val

    model = pyo.ConcreteModel()
    model.C = pyo.Var(range(1, 4))
    model.n = pyo.Var(range(1, 4), within=pyo.Integers, bounds=(0, n_max_val))
    # Fix #1: Only b[1] and b[2] are semantically needed
    model.b = pyo.Var(range(1, 3), within=pyo.Binary)
    model.z = pyo.Var(within=pyo.Binary)

    model.obj   = pyo.Objective(expr=pyo.summation(model.C), sense=pyo.minimize)
    model.total = pyo.Constraint(expr=pyo.summation(model.n) == total_n)

    model.C1  = pyo.Constraint(expr=model.C[1] == p1 * model.n[1])
    model.C1n = pyo.Constraint(expr=model.n[1] <= model.b[1] * n_max_val)

    model.C2_z0_lb = pyo.Constraint(expr=-model.z * M <= model.C[2])
    model.C2_z0_ub = pyo.Constraint(expr=model.C[2] <= model.z * M)
    model.C2_z1_lb = pyo.Constraint(expr=-(1 - model.z) * M <= model.C[2] - p2 * model.n[2])
    model.C2_z1_ub = pyo.Constraint(expr=model.C[2] - p2 * model.n[2] <= (1 - model.z) * M)
    model.C2n      = pyo.Constraint(expr=model.n[2] <= model.z * n_max_val)

    # Fix #1: Explicit prerequisite — b[2] can only be ON when b[1] is ON
    model.b2_prereq = pyo.Constraint(expr=model.b[2] <= model.b[1])

    model.z_and_1 = pyo.Constraint(expr=model.z <= model.b[1])
    model.z_and_2 = pyo.Constraint(expr=model.z <= model.b[2])
    model.z_and_3 = pyo.Constraint(expr=model.z >= model.b[1] + model.b[2] - 1)

    model.C3 = pyo.Constraint(expr=model.C[3] == p3 * model.n[3])

    try:
        opt = SolverFactory('cbc')
        results = opt.solve(model, tee=False)
        if (results.solver.status == pyo.SolverStatus.ok and
                results.solver.termination_condition == pyo.TerminationCondition.optimal):
            return model
    except Exception as e:
        st.error(f"Solver error: {e}")
    return None


# Fix #3: Cached sweep — only re-runs when p1/p3/total_n/n_max change
@st.cache_data
def run_sweep(p1, p3, total_n, n_max_val):
    sweep_p2   = np.arange(1.0, 15.5, 0.5)
    sweep_cost = []
    sweep_z    = []
    for p2_s in sweep_p2:
        m_s = run_optimization(p1, float(p2_s), p3, total_n, n_max_val)
        if m_s:
            sweep_cost.append(pyo.value(m_s.obj))
            sweep_z.append(round(pyo.value(m_s.z)))
        else:
            sweep_cost.append(None)
            sweep_z.append(None)
    return sweep_p2, sweep_cost, sweep_z

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📝 Problem Setup",
    "🔀 AND Logic Explorer",
    "🧮 Optimization & Sensitivity"
])

# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Problem Setup
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("🎯 Business Scenario")

    st.markdown(f"You are a production manager. Minimize the total cost to produce **{total_target} units** across 3 products.")

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        st.info(f"**Product 1**\n\n${p1_cost} / unit\n\nAvailable only when switch $b_1 = 1$")
    with col_p2:
        st.warning(f"**Product 2**\n\n${p2_cost} / unit\n\nRequires BOTH $b_1 = 1$ AND $b_2 = 1$ (AND condition)")
    with col_p3:
        st.success(f"**Product 3**\n\n${p3_cost} / unit\n\nAlways available (baseline)")

    st.divider()
    st.subheader("📐 Mathematical Formulation")

    st.latex(r"""
    \begin{aligned}
    & \text{Minimize}   && \sum_{i=1}^{3} C_i \\
    & \text{Subject to} && \sum_{i=1}^{3} n_i = N_{total} \\
    &                   && C_1 = p_1 n_1, \quad n_1 \le b_1 \cdot n_{max} \\
    &                   && -z M \le C_2 \le z M \\
    &                   && -(1-z)M \le C_2 - p_2 n_2 \le (1-z)M \\
    &                   && n_2 \le z \cdot n_{max} \\
    &                   && z \le b_1, \quad z \le b_2, \quad z \ge b_1 + b_2 - 1 \\
    &                   && C_3 = p_3 n_3 \\
    &                   && n_i \in \mathbb{Z}_{\ge 0}, \quad b_1, b_2, z \in \{0, 1\}
    \end{aligned}
    """)

    st.markdown(
        f"**Current Parameters:** "
        f"$N_{{total}} = {total_target}$, "
        f"$n_{{max}} = {n_max}$, "
        f"$p_1 = {p1_cost}$, "
        f"$p_2 = {p2_cost}$, "
        f"$p_3 = {p3_cost}$"
    )

# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: AND Logic Explorer
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("1. Truth Table — All 4 States of $(b_1, b_2)$")
    st.markdown(
        "The AND condition means Product 2 is only available when **both** switches are ON."
    )

    truth_data = []
    for b1 in [0, 1]:
        for b2 in [0, 1]:
            z = 1 if (b1 == 1 and b2 == 1) else 0
            truth_data.append({
                "b₁ (Product 1 switch)": b1,
                "b₂ (Product 2 switch)": b2,
                "z = b₁ AND b₂": z,
                "Product 2 available?": "✅ YES" if z == 1 else "❌ NO"
            })

    st.dataframe(pd.DataFrame(truth_data), width='stretch', hide_index=True)

    st.divider()
    st.subheader("2. Why 3 Constraints? — Linearizing $z = b_1 \\cdot b_2$")
    st.markdown(
        "Directly writing $z = b_1 \\times b_2$ is **non-linear**. "
        "We replace it with 3 linear inequalities that enforce the same behavior:"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.info("**① z ≤ b₁**\n\nIf $b_1 = 0$, then $z$ is forced to **0**.\n\n*(Can't activate Product 2 without Product 1)*")
    with col_b:
        st.info("**② z ≤ b₂**\n\nIf $b_2 = 0$, then $z$ is forced to **0**.\n\n*(Product 2's own switch must also be ON)*")
    with col_c:
        st.info("**③ z ≥ b₁ + b₂ − 1**\n\nIf both = 1, then $z \\ge 1$, so $z$ is forced to **1**.\n\n*(Both ON → AND result is ON)*")

    st.divider()
    st.subheader("3. AND Polytope in $(b_1, b_2, z)$ Space")
    st.markdown(
        "When $b_1, b_2, z$ are relaxed to continuous $[0,1]$, the 3 AND constraints "
        "carve out a **tetrahedron** from the unit cube. "
        "The semi-transparent mesh shows the full continuous feasible region; "
        "the 4 colored dots are the integer-feasible vertices."
    )

    # Vertices: (0,0,0),(1,0,0),(0,1,0),(1,1,1)
    vx = [0, 1, 0, 1]
    vy = [0, 0, 1, 1]
    vz = [0, 0, 0, 1]
    fi, fj, fk = [0, 0, 0, 1], [1, 2, 1, 2], [2, 3, 3, 3]

    fig3d = go.Figure()
    fig3d.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=fi, j=fj, k=fk,
        color='#7c3aed', opacity=0.18,
        name='AND Polytope (continuous relaxation)',
        showlegend=True, flatshading=True,
    ))
    for e0, e1 in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]:
        fig3d.add_trace(go.Scatter3d(
            x=[vx[e0], vx[e1], None],
            y=[vy[e0], vy[e1], None],
            z=[vz[e0], vz[e1], None],
            mode='lines',
            line=dict(color='#a78bfa', width=3),
            showlegend=False
        ))
    int_pts  = [(0,0,0,'#ab63fa'),(1,0,0,'#ab63fa'),(0,1,0,'#ab63fa'),(1,1,1,'#00cc96')]
    int_lbls = ['(0,0,0)','(1,0,0)','(0,1,0)','(1,1,1) z=1']
    for (px, py, pz, col), lbl in zip(int_pts, int_lbls):
        fig3d.add_trace(go.Scatter3d(
            x=[px], y=[py], z=[pz],
            mode='markers+text', text=[lbl],
            textposition='top center',
            textfont=dict(color='white', size=11),
            marker=dict(size=12, color=col, opacity=1.0,
                        line=dict(color='white', width=2)),
            showlegend=False
        ))
    fig3d.update_layout(
        scene=dict(
            xaxis=dict(title='b1', tickvals=[0,1], range=[-0.1,1.1],
                       gridcolor='#444', zerolinecolor='#666'),
            yaxis=dict(title='b2', tickvals=[0,1], range=[-0.1,1.1],
                       gridcolor='#444', zerolinecolor='#666'),
            zaxis=dict(title='z (AND result)', tickvals=[0,1], range=[-0.1,1.1],
                       gridcolor='#444', zerolinecolor='#666'),
            bgcolor=PLOTLY_PLOT_BG,
        ),
        paper_bgcolor=PLOTLY_PAPER_BG,
        font=dict(color='white'),
        height=520,
        margin=dict(l=0, r=0, b=0, t=50),
        title=dict(
            text="AND Polytope — 3 constraints carve this tetrahedron from the unit cube",
            font=dict(color='white', size=14)
        ),
        legend=dict(font=dict(color='white'), bgcolor='rgba(0,0,0,0)')
    )
    st.plotly_chart(fig3d, width='stretch')
    st.markdown("🟢 **(1,1,1)** — only vertex with z=1 | 🟣 Other 3 vertices have z=0")

    st.divider()
    st.subheader("4. Constraint Violation Simulator")
    st.markdown(
        "Pick values for $b_1$, $b_2$, and $z$ manually to see which AND constraints "
        "are **satisfied** or **violated** in real time. "
        "Try $b_1=1, b_2=1, z=0$ — constraint ③ will fire!"
    )

    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1:
        sim_b1 = st.radio("b1", [0, 1], index=1, horizontal=True, key="sim_b1")
    with sim_c2:
        sim_b2 = st.radio("b2", [0, 1], index=1, horizontal=True, key="sim_b2")
    with sim_c3:
        sim_z  = st.radio("z",  [0, 1], index=0, horizontal=True, key="sim_z")

    ok1 = sim_z <= sim_b1
    ok2 = sim_z <= sim_b2
    ok3 = sim_z >= sim_b1 + sim_b2 - 1
    all_ok = ok1 and ok2 and ok3

    def _badge(ok, label, detail):
        if ok:
            st.success(f"**{label}** satisfied — {detail}")
        else:
            st.error(f"**{label}** VIOLATED — {detail}")

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        _badge(ok1, "① z <= b1", f"{sim_z} <= {sim_b1}")
    with rc2:
        _badge(ok2, "② z <= b2", f"{sim_z} <= {sim_b2}")
    with rc3:
        _badge(ok3, "③ z >= b1+b2-1", f"{sim_z} >= {sim_b1}+{sim_b2}-1 = {sim_b1+sim_b2-1}")

    if all_ok:
        z_correct = 1 if (sim_b1 == 1 and sim_b2 == 1) else 0
        if sim_z == z_correct:
            st.success(f"All constraints satisfied — z={sim_z} is the correct AND result for b1={sim_b1}, b2={sim_b2}!")
        else:
            st.warning(
                f"All 3 constraints are technically satisfied, but z={sim_z} is not the tightest value. "
                f"The optimizer would select z={z_correct} to minimize cost."
            )
    else:
        violated = [lbl for ok, lbl in [(ok1,'①'),(ok2,'②'),(ok3,'③')] if not ok]
        st.error(
            f"(b1={sim_b1}, b2={sim_b2}, z={sim_z}) is INFEASIBLE — "
            f"constraint(s) {', '.join(violated)} violated. "
            "The solver would reject this combination entirely."
        )

# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Optimization & Sensitivity
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Step 1 — Set Product 2's Unit Cost")
    st.markdown(
        "You are the **decision maker**. Use the slider below to set Product 2's cost "
        "and see whether activating the AND condition is **economically justified**."
    )

    sens_p2 = st.slider(
        "Product 2 unit cost ($/unit)",
        1.0, 15.0, float(p2_cost), 0.5
    )

    model = run_optimization(p1_cost, sens_p2, p3_cost, total_target, n_max)

    if model:
        b1_val    = round(pyo.value(model.b[1]))
        b2_val    = round(pyo.value(model.b[2]))
        z_val     = round(pyo.value(model.z))
        p2_active = z_val == 1

        st.divider()
        st.subheader("Step 2 — Optimization Result")

        # ── 2×2 metric grid ──────────────────────────────────────────────────
        row1_l, row1_r = st.columns(2)
        row2_l, row2_r = st.columns(2)

        row1_l.metric("💰 Total Cost",          f"${pyo.value(model.obj):,.0f}")
        row1_r.metric("b₁ (Product 1 switch)",  "✅ ON" if b1_val else "❌ OFF")
        row2_l.metric("b₂ (Product 2 switch)",  "✅ ON" if b2_val else "❌ OFF")
        row2_r.metric("z = b₁ AND b₂",          "✅ 1 (Active)" if p2_active else "❌ 0 (Blocked)")

        # ④ Decision-making framing ───────────────────────────────────────────
        st.divider()
        st.subheader("Step 3 — Recommended Action")

        _S = "$"  # dollar sign — use variable to avoid SyntaxWarning in f-strings
        if p2_active:
            total_cost_str = f"{pyo.value(model.obj):,.0f}"
            st.success(
                f"✅ **Activate Product 2's line.**  \n"
                f"At **{_S}{sens_p2}/unit**, running both Product 1 (b₁=1) AND Product 2 (b₂=1) "
                f"minimizes total cost to **{_S}{total_cost_str}**.  \n"
                f"The AND condition is **economically justified**."
            )
        elif b1_val and not b2_val:
            st.warning(
                f"⚠️ **Keep Product 2 idle.**  \n"
                f"Product 1 is active (b₁=1), but at **{_S}{sens_p2}/unit**, "
                f"Product 2's cost is too high to justify activation (b₂=0, z=0).  \n"
                f"👉 Do NOT activate Product 2's switch."
            )
        else:
            st.info(
                f"💡 **Use only Product 3 as baseline.**  \n"
                f"At **{_S}{sens_p2}/unit**, Product 2 is completely uncompetitive.  \n"
                f"👉 Neither switch should be activated."
            )

        # ── Bar chart ─────────────────────────────────────────────────────────
        n_vals = [pyo.value(model.n[i]) for i in range(1, 4)]
        c_vals = [pyo.value(model.C[i]) for i in range(1, 4)]

        fig_bar = go.Figure(data=[go.Bar(
            x=['Product 1', 'Product 2', 'Product 3'],
            y=n_vals,
            marker_color=['#636efa', '#00cc96' if p2_active else '#ab63fa', '#ef553b'],
            text=[f"{v:.0f} units" for v in n_vals],
            textposition='outside',
            textfont=dict(color='white')
        )])
        fig_bar.update_layout(
            title=dict(text=f"Optimal Production Mix — Product 2 at ${sens_p2}/unit", font=dict(color='white')),
            yaxis_title="Production Volume (units)",
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=PLOTLY_PAPER_BG,
            plot_bgcolor=PLOTLY_PLOT_BG,
            font=dict(color='white'),
            height=420
        )
        st.plotly_chart(fig_bar, width='stretch')

        # ── Summary table ─────────────────────────────────────────────────────
        total_n_val = sum(n_vals)
        total_c_val = pyo.value(model.obj)
        df_summary = pd.DataFrame({
            "Product":    ["Product 1", "Product 2", "Product 3", "Total"],
            "Switch":     [f"b₁={b1_val}", f"z={z_val} (b₁ AND b₂)", "—", ""],
            "Volume (n)": [*[f"{v:.0f}" for v in n_vals], f"{total_n_val:.0f}"],
            "Cost (C)":   [*[f"${v:,.0f}" for v in c_vals], f"${total_c_val:,.0f}"],
        })
        st.table(df_summary)

        # ── ⑤ Sweep chart + Critical Threshold ───────────────────────────────
        st.divider()
        st.subheader("Step 4 — Cost Landscape & Critical Threshold")
        st.markdown(
            "The chart below sweeps Product 2's unit cost from $1 to $15. "
            "**The critical threshold** is the price point where the AND switch flips — "
            "above it, activating Product 2 is no longer cost-effective."
        )

        # Cached sweep
        sweep_p2, sweep_cost, sweep_z = run_sweep(
            p1_cost, p3_cost, int(total_target), n_max
        )

        # ⑤ Detect critical threshold: where z transitions 1→0 (as p2 increases)
        critical_p2 = None
        for i in range(len(sweep_z) - 1):
            if sweep_z[i] == 1 and sweep_z[i+1] == 0:
                # Midpoint between last ON and first OFF
                critical_p2 = (sweep_p2[i] + sweep_p2[i+1]) / 2
                break

        dot_colors = ['#00cc96' if z == 1 else '#ef553b' for z in sweep_z]

        fig_sweep = go.Figure()
        fig_sweep.add_trace(go.Scatter(
            x=sweep_p2, y=sweep_cost,
            mode='lines+markers',
            name='Total Cost',
            line=dict(color='#a78bfa', width=3),
            marker=dict(color=dot_colors, size=10, line=dict(color='white', width=1.5))
        ))

        # ⑤ Mark critical threshold as a vertical band + annotation
        if critical_p2 is not None:
            fig_sweep.add_vrect(
                x0=critical_p2 - 0.25, x1=critical_p2 + 0.25,
                fillcolor='#facc15', opacity=0.15,
                layer='below', line_width=0
            )
            fig_sweep.add_vline(
                x=critical_p2, line_dash='dot', line_color='#facc15', line_width=2,
                annotation_text=f"Critical: ~${critical_p2:.1f}",
                annotation_font_color='#facc15',
                annotation_position="top right"
            )

        # Current price marker
        fig_sweep.add_vline(
            x=sens_p2, line_dash='dash', line_color='#38bdf8', line_width=2,
            annotation_text=f"Now: ${sens_p2}",
            annotation_font_color='#38bdf8',
            annotation_position="top left"
        )

        fig_sweep.update_layout(
            title=dict(
                text="Total Cost vs. Product 2 Unit Cost<br>"
                     "<sup>🟢 Green = AND active (z=1) | 🔴 Red = AND blocked (z=0) | 🟡 Yellow = Critical threshold</sup>",
                font=dict(color='white')
            ),
            xaxis_title="Product 2 Unit Cost ($/unit)",
            yaxis_title="Total Cost ($)",
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=PLOTLY_PAPER_BG,
            plot_bgcolor=PLOTLY_PLOT_BG,
            font=dict(color='white'),
            height=440
        )
        st.plotly_chart(fig_sweep, width='stretch')

        # ⑤ Critical threshold callout
        if critical_p2 is not None:
            if sens_p2 < critical_p2:
                delta_str = f"${critical_p2 - sens_p2:.1f} below the threshold"
                verdict   = "AND is currently ON — Product 2 is still cost-effective."
            else:
                delta_str = f"${sens_p2 - critical_p2:.1f} above the threshold"
                verdict   = "AND is currently OFF — Product 2 is no longer worth activating."

            st.info(
                f"**Critical Threshold: ~${critical_p2:.1f}/unit**\n\n"
                f"Above this price, activating Product 2 increases total cost. "
                f"Your current setting (${sens_p2}) is {delta_str}.\n\n"
                f"👉 {verdict}"
            )
        else:
            st.info("No threshold detected in the $1–$15 range (AND remains always ON or always OFF).")

    else:
        st.error("No feasible solution found. Please review your parameter settings.")

st.divider()
st.caption("Binary × Binary AND Logic Visualizer | Built with Pyomo + CBC + Streamlit")

