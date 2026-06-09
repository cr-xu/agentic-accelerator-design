"""Run with:  uv run python diagram.py  → saves pipeline_diagram.png"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(26, 14))
ax.set_xlim(0, 26)
ax.set_ylim(0, 14)
ax.axis("off")
fig.patch.set_facecolor("#ffffff")

# Colour key — each colour represents a role in the system
C = {
    "user":        "#1f2328",  # dark charcoal — the human user
    "router":      "#c4166a",  # hot pink      — entry points (CLI, server)
    "orchestrate": "#1a7f37",  # green         — pipeline coordination
    "llm":         "#b35900",  # burnt orange  — LLM-backed agents & clients
    "physics":     "#cf222e",  # red           — physics simulation & optimisation
    "data":        "#6e40c9",  # purple        — data structures, rules, validation
    "output":      "#3d444d",  # slate gray    — final output files
    "web":         "#0e7490",  # teal          — web interface layer
}

LEGEND = [
    (C["user"],        "User / Entry"),
    (C["router"],      "CLI & Routing"),
    (C["orchestrate"], "Orchestration"),
    (C["llm"],         "LLM Agents"),
    (C["physics"],     "Physics Engine"),
    (C["data"],        "Data & Validation"),
    (C["web"],         "Web Interface"),
    (C["output"],      "Output Files"),
]


def box(ax, x, y, w, h, label, sublabel, color, fontsize=13):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12",
        linewidth=2.2,
        edgecolor=color,
        facecolor=color + "22",
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h / 2 + (0.22 if sublabel else 0),
        label,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=color,
    )
    if sublabel:
        ax.text(
            x + w / 2, y + h / 2 - 0.30,
            sublabel,
            ha="center", va="center",
            fontsize=11, color="#444444", fontweight="medium",
        )


def arrow(ax, x1, y1, x2, y2, color="#57606a"):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=2.2,
            mutation_scale=18,
        ),
    )


def varrow(ax, x, y1, y2, color="#57606a"):
    arrow(ax, x, y1, x, y2, color)


R1 = 10.0
R2 = 7.2
R3 = 4.0
BH = 1.6
BW = 2.3

cols = [0.4, 3.0, 5.6, 8.2, 10.8, 13.4, 16.0, 18.6, 21.5]

# ── Main pipeline ─────────────────────────────────────────────────────────────
box(ax, cols[0], R1, BW, BH, "USER", "natural language\nprompt", C["user"])
box(ax, cols[1], R1, BW, BH, "cli.py", "routes terminal\ninput", C["router"])
box(ax, cols[2], R1, BW, BH, "workflow.py", "orchestrates the\npipeline", C["orchestrate"])
box(ax, cols[3], R1, BW, BH, "agents.py", "LLM + physics\nworkers", C["llm"])
box(ax, cols[4], R1, BW, BH, "simulation.py", "Cheetah beam\ntracking", C["physics"])
box(ax, cols[5], R1, BW, BH, "optimization.py", "Xopt Bayesian\nloop", C["physics"])
box(ax, cols[6], R1, BW, BH, "reporter.py", "LLM Markdown\nreport", C["llm"])
box(ax, cols[7], R1, BW, BH, "artifacts.py", "writes files\nto disk", C["orchestrate"])
box(ax, cols[8], R1, BW + 0.8, BH, "OUTPUT", "result.json · report.md\nhistory.csv · vocs.yaml", C["output"], fontsize=11)

for i in range(8):
    arrow(ax, cols[i] + BW, R1 + BH / 2, cols[i + 1], R1 + BH / 2)

# ── Web / services layer ──────────────────────────────────────────────────────
box(ax, cols[1], R2, BW, BH, "server.py", "web server +\nSSE streaming", C["web"])
box(ax, cols[2], R2, BW, BH, "index.html", "browser dashboard\ncharts + diagram", C["web"])

varrow(ax, cols[2] + BW / 2, R1, R2 + BH, C["web"])
arrow(ax, cols[1] + BW, R2 + BH / 2, cols[2], R2 + BH / 2, C["web"])

# ── LLM infrastructure ────────────────────────────────────────────────────────
box(ax, cols[3], R2, BW, BH, "llm_clients.py", "calls LLM, parses\nJSON response", C["llm"])
box(ax, cols[4], R2, BW, BH, "config.py", "resolves LLM\ncredentials", C["router"])

varrow(ax, cols[3] + BW / 2, R1, R2 + BH, C["llm"])
arrow(ax, cols[3] + BW, R2 + BH / 2, cols[4], R2 + BH / 2, C["router"])

# ── Data foundation ───────────────────────────────────────────────────────────
box(ax, cols[3], R3, BW, BH, "models.py", "Pydantic data\nstructures", C["data"])
box(ax, cols[4], R3, BW, BH, "templates.py", "physics rules\n& constraints", C["data"])
box(ax, cols[5], R3, BW, BH, "validators.py", "enforces rules\nbefore execution", C["data"])
box(ax, cols[6], R3, BW, BH, "academy_compat.py", "Academy import\nfallback", C["data"])

varrow(ax, cols[3] + BW / 2, R2, R3 + BH, C["data"])
arrow(ax, cols[3] + BW, R3 + BH / 2, cols[4], R3 + BH / 2, C["data"])
arrow(ax, cols[4] + BW, R3 + BH / 2, cols[5], R3 + BH / 2, C["data"])
arrow(ax, cols[5] + BW, R3 + BH / 2, cols[6], R3 + BH / 2, C["data"])

# ── Layer labels ──────────────────────────────────────────────────────────────
ax.text(cols[0] + BW / 2, R1 + BH + 0.22, "PIPELINE",
        ha="center", va="bottom", fontsize=15, color=C["orchestrate"], fontweight="bold")
ax.text(cols[1] + BW / 2, R2 + BH + 0.22, "SERVICES",
        ha="center", va="bottom", fontsize=15, color=C["web"], fontweight="bold")
ax.text(cols[3] + BW / 2, R3 + BH + 0.22, "FOUNDATION",
        ha="center", va="bottom", fontsize=15, color=C["data"], fontweight="bold")

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(13, 13.4, "Agentic Accelerator Design — File Architecture",
        ha="center", va="center", fontsize=22, fontweight="bold", color="#1f2328")

# ── Colour legend ─────────────────────────────────────────────────────────────
legend_x = 0.4
legend_y = 1.8
ax.text(legend_x, legend_y + 0.55, "Color Key", fontsize=13,
        fontweight="bold", color="#1f2328", va="bottom")

swatch_w, swatch_h = 0.38, 0.32
gap = 0.52
for i, (color, label) in enumerate(LEGEND):
    lx = legend_x + i * (swatch_w + gap + 1.5)
    rect = mpatches.FancyBboxPatch(
        (lx, legend_y), swatch_w, swatch_h,
        boxstyle="round,pad=0.04",
        linewidth=1.4,
        edgecolor=color,
        facecolor=color + "33",
    )
    ax.add_patch(rect)
    ax.text(lx + swatch_w + 0.12, legend_y + swatch_h / 2, label,
            va="center", fontsize=10, color=color, fontweight="bold")

plt.tight_layout()
plt.savefig("pipeline_diagram.png", dpi=180, bbox_inches="tight", facecolor="#ffffff")
print("Saved: pipeline_diagram.png")
