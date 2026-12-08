"""The paper's figures: MARS (Modular Adapters for Reversal Steering, the display name of mars) illustrated, cursor control
(the simulated grid, success against the time spent demonstrating a task, and the user study), and the LIBERO study.

    uv run --extra mars python examples/pi05/mars/paper/figures/build_figures.py                         # fig1v2, fig2, fig3, into examples/pi05/mars/paper/figures/
    uv run --extra mars python examples/pi05/mars/paper/figures/build_figures.py --only fig1v2 fig3      # some
    uv run --extra mars python examples/pi05/mars/paper/figures/build_figures.py --out /tmp/figs --device cpu

Writes figures/fig1_method_v2, fig2_cursor, fig3_libero (.pdf and .png; 7.0 in wide, fig2_cursor one column, 3.49 in; 300 dpi, Type 42 fonts) and
figures/stats.json, the numbers the captions quote (one entry per figure, so --only keeps the rest). The first version
of Figure 1, fig1_method, is built only on request (--only fig1): the paper's copy is the authors' Illustrator edit of it.

Names: MARS is MARS with both modules (user and task), MARS-U the user module alone, MARS-T the task module alone
(Figure 2's legend names the method only; which policy it steers is the caption's). The notation is the Method's: the command x_1 = f(a_1), the noise a_0, the
policy's field v_theta, the user module U_phi, the task module T_psi, b_psi (a subscript names a network's parameters).

Reads (results/ is git-ignored, so these are local):
    fig1  its pictograms and panel b's drawing, figures/assets/ (panel a's reaches come from the readout's rule; panel b is
          the SVG fig1b_architecture.svg, drawn shape by shape; panel c's densities are made up)
    fig1v2  the icons figures/assets/fig1_*.svg and the interface examples fig1_input_*.svg with their pictograms' PNG files
          (cut from the Illustrator figure); its panel b is fig1's panel c
    fig2  the grid's five training seeds: results/cursor_sim/sweeps/grid_s<k>/test.json (configs/grid.yaml; seed 0 tuned, seeds
          1-4 tested at seed 0's settings: teleop, flow control and FRS on each task's fine-tuned policy, the vision task
          module alone and with the user module, and the fine-tuned policy with the user module refitted on it), and seed
          0's checkpoints for one cell's rollouts (the vision module's scene tokens through checkpoints/scene/fig3); for
          panel c's curve the demonstration-time runs, results/cursor_sim/sweeps/demo_time_s<k>/test.json (configs/grid_demo_time.yaml:
          the vision module, and MARS-U, flow control and FRS on the fine-tuned policies, each per budget; on the
          grid's trials), and the fine-tuned policies' training logs (checkpoints/policies/demo_time/: each budget's
          demonstration count and training length); for panel d the cursor user study's sessions,
          results/cursor_study/p<k>/study_T<t>_U<k>_s<visit>/ and, beside them, the T1 sessions recorded with the earlier
          short protocols, results/cursor_study/p<k>/study_short_U<k>_s<visit>_T1/
    fig3  the LIBERO study's users: results/libero_sim/replication/users/<user>/test/<arm>/<run>/trial_*.npz and the trial
          videos beside them (user_study.sh: MARS, FRS at MARS's setting without the module, flow control, FRS; ffmpeg reads one frame)
"""

import argparse
import json
import re
import shutil
import subprocess  # nosec B404
import sys
import xml.etree.ElementTree as ET  # nosec B405: reads the figure's own SVG
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cursor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cursor" / "tools"))  # analyze_results lives there

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from scipy import stats as sps

from analyze_results import find_runs, load_trials
from cursor_sa import config
from cursor_sa.agents import ExpertAgent
from cursor_sa.analysis import GRID, INK, INK_2, draw_scene
from lerobot.envs.cursor import sample_layouts
from cursor_sa.paths import CHECKPOINTS, RESULTS
from cursor_sa.session import arm_task, readout_for, load_checkpoints, run_trials
from lerobot.policies.steering.processor_steering import SCENE_VLM_PATH, SceneEncoder
from run_sweep import attach_scene, method_arm, scene_sources, with_setting

FIG_DIR = Path(__file__).resolve().parent
MARS = "MARS"
MARS_KEY = "mars"
ARMS = ["teleop", "flow_control", "frs", MARS_KEY]
ARM_LABEL = {"teleop": "Teleop", "flow_control": "Flow control", "frs": "FRS", MARS_KEY: MARS}
ARM_COLOR = {"teleop": "#008300", "flow_control": "#e87ba4", "frs": "#e69f00", MARS_KEY: "#2f45c4"}  # every pair CVD-safe
SERVED = "#8a3a5b"  # the served (corrupted) command
OUTCOMES = ("hit", "wrong_target", "timeout")
OUTCOME_LABEL = {"hit": "Success", "wrong_target": "Wrong target", "collision": "Collision", "timeout": "Timeout"}
OUTCOME_GRAY = {"hit": "#1f1f1e", "collision": "#1f1f1e", "wrong_target": "#767571", "timeout": "#aeaca4"}  # ordinal ramp
GRID_METHODS = ["teleop", "ft_flow_control", "ft_frs", "mars_task", "ft_mars_user", "mars"]
GRID_LABEL = {"teleop": "Teleop", "ft_flow_control": ARM_LABEL["flow_control"], "ft_frs": ARM_LABEL["frs"],
              "mars_user": f"{MARS}-U", "mars_task": f"{MARS}-T", "mars": MARS,
              "ft_mars_user": f"{MARS}-U"}  # the legend names the method only. MARS: both modules. The ft_ arms (flow
# control, FRS and MARS-U, none with a task module) play on the policy fine-tuned on the task's demonstrations (on T1,
# with nothing to fine-tune on, the frozen policy), which the caption says, not the legend
GRID_COLOR = {"teleop": "#008300", "ft_flow_control": "#e87ba4", "ft_frs": "#e69f00", "mars_task": "#8a63d2", "mars_user": "#6da7ec",
              "ft_mars_user": "#2e7da0", "mars": ARM_COLOR[MARS_KEY]}  # one palette with Figures 1 and 2: MARS a
# royal blue, MARS-U a sky blue, the fine-tuned arm a cerulean, MARS-T a lighter purple; every pair of the family is 15 or more
# colour units apart (OKLab x 100), the limit the colour checks ask for
T1_METHODS = ("teleop", "ft_flow_control", "ft_frs", "mars")  # on T1 MARS-U is MARS, MARS-T is FRS, the fine-tuned arm MARS
FULL_W = 7.0  # in, a two-column figure
COL_W = 3.49  # in, a one-column figure (IEEEtran's column: 21 pc)
SURFACE = "white"
FILL = "#ebeae4"


FS_PANEL, FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_TEXT = 10, 8, 8, 7, 7, 7  # pt: panel letters, titles, axis labels,
# tick labels, legends, text in the plots (callouts, equations, numbers on marks)


def paper_style():
    # figure.dpi as savefig's: rich_text and callout measure text at the figure's dpi, and at matplotlib's default 100 the
    # glyphs come out ~9% wide (gaps around a line's coloured pieces, callout boxes too wide)
    plt.rcParams.update({"font.size": FS_TEXT, "font.family": "Liberation Sans", "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "legend.frameon": False, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": None,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK, "axes.titlesize": FS_TITLE, "axes.labelsize": FS_LABEL,
                         "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "lines.solid_capstyle": "round", "mathtext.fontset": "cm"})   # equations in Computer Modern, as the
    # authors' Illustrator figure sets them


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", facecolor=SURFACE)
    plt.close(fig)
    return out / f"{name}.png"


def write_stats(out, key, value):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "stats.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1))


def panel_label(fig, x, y, text):
    """A bold panel letter at figure coordinates (outside the panels)."""
    fig.text(x, y, text, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top", color=INK)


def frame(ax, color=GRID):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(color)
        s.set_linewidth(0.6)


def text_on(color):
    """Ink that reads on a fill: white on a dark one, the text colour on a light one (relative luminance 0.25)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return "white" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.25 else INK


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def bearing(v, ref_dir):
    """Degrees of v relative to ref_dir, signed, in (-180, 180]."""
    a = float(np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(ref_dir[1], ref_dir[0])))
    a = (a + 180) % 360 - 180
    return 180.0 if a == -180 else a


def t_ci(values):
    """[mean, lower, upper]: the mean with a 95% t confidence interval over the values (participants)."""
    v = np.asarray(values, float)
    h = sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def row_major(handles, labels, ncol):
    """Reorder legend entries so matplotlib's column-major fill reads row by row."""
    n = len(handles)
    rows = int(np.ceil(n / ncol))
    order = [r + c * rows for c in range(ncol) for r in range(rows) if r + c * rows < n]
    # the entries placed at those slots, so that slot (row r, col c) shows entry r * ncol + c
    slots = [None] * n
    for k, pos in enumerate(order):
        slots[pos] = k
    grid = [[None] * ncol for _ in range(rows)]
    k = 0
    for r in range(rows):
        for c in range(ncol):
            if k < n:
                grid[r][c] = k
                k += 1
    seq = [grid[r][c] for c in range(ncol) for r in range(rows) if grid[r][c] is not None]
    return [handles[i] for i in seq], [labels[i] for i in seq]


def arrow(ax, pos, cmd, color, ls="-", scale=0.14):
    ax.annotate("", xy=pos + scale * cmd, xytext=pos, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=6))


# ================================================================ The method schematic (Figures 1b and 3a)


SCHEMATIC_X = np.linspace(-3.2, 3.2, 800)  # the schematic's axis: actions, or noise, in made-up units
PANEL_EDGE, CALLOUT_EDGE, CALLOUT_FILL = "#b9b7af", "#cfcdc5", "#f6f5f1"
DENSITY_FILL, READOUT_FILL = "#dedcd5", "#efdde5"  # the policy's density; the user readout's commands (a tint of SERVED)
OBSTACLE_STYLE = dict(facecolor="#8f8d86", edgecolor="#5f5e5a", lw=0.6)  # the scenes' obstacles: darker than the other targets
SCHEMATIC_TITLES = {"readout": "user commands  $x$", "noise": "noise  $a_0 \\sim \\mathcal{N}(0, I)$",
                    "policy": "robot actions  $a$"}
SCHEMATIC_VARS = {"readout": "x", "noise": None, "policy": "a"}  # each panel's variable, at its baseline's right end (none
# on the noise panel, whose title names it: beside FRS's marker it read as that marker's label)
TASK_COLOR = GRID_COLOR["mars_task"]  # the task module (Figure 1b's block, 1c's density); the user module is the served colour
TASK_FILL = "#e7e0f6"  # a tint of TASK_COLOR
INTENT_DASH = (0, (2.5, 1.5))  # the user's intent density
EMPHASIS = dict(color=ARM_COLOR[MARS_KEY], fontweight="bold")
FLOW_NAME = dict(color=INK_2, fontstyle="italic")


def inches(fig, x, y):
    """Figure coordinates of a point (or a size) given in inches from the figure's bottom left."""
    return x / fig.get_figwidth(), y / fig.get_figheight()


def rich_text(fig, x, y, pieces, size, ha="center", va="baseline"):
    """One line at (x, y) inches made of differently styled pieces [(text, text keywords)], set side by side."""
    r = fig.canvas.get_renderer()
    texts = [fig.text(0, y / fig.get_figheight(), s, fontsize=size, ha="left", va=va, **style) for s, style in pieces]
    widths = [t.get_window_extent(r).width for t in texts]
    px = x * fig.dpi - {"center": 0.5, "left": 0.0, "right": 1.0}[ha] * sum(widths)
    for t, w in zip(texts, widths):
        t.set_x(px / fig.bbox.width)
        px += w
    return texts


def callout(fig, x, y, lines, size=None, pad=0.045):
    size = size or FS_TEXT
    """A boxed note of rich-text lines centred at (x, y) inches, as FRS's Figure 1 annotates its panels."""
    step = 1.32 * size / 72
    texts = [t for i, pieces in enumerate(lines)
             for t in rich_text(fig, x, y + ((len(lines) - 1) / 2 - i) * step - 0.3 * size / 72, pieces, size)]
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()) for t in texts]
    x0, y0 = min(b.x0 for b in boxes) - pad, min(b.y0 for b in boxes) - pad
    x1, y1 = max(b.x1 for b in boxes) + pad, max(b.y1 for b in boxes) + pad
    fig.patches.append(Rectangle(inches(fig, x0, y0), *inches(fig, x1 - x0, y1 - y0), transform=fig.transFigure,
                                 facecolor=CALLOUT_FILL, edgecolor=CALLOUT_EDGE, lw=0.6, zorder=0))


def density_axes(fig, x, y, w, h, top, var):
    """A density plot at (x, y, w, h) inches: a baseline, no ticks, the variable (if any) at the baseline's right end."""
    ax = fig.add_axes([*inches(fig, x, y), *inches(fig, w, h)])
    ax.set_axis_off()
    ax.set(xlim=(SCHEMATIC_X[0], SCHEMATIC_X[-1]), ylim=(-0.04 * top, top))
    ax.axhline(0, color=INK_2, lw=0.6, zorder=1)
    if var:
        ax.text(SCHEMATIC_X[-1], -0.02 * top, f"${var}$", fontsize=FS_TICK, color=INK_2, ha="right", va="top")
    return ax


def density(ax, y, fill, edge=INK, lw=0.9, ls="-", support_only=False):
    """A density, filled (unless fill is None) and outlined (only where it is not negligible, with support_only)."""
    if fill:
        ax.fill_between(SCHEMATIC_X, 0, y, color=fill, lw=0, zorder=2)
    ax.plot(SCHEMATIC_X, np.where(y > 2e-3 * y.max(), y, np.nan) if support_only else y, color=edge, lw=lw, ls=ls, zorder=2.5)


def on_density(ax, x, y, marker, color, hollow=False):
    """A marker at x on the density y (on the axis where y vanishes); returns its height."""
    h = float(np.interp(x, SCHEMATIC_X, y))
    ax.plot(x, h, marker, color=color, mfc="white" if hollow else color, mew=1.0, ms=4.6, zorder=6, clip_on=False)
    return h


def intent_and_command(ax, pol, readout, u, uh, intent=None):
    """The user commands' panel: the policy's density for reference, the commands' density, the intended action a_1 (on the
    user's intent density, dashed, when given, else on the axis; it need not be in the policy's distribution) and the command
    x_1 = f(a_1) the interface turns it into, joined by f."""
    density(ax, pol, DENSITY_FILL)
    if intent is not None:
        density(ax, intent, None, edge=INK, lw=0.9, ls=INTENT_DASH, support_only=True)
    density(ax, readout, READOUT_FILL, edge=SERVED, support_only=True)
    yu = on_density(ax, u, np.zeros_like(readout) if intent is None else intent, "v", INK, hollow=True)
    yh = on_density(ax, uh, readout, "v", SERVED)
    ax.annotate("", xy=(uh, yh), xytext=(u, yu), arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=0.7, mutation_scale=5, shrinkA=4, shrinkB=4))
    ax.text((u + uh) / 2 - 0.08, (yu + yh) / 2 + 0.03, "$f$", fontsize=FS_TEXT, color=INK_2, ha="right", va="bottom")
    ax.text(u - 0.12, yu + 0.07, "$a_1$", fontsize=FS_TEXT, ha="right", va="bottom")
    ax.text(uh + 0.17, yh, "$x_1$", fontsize=FS_TEXT, ha="left", va="center", color=SERVED)


def noise_panel(ax, z, other, other_color):
    """The prior with MARS's noise a-hat_0 (in its bulk) and another method's (hollow)."""
    noise = sps.norm.pdf(SCHEMATIC_X)
    density(ax, noise, DENSITY_FILL)
    h = on_density(ax, z, noise, "o", ARM_COLOR[MARS_KEY])
    on_density(ax, other, noise, "o", other_color, hollow=True)
    ax.text(z + 0.2, h + 0.01, "$\\hat a_0$", fontsize=FS_TEXT, color=ARM_COLOR[MARS_KEY], ha="left", va="bottom")


READOUT_CALLOUT = [[("The interface ", {}), ("distorts", dict(color=SERVED, fontweight="bold")), (" the intent $a_1$", {})],
                   [("into an off-policy command $x_1$ …", {})]]


def schematic(fig, x0, y0, spec):
    """The method as FRS's Figure 1 draws it, with made-up 1-D densities, (x0, y0) inches the bottom left of the block's
    lower panel: the user readout (top left) -> flow reversal -> noise (right) -> flow matching -> policy actions (bottom left),
    each flow a straight arrow with its equation above and its name below, MARS's net effect a dashed bracket on the left,
    one callout per panel. spec: draw and callouts per panel, top (each density plot's height in density units), eq (a
    line of styled pieces) and notes per flow, and optionally gap (between the panels, wide enough for the equations),
    noise_w, panel_w, band (the callouts' height), bracket (the room left of the panels) and the callouts' and equations'
    sizes. Returns the block's right edge and the height of its centre line, in inches."""
    band = spec.get("band", 0.34)                    # the callout band at a panel's top (0.34 holds two lines)
    pw, ph, rows_gap = spec.get("panel_w", 1.72), 0.61 + band, 0.12  # an action panel; between the rows
    gap, nw = spec.get("gap", 1.17), spec.get("noise_w", 1.3)
    note_size, eq_size = spec.get("callout_size", FS_TEXT), spec.get("eq_size", FS_TEXT)
    ax0 = x0 + spec.get("bracket", 0.33)             # room on the left for the bracket
    top_y = y0 + ph + rows_gap
    nx = ax0 + pw + gap
    ry, by = top_y + 0.27, y0 + ph - 0.27            # the flows, on the panels' inner halves (inside the noise panel's span)
    ny = (ry + by) / 2 - ph / 2
    for key, (px, py, w) in {"readout": (ax0, top_y, pw), "noise": (nx, ny, nw), "policy": (ax0, y0, pw)}.items():
        fig.patches.append(Rectangle(inches(fig, px, py), *inches(fig, w, ph), transform=fig.transFigure, facecolor="none",
                                     edgecolor=PANEL_EDGE, lw=0.8))
        spec["draw"][key](density_axes(fig, px + 0.07, py + 0.1, w - 0.14, ph - band - 0.15, spec["top"][key], SCHEMATIC_VARS[key]))
        callout(fig, px + w / 2, py + ph - band / 2 - 0.02, spec["callouts"][key], note_size)
    fig.text(*inches(fig, ax0 + 0.02, top_y + ph + 0.05), SCHEMATIC_TITLES["readout"], fontsize=FS_TITLE, ha="left", va="bottom")
    fig.text(*inches(fig, nx + 0.02, ny + ph + 0.05), SCHEMATIC_TITLES["noise"], fontsize=FS_TITLE, ha="left", va="bottom")
    fig.text(*inches(fig, ax0 + 0.02, y0 - 0.05), SCHEMATIC_TITLES["policy"], fontsize=FS_TITLE, ha="left", va="top")
    xa, xb = ax0 + pw + 0.06, nx - 0.06
    for (p0, p1), eq, notes in ((((xa, ry), (xb, ry)), *spec["flows"][0]), (((xb, by), (xa, by)), *spec["flows"][1])):
        fig.patches.append(FancyArrowPatch(inches(fig, *p0), inches(fig, *p1), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=7, color=INK_2, lw=0.9, shrinkA=0, shrinkB=0))
        rich_text(fig, (xa + xb) / 2, p0[1] + 0.105, eq, eq_size)
        for i, note in enumerate(notes):
            rich_text(fig, (xa + xb) / 2, p0[1] - 0.05 - 1.3 * FS_TEXT / 72 * i, [note], FS_TEXT, va="top")
    # the net effect: the user readout -> policy actions
    bx, dash, mars = ax0 - 0.13, (0, (3.5, 2)), ARM_COLOR[MARS_KEY]
    fig.add_artist(plt.Line2D(*zip(*(inches(fig, x, y) for x, y in ((ax0 - 0.02, ry), (bx, ry), (bx, by)))), transform=fig.transFigure,
                              color=mars, lw=1.0, ls=dash))
    fig.patches.append(FancyArrowPatch(inches(fig, bx, by), inches(fig, ax0 - 0.02, by), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=6, color=mars, lw=1.0, ls=dash, shrinkA=0, shrinkB=0))
    fig.text(*inches(fig, bx - 0.05, (ry + by) / 2), MARS, rotation=90, ha="right", va="center", fontsize=FS_TITLE, color=mars, fontweight="bold")
    return nx + nw, (ry + by) / 2


def pipeline_schematic():
    """Figure 1c, the whole method on made-up 1-D densities: the policy's two modes; the user's intent a_1 beside them, where
    the policy has no behaviour, and the command x_1 = f(a_1) further off the policy's support. MARS reverses x_1 through
    U_phi(T_psi v + b_psi) into the bulk of the noise, and the task's flow T_psi v + b_psi, whose right mode the task module
    moved to where the intent lies (a skill the policy lacks), generates the intended action there. FRS
    (U_phi = T_psi = I, b_psi = 0) reverses through the policy's own field into the noise's tail and comes back near the
    command, off the policy's support."""
    X, mars, frs = SCHEMATIC_X, ARM_COLOR[MARS_KEY], ARM_COLOR["frs"]
    pol = 0.45 * sps.norm.pdf(X, -2.0, 0.36) + 0.55 * sps.norm.pdf(X, -0.4, 0.34)
    task = 0.45 * sps.norm.pdf(X, -2.0, 0.36) + 0.55 * sps.norm.pdf(X, 0.75, 0.3)
    intent = 0.36 * sps.norm.pdf(X, 0.75, 0.3)
    readout = 0.36 * sps.norm.pdf(X, 2.4, 0.22)

    def readout_panel(ax):
        intent_and_command(ax, pol, readout, 0.75, 2.4, intent)

    def policy_panel(ax):
        density(ax, pol, DENSITY_FILL)
        density(ax, task, TASK_FILL, edge=TASK_COLOR, lw=0.9)
        ax.fill_between(X, 0, np.minimum(pol, task), color=DENSITY_FILL, lw=0, zorder=2.2)   # where the two agree, the policy's
        h = on_density(ax, 0.75, task, "o", mars)
        on_density(ax, 2.4, task, "o", frs, hollow=True)
        ax.text(0.95, h, "$\\hat a_1$", fontsize=FS_TEXT, color=mars, ha="left", va="center")

    user, task_ink = dict(color=SERVED), dict(color=TASK_COLOR)  # the modules' colours, as panel b gives them
    task_flow = [("$T_\\psi$", task_ink), ("$\\, v_\\theta +$", {}), ("$b_\\psi$", task_ink)]
    return dict(
        gap=1.5, noise_w=1.7,
        draw={"readout": readout_panel, "noise": lambda ax: noise_panel(ax, 0.78, 2.75, frs), "policy": policy_panel},
        top={"readout": 0.84, "noise": 0.46, "policy": 0.8},
        callouts={"readout": READOUT_CALLOUT,
                  "noise": [[("… ", {}), ("$U_\\phi$", user), (" takes it back along the task's", {})],
                            [("flow ", {}), ("$T_\\psi, b_\\psi$", task_ink), (", to ", {}), ("typical noise", EMPHASIS), (" …", {})]],
                  "policy": [[("… which the task's flow maps to a", {})], [("new skill", EMPHASIS), (" the frozen policy lacks.", {})]]},
        flows=[([("$\\hat a_0 = x_1 - \\int_0^1\\,$", {}), ("$U_\\phi$", user), ("$($", {}), *task_flow, ("$)\\, dt$", {})],
                [("flow reversal", FLOW_NAME), ("FRS: $U_\\phi = T_\\psi = I,\\ b_\\psi = 0$", dict(color=frs))]),
               ([("$\\hat a_1 = \\hat a_0 + \\int_0^1\\,($", {}), *task_flow, ("$)\\, dt$", {})], [("flow matching", FLOW_NAME)])])


def method_legend(entries):
    """Legend handles and labels for the schematic's and the scenes' marks, by name, in the given order."""
    disc = lambda face, edge, mew=0.8: plt.Line2D([], [], ls="none", marker="o", ms=6.5, mfc=face, mec=edge, mew=mew)
    marks = {"intent": (plt.Line2D([], [], color=INK, lw=0.9), "intent $u$"),
             "command": (plt.Line2D([], [], color=SERVED, lw=0.9), "command $\\hat u$"),
             "policy": (Rectangle((0, 0), 1, 1, facecolor=DENSITY_FILL, edgecolor=INK, lw=0.7), "policy density"),
             "intent_density": (Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=INK, lw=0.8, ls=INTENT_DASH), "intent density"),
             "readout": (Rectangle((0, 0), 1, 1, facecolor=READOUT_FILL, edgecolor=SERVED, lw=0.7), "command density"),
             "task": (Rectangle((0, 0), 1, 1, facecolor=TASK_FILL, edgecolor=TASK_COLOR, lw=0.7), "task flow density"),
             "frs": (plt.Line2D([], [], color=ARM_COLOR["frs"], lw=1.2, marker="o", mfc="white", ms=4.2), "FRS"),
             "mars": (plt.Line2D([], [], color=ARM_COLOR[MARS_KEY], lw=1.2, marker="o", ms=4.2), MARS),
             "start": (plt.Line2D([], [], ls="none", color=INK, marker="o", ms=4.2), "start"),
             "cursor": (plt.Line2D([], [], ls="none", color=INK, marker="o", ms=2.6), "cursor"),
             "target": (disc("#fbe3a1", INK, 1.0), "target"),
             "other": (disc("#ecebe6", "#c9c8c1"), "other targets")}
    return [marks[e][0] for e in entries], [marks[e][1] for e in entries]


# ================================================================ Figure 1b: the architecture, drawn from an SVG


SVG_STYLE = ("fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "stroke-linejoin", "opacity",
             "font-size", "font-weight", "font-style", "text-anchor")  # the presentation attributes a group passes down
SVG_NUMBER = r"-?\d*\.?\d+(?:e-?\d+)?"


def svg_path(d):
    """A matplotlib path from SVG path data with the absolute commands M, L, Q, C and Z."""
    verts, codes = [], []
    for cmd, args in re.findall(r"([MLQCZ])([^MLQCZ]*)", d):
        pts = np.array(re.findall(SVG_NUMBER, args), float).reshape(-1, 2)
        if cmd == "Z":
            verts.append(verts[-1])
            codes.append(MPath.CLOSEPOLY)
            continue
        step = {"M": 1, "L": 1, "Q": 2, "C": 3}[cmd]
        assert len(pts) and len(pts) % step == 0, (cmd, args)
        for i, pt in enumerate(pts):
            verts.append(pt)
            codes.append(MPath.MOVETO if cmd == "M" and i == 0 else {1: MPath.LINETO, 2: MPath.CURVE3, 3: MPath.CURVE4}[step])
    return MPath(np.array(verts), codes)


def draw_svg(fig, path, x0, y0, scale=1.0):
    """Draw a hand-authored SVG as vector shapes, (x0, y0) inches its bottom left and one SVG unit a point (1/72 in) times
    scale, so its lettering is the figure's own. It knows what Figure 1b's file uses: g (inherited presentation attributes,
    translate and scale), rect (with rx), circle, polygon, path, image (a file beside the SVG) and text, in document
    order. A text or tspan carrying data-tex is typeset from that string; anything else in the file raises."""
    root = ET.parse(path).getroot()  # nosec B314: the figure's own asset
    w, h = (float(v) for v in root.get("viewBox").split()[2:])
    ax = fig.add_axes([*inches(fig, x0, y0), *inches(fig, scale * w / 72, scale * h / 72)])
    ax.set_axis_off()
    order = iter(np.arange(2, 12, 0.01))

    def shape(st, s):  # a patch's keywords from the SVG's presentation attributes
        lw = float(st.get("stroke-width", 1)) * s * scale if st.get("stroke", "none") != "none" else 0.0
        dash = st.get("stroke-dasharray")
        return dict(facecolor=st.get("fill", "black"), edgecolor=st.get("stroke", "none"), lw=lw, zorder=next(order),
                    alpha=float(st["opacity"]) if "opacity" in st else None, capstyle=st.get("stroke-linecap", "butt"),
                    joinstyle=st.get("stroke-linejoin", "miter"),  # matplotlib scales a dash pattern by the line width
                    ls=(0, [float(v) * s * scale / lw for v in dash.split()]) if dash and lw else "-")

    def walk(el, st, s, tx, ty):
        tag = el.tag.split("}")[-1]
        st = {**st, **{k: v for k, v in el.attrib.items() if k in SVG_STYLE}}
        num = lambda k, default=0.0: float(el.get(k, default))  # noqa: E731
        px, py = (lambda x: tx + s * x), (lambda y: ty + s * y)  # noqa: E731
        if tag in ("svg", "g"):
            m = re.fullmatch(rf"translate\(({SVG_NUMBER})[ ,]+({SVG_NUMBER})\)(?: scale\(({SVG_NUMBER})\))?", el.get("transform", "translate(0 0)"))
            assert m, el.get("transform")
            k = float(m.group(3) or 1)
            for child in el:
                walk(child, st, s * k, tx + s * float(m.group(1)), ty + s * float(m.group(2)))
        elif tag == "rect":
            xy, size = (px(num("x")), py(num("y"))), (s * num("width"), s * num("height"))
            box = dict(boxstyle=f"round,pad=0,rounding_size={s * num('rx')}") if el.get("rx") else dict(boxstyle="square,pad=0")
            ax.add_patch(FancyBboxPatch(xy, *size, **box, **shape(st, s)))
        elif tag == "circle":
            ax.add_patch(Circle((px(num("cx")), py(num("cy"))), s * num("r"), **shape(st, s)))
        elif tag in ("polygon", "path"):
            p = svg_path(el.get("d") if tag == "path" else "M" + el.get("points") + "Z")
            ax.add_patch(PathPatch(MPath(p.vertices * s + [tx, ty], p.codes), **shape(st, s)))
        elif tag == "image":
            x, y = px(num("x")), py(num("y"))
            ax.imshow(plt.imread(Path(path).parent / el.get("href")), extent=(x, x + s * num("width"), y + s * num("height"), y),
                      interpolation="antialiased", aspect="auto", zorder=next(order))
        elif tag == "text":
            def piece(e, text):  # (string, text keywords) of the text itself or one of its tspans
                own = {**st, **{k: v for k, v in e.attrib.items() if k in SVG_STYLE}}
                return (e.get("data-tex") or text, dict(color=own.get("fill", INK), fontweight=own.get("font-weight", "normal"),
                                                        fontstyle="normal" if e.get("data-tex") else own.get("font-style", "normal")))
            pieces = [piece(t, t.text) for t in el] or [piece(el, el.text)]
            rich_text(fig, x0 + scale * px(num("x")) / 72, y0 + scale * (h - py(num("y"))) / 72, pieces,
                      float(st.get("font-size", FS_TEXT)) * s * scale,
                      ha={"start": "left", "middle": "center", "end": "right"}[st.get("text-anchor", "start")])
        else:
            raise ValueError(f"{path}: draw_svg does not know <{tag}>")

    walk(root, {}, 1.0, 0.0, 0.0)
    ax.set(xlim=(0, w), ylim=(h, 0))  # SVG's y runs down
    return ax, scale * w / 72, scale * h / 72


ARCH_SVG = FIG_DIR / "assets" / "fig1b_architecture.svg"  # Figure 1b's source: the frozen flow policy as the pi0.5 paper draws
# one (a VLM backbone and an action expert with their token rows, noise below the expert and the action above), MARS's
# task and user module on the expert, and the two passes as lanes with a token wherever a pass runs through a block
ARCH_W, ARCH_H = 316 / 72, 157 / 72  # in: that file's viewBox, in points


# ================================================================ Figure 1: the method


TARGET_STYLE = dict(facecolor="#fbe3a1", edgecolor=INK, lw=0.8)  # the scenes' target, as Figures 2 and 3 draw it
TILE_W, TILE_H = 1.6, 1.0  # a tile's data extent: the pictogram on the left half, a reach on the right
START, GOAL = np.array([0.98, 0.2]), np.array([1.42, 0.78])


ASSETS = FIG_DIR / "assets"  # Figure 1a's pictograms: hand-drawn SVGs, each rendered beside it as a PNG (rsvg-convert -w 480)


def icon(ax, name):
    """Place the pictogram assets/<name>.png on the tile's left half (its SVG's 80 x 100 aspect), re-rendering it first
    when its SVG is newer and rsvg-convert is there."""
    svg, png = ASSETS / f"{name}.svg", ASSETS / f"{name}.png"
    if (not png.exists() or svg.stat().st_mtime > png.stat().st_mtime) and shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", "480", str(svg), "-o", str(png)], check=True)  # nosec B603 B607
    h = 0.9
    ax.imshow(plt.imread(png), extent=(0.4 - 0.4 * h, 0.4 + 0.4 * h, 0.5 - h / 2, 0.5 + h / 2), interpolation="antialiased", zorder=2)


PLANE = [(0.8, 0.08), (1.5, 0.08), (1.58, 0.48), (0.9, 0.48)]  # the plane a two-axis device moves in, in perspective
SHADOW = np.array([GOAL[0], 0.36])  # the target's projection onto it
GHOST = GOAL + [-0.26, -0.04]  # where the user believes the target is


def served_path(kind):
    """The reach the served commands give, from START, for the user's straight push to GOAL."""
    d = GOAL - START
    if kind == "rotate":
        c, s = np.cos(np.radians(45)), np.sin(np.radians(45))
        return np.array([START, START + 0.9 * np.array([[c, -s], [s, c]]) @ d])
    if kind == "project":  # the height above the plane is lost
        return np.array([START, SHADOW])
    if kind == "misjudge":  # straight at the believed target, corrected toward the real one only after a reaction time
        t = np.linspace(0, 1, 30)[:, None]
        turn = START + 0.8 * (GHOST - START)
        bend = START + 0.97 * (GHOST - START)
        return (1 - t) ** 2 * turn + 2 * t * (1 - t) * bend + t ** 2 * (GOAL - [0.05, 0.05])
    steps = [START]  # quantized: one axis at a time
    for k in range(6):
        steps.append(steps[-1] + (np.array([d[0], 0]) if k % 2 == 0 else np.array([0, d[1]])) / 3)
    return np.array(steps)


def reach(ax, kind):
    """The tile's reach: the target, the straight push the user means (ink) and where the served commands go (the served colour)."""
    if kind == "project":  # the target floats above the device's plane
        ax.add_patch(Polygon(PLANE, closed=True, facecolor=CALLOUT_FILL, edgecolor=PANEL_EDGE, lw=0.6, zorder=1))
        ax.plot(*np.c_[GOAL - [0, 0.07], SHADOW], color=INK_2, lw=0.6, ls=(0, (2, 1.5)), zorder=1.5)
        ax.add_patch(Ellipse(SHADOW, 0.1, 0.04, facecolor=PANEL_EDGE, lw=0, zorder=1.5))
    if kind == "misjudge":
        ax.add_patch(Circle(GHOST, 0.07, facecolor="none", edgecolor=INK_2, lw=0.7, ls=(0, (2, 1.5)), zorder=2))
    ax.add_patch(Circle(GOAL, 0.07, zorder=2, **TARGET_STYLE))
    ax.annotate("", xy=GOAL - 0.08 * unit(GOAL - START), xytext=START, zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0))
    p = served_path(kind)
    if kind == "misjudge":
        p = np.r_[[START], p]
    ax.plot(*p[:-1].T if len(p) > 2 else p[:1].T, color=SERVED, lw=1.0, zorder=4)
    ax.annotate("", xy=p[-1], xytext=p[-2], zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=SERVED, lw=1.0, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.plot(*START, "o", color=INK, ms=2.6, zorder=5)


# the corrupted inputs: (label, pictogram, how the commands go wrong); sources of input corruption in assistive
# teleoperation, BCI and EMG work: decoder misalignment and drift (Sadtler et al. 2014, Jarosiewicz et al. 2015; for EMG,
# electrode shift, sweat and fatigue), low-DOF interfaces for high-DOF robots (Herlant et al. 2016, Losey et al. 2020),
# the user's misperception and reaction time, and discrete interfaces (sip-and-puff, switches, motor-imagery classes)
FIG1_INPUTS = (("decoding error", "decoding", "rotate"), ("low-DOF control", "low_dof", "project"),
               ("misperception & delay", "misperception", "misjudge"), ("discrete input", "discrete", "quantize"))


def inputs_panel(fig, x0, top, tile_w=1.0, gap_x=0.1, row_h=0.78):
    """Figure 1a: one tile per source of corrupted input, two to a row (a last odd one centred), (x0, top) inches the
    panel's top left."""
    tile_h = tile_w * TILE_H / TILE_W
    for i, (label, name, kind) in enumerate(FIG1_INPUTS):
        lone = i == len(FIG1_INPUTS) - 1 and i % 2 == 0
        x, y = x0 + (0.5 if lone else i % 2) * (tile_w + gap_x), top - (i // 2) * row_h - tile_h
        ax = fig.add_axes([*inches(fig, x, y), *inches(fig, tile_w, tile_h)])
        icon(ax, name)
        reach(ax, kind)
        ax.set(xlim=(0, TILE_W), ylim=(0, TILE_H), xticks=[], yticks=[], aspect="auto")
        frame(ax)
        fig.text(*inches(fig, x + tile_w / 2, y - 0.03), label, fontsize=FS_TEXT, color=INK, ha="center", va="top")


FIG1_H = 5.0  # in: a and b on top, c below


def build_fig1(out):
    paper_style()
    fig = plt.figure(figsize=(FULL_W, FIG1_H))
    # a: where distorted commands come from
    inputs_panel(fig, 0.1, FIG1_H - 0.5)
    # b: the architecture, where the two modules sit in a flow policy and what each reads
    draw_svg(fig, ARCH_SVG, FULL_W - ARCH_W - 0.03, FIG1_H - ARCH_H - 0.1)
    # c: the method end to end, a schematic with made-up densities
    right, centre = schematic(fig, 0.05, 0.22, pipeline_schematic())
    handles, labels = method_legend(["policy", "task", "intent_density", "readout", "mars", "frs"])
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=inches(fig, right + 0.2, centre), ncol=1, fontsize=FS_LEGEND,
               handlelength=1.6, handletextpad=0.5, borderaxespad=0, labelspacing=0.55,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    for x, y, letter in ((0.005, 0.995, "a"), (2.45 / FULL_W, 0.995, "b"), (0.005, 2.62 / FIG1_H, "c")):
        panel_label(fig, x, y, letter)
    png = save(fig, out, "fig1_method")
    write_stats(out, "fig1", dict(inputs=[label for label, _, _ in FIG1_INPUTS],
                                  schematic="panel a's reaches are illustrations; panel b draws the architecture from "
                                            f"assets/{ARCH_SVG.name} (the frozen flow policy as the pi0.5 paper draws one, the two "
                                            "modules on its action expert, the two passes through them); panel c's densities are "
                                            "made up"))
    return png


# ================================================================ Figure 1, second version: the modules inside the passes' loops


FIG1V2_H = 2.72  # in: the architecture (a) beside the schematic (b)
LANE = "#5f5e5a"  # the passes' loops, the wires and the frames on the top row
MARS_BOX = dict(facecolor="#f1f3fc", edgecolor=ARM_COLOR[MARS_KEY], lw=0.7)
FROZEN_BOX = dict(facecolor=CALLOUT_FILL, edgecolor=CALLOUT_EDGE, lw=0.6)
BAND = "#c9c7bf"  # a block's token row
PASS_DASH = (0, (2.6, 1.6))  # the reversal's loop
FS_MATH = FS_TEXT + 1  # a formula on a line of its own: Computer Modern reads a size smaller than the sans beside it
FIG1V2_CALLOUTS = {  # the first version's callouts, word for word, on three lines for the narrower panels
    "readout": [[("The interface ", {}), ("distorts", dict(color=SERVED, fontweight="bold"))], [("the intent $a_1$ into an", {})],
                [("off-policy command $x_1$ …", {})]],
    "noise": [[("… ", {}), ("$U_\\phi$", dict(color=SERVED)), (" takes it back", {})], [("along the task's flow", {})],
              [("$T_\\psi, b_\\psi$", dict(color=TASK_COLOR)), (", to ", {}), ("typical noise", EMPHASIS), (" …", {})]],
    "policy": [[("… which the task's flow", {})], [("maps to a ", {}), ("new skill", EMPHASIS), (" the", {})], [("frozen policy lacks.", {})]]}
ICONS = {name: ASSETS / f"fig1_{name}.svg" for name in ("user", "robot", "trained", "frozen", "scene")}  # cut from the
# authors' Illustrator drawing of the first version (the head and its thought, the arm, the flame and snowflake, the camera images)
INPUT_TILES = ("noise", "decoding", "low_dof", "misperception")  # the interface examples of that drawing's panel a (random
# noise, decoding error, low-DOF control, misperception and delay), each cut into assets/fig1_input_<name>.svg (the reach's
# paths and the pictogram, the drawing's own raster beside it as a PNG) without its frame and its label
TILE_ASPECT = 44.93 / 71.89  # a tile's height over its width (those files' viewBox, in points)


def inch_axes(fig, z=1):
    """A figure-wide axes whose data units are inches from the figure's bottom left."""
    ax = fig.add_axes([0, 0, 1, 1], zorder=z)
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    ax.set(xlim=(0, fig.get_figwidth()), ylim=(0, fig.get_figheight()))
    return ax


def rbox(ax, x, y, w, h, r, z=2, **style):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", zorder=z, **style))


def head(ax, tip, direction, color=LANE, size=0.075, z=6):
    """A filled arrowhead with its tip at tip, pointing along direction."""
    d = unit(direction)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    ax.add_patch(Polygon([tip, tip - size * d + 0.45 * size * n, tip - size * d - 0.45 * size * n], closed=True, facecolor=color,
                         edgecolor="none", zorder=z))


def wire(ax, points, color=LANE, lw=0.9, ls="-", arrow=True, z=3):
    """A polyline with an arrowhead at its end."""
    pts = np.asarray(points, float)
    end = pts[-1] - 0.06 * unit(pts[-1] - pts[-2]) if arrow else pts[-1]
    ax.plot(*np.r_[pts[:-1], [end]].T, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", solid_joinstyle="round")
    if arrow:
        head(ax, pts[-1], pts[-1] - pts[-2], color, z=z + 0.1)


def port(ax, x, y, edge, w=0.22, h=0.09):
    """The white token where a pass's loop runs through a block."""
    rbox(ax, x - w / 2, y - h / 2, w, h, h / 2, z=4, facecolor="white", edgecolor=edge, lw=0.6)


def pass_loop(ax, x, top, turn, enter, dashed, half=0.05):
    """A pass's loop through its blocks, hung from its state's pill at top: the state runs down the left leg into the
    action expert (an arrowhead at enter), turns inside it at turn, and the velocity the blocks make of it runs up the
    right leg back into the state."""
    th = np.linspace(np.pi, 2 * np.pi, 24)
    ax.plot(np.r_[x - half, x + half * np.cos(th), x + half], np.r_[top, turn + half + half * np.sin(th), top], color=LANE, lw=1.0,
            ls=PASS_DASH if dashed else "-", zorder=5, solid_capstyle="butt")
    head(ax, (x - half, enter), (0, -1), size=0.07)
    head(ax, (x + half, top), (0, 1), size=0.07)


def token_block(ax, x, y, w, h, tokens=0, band=0.08):
    """A block of the flow policy as the pi0.5 paper draws one: a white body under a token row (and over one, with tokens
    small pills on each)."""
    rbox(ax, x, y, w, h, 0.04, z=2, facecolor="white", edgecolor=LANE, lw=0.7)
    rows = (y + h - band, y) if tokens else (y + h - band,)
    for by in rows:
        rbox(ax, x, by, w, band, 0.04, z=2.1, facecolor=BAND, edgecolor=LANE, lw=0.7)
        for cx in np.linspace(x, x + w, tokens + 2)[1:-1] if tokens else ():
            rbox(ax, cx - 0.05, by + band / 2 - 0.02, 0.1, 0.04, 0.02, z=2.2, facecolor="white", edgecolor=LANE, lw=0.4)


def icon_svg(fig, name, x, y, scale=1.0):
    """One of ICONS at (x, y) inches (its bottom left), over the architecture's boxes."""
    ax, w, h = draw_svg(fig, ICONS[name], x, y, scale)
    ax.set_zorder(3)
    return w, h


def input_tiles(fig, ax, x0, top, width, gap=0.03):
    """The interface examples as a block two tiles wide, (x0, top) inches its top left: each of INPUT_TILES in a frame
    of the panels' grey, in reading order, none labelled. Returns the block's height."""
    w = (width - gap) / 2
    h = w * TILE_ASPECT
    for i, name in enumerate(INPUT_TILES):
        x, y = x0 + (i % 2) * (w + gap), top - h - (i // 2) * (h + gap)
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=PANEL_EDGE, lw=0.5, zorder=1.8))
        tile, _, _ = draw_svg(fig, ASSETS / f"fig1_input_{name}.svg", x, y, w * 72 / 71.89)
        tile.set_zorder(3)
    rows = -(-len(INPUT_TILES) // 2)
    return rows * h + (rows - 1) * gap


def architecture(fig, ax):
    """Panel a: the frozen flow policy (VLM backbone, action expert) with MARS's two modules on the expert, and the two
    passes as loops. A pass's state hangs in a pill on the top row; its loop runs down through every block that acts in
    the pass and back up, once per flow step, so each module is seen to act at every step: the user module on the
    reversal's loop only, the task module and the expert on both. The top row reads left to right: the reversal's state
    (the command enters it), the noise it ends at, the flow matching's state (the action leaves it for the robot above).
    The user sits in the top left corner over the command's arrow f(a_1), which runs under the user and up into the
    reversal's state; the interface examples (input_tiles) hang under that arrow, centred on it, to show what f does to
    a reach. Returns the panel's right edge."""
    x0, x1 = 1.17, 2.5                       # the blocks over the two lanes
    xr, xg = x0 + 0.155, x1 - 0.155          # the reversal's and the flow matching's lane
    mid = (xr + xg) / 2
    row = 2.12                               # the top row's height
    user, task, mars = dict(color=SERVED), dict(color=TASK_COLOR), dict(color=ARM_COLOR[MARS_KEY])
    name = dict(fontsize=FS_TEXT, fontweight="bold", ha="center", va="center")
    # the frozen flow policy
    rbox(ax, 0.04, 0.04, x1 + 0.02, 0.89, 0.06, z=1, **FROZEN_BOX)
    icon_svg(fig, "frozen", 0.07, 0.96)
    ax.text(0.2, 1.005, "flow policy", fontsize=FS_TEXT, fontweight="bold", color=INK_2, ha="left", va="center")
    token_block(ax, 0.09, 0.37, 0.88, 0.44, tokens=4)
    ax.text(0.53, 0.59, "VLM backbone", **name)
    icon_svg(fig, "scene", 0.1, 0.085, scale=0.9)
    wire(ax, [(0.24, 0.3), (0.24, 0.37)], lw=0.7)
    rbox(ax, 0.39, 0.1, 0.58, 0.15, 0.04, facecolor="#fdf3cf", edgecolor=LANE, lw=0.5)
    ax.text(0.68, 0.172, "do something", fontsize=FS_TEXT - 1, ha="center", va="center")
    wire(ax, [(0.68, 0.25), (0.68, 0.37)], lw=0.7)
    token_block(ax, x0, 0.37, x1 - x0, 0.44)
    ax.text(mid, 0.645, "action expert", **name)
    ax.text(mid, 0.5, "$v_\\theta(a_t, t \\mid o)$", fontsize=FS_MATH, ha="center", va="center")
    # MARS: the task module over both lanes, the user module over the reversal's
    rbox(ax, x0 - 0.06, 1.02, x1 - x0 + 0.12, 0.79, 0.06, z=1.5, **MARS_BOX)
    rbox(ax, x0, 1.07, x1 - x0, 0.32, 0.05, facecolor=TASK_FILL, edgecolor=TASK_COLOR, lw=0.8)
    ax.text(mid, 1.295, "task module", **name, **task)
    ax.text(mid, 1.155, "$T_\\psi, b_\\psi(a_t, t \\mid o)$", fontsize=FS_MATH, ha="center", va="center", **task)
    rbox(ax, x0, 1.44, 0.97, 0.32, 0.05, facecolor=READOUT_FILL, edgecolor=SERVED, lw=0.8)
    ax.text(x0 + 0.62, 1.665, "user module", **name, **user)
    ax.text(x0 + 0.62, 1.525, "$U_\\phi(x_t, t)$", fontsize=FS_MATH, ha="center", va="center", **user)
    icon_svg(fig, "trained", mid - 0.26, 1.83)
    ax.text(mid - 0.12, 1.895, MARS, fontsize=FS_TITLE, fontweight="bold", ha="left", va="center", **mars)
    # the observation tokens, read by the expert and by the task module
    wire(ax, [(0.97, 0.59), (x0, 0.59)], lw=0.8)
    wire(ax, [(1.07, 0.59), (1.07, 1.23), (x0, 1.23)], lw=0.8)
    ax.add_patch(Circle((1.07, 0.59), 0.016, facecolor=LANE, edgecolor="none", zorder=3.2))
    ax.text(1.07, 0.49, "$o$", fontsize=FS_MATH, color=INK_2, ha="center", va="center")
    # the passes' loops and the tokens where they run through a block
    for x, blocks, dashed in ((xr, ((1.6, SERVED), (1.23, TASK_COLOR), (0.77, LANE)), True), (xg, ((1.23, TASK_COLOR), (0.77, LANE)), False)):
        for y, edge in blocks:
            port(ax, x, y, edge)
        pass_loop(ax, x, row - 0.075, 0.47, 0.82, dashed)
    # the top row: the reversal's state, the noise, the flow matching's state, in the wires' grey
    for x, w, text in ((xr, 0.3, "$x_t$"), (mid, 0.28, "$\\hat a_0$"), (xg, 0.3, "$a_t$")):
        rbox(ax, x - w / 2, row - 0.075, w, 0.15, 0.075, z=6, facecolor="white", edgecolor=LANE, lw=0.7)
        ax.text(x, row - 0.005, text, fontsize=FS_MATH, ha="center", va="center", zorder=7)
    wire(ax, [(xr + 0.15, row), (mid - 0.14, row)])
    wire(ax, [(mid + 0.14, row), (xg - 0.15, row)])
    ax.text(mid, row + 0.105, "noise", fontsize=FS_TEXT - 0.5, color=INK_2, ha="center", va="bottom")
    # the user over the command's arrow, the arrow over examples of the interface f (the examples, the arrow and its
    # label share a centre line); the robot, which the action leaves for
    run, tiles = row - 0.16, (0.04, 1.06)    # the arrow's height; the examples' left and right edges
    centre = sum(tiles) / 2
    icon_svg(fig, "user", 0.05, run + 0.04, scale=0.95)
    ax.text(0.17, run + 0.49, "user", **name)
    reach = centre - 0.195                   # the arrow's half length: it leaves the user's bust, its centre the examples'
    wire(ax, [(centre - reach, run + 0.05), (centre - reach, run), (centre + reach, run), (centre + reach, row), (xr - 0.15, row)])
    ax.text(centre, run + 0.03, "$f(a_1)$", fontsize=FS_MATH, ha="center", va="bottom")
    input_tiles(fig, ax, tiles[0], run - 0.05, tiles[1] - tiles[0])
    rw, rh = icon_svg(fig, "robot", xg - 0.2, row + 0.21, scale=0.8)
    wire(ax, [(xg, row + 0.075), (xg, row + 0.21)])
    ax.text(xg + 0.04, row + 0.13, "$\\hat a_1$", fontsize=FS_MATH, ha="left", va="center")
    ax.text(xg - 0.25, row + 0.21 + rh / 2, "robot", **{**name, "ha": "right"})
    return x1 + 0.06


def draw_fig1_v2():
    """The second version of Figure 1 as a figure: a, the architecture with each pass a loop over the flow steps; b, the
    first version's panel c (the method on made-up densities), narrowed to stand beside it, its key under the noise."""
    fig = plt.figure(figsize=(FULL_W, FIG1V2_H))
    edge = architecture(fig, inch_axes(fig))
    spec = {**pipeline_schematic(), "callouts": FIG1V2_CALLOUTS, "band": 0.47, "panel_w": 1.24, "gap": 1.43, "noise_w": 1.34,
            "bracket": 0.27}
    y0 = 0.2
    right, _ = schematic(fig, edge + 0.11, y0, spec)
    handles, labels = method_legend(["policy", "task", "intent_density", "readout", "mars", "frs"])
    fig.legend(*row_major(handles, labels, 2), loc="lower right", bbox_to_anchor=inches(fig, right, y0 - 0.03), ncol=2,
               fontsize=FS_LEGEND, handlelength=1.6, handletextpad=0.5, borderaxespad=0, labelspacing=0.4, columnspacing=1.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    for x, letter in ((0.005, "a"), (edge + 0.03, "b")):
        panel_label(fig, x / FULL_W, 0.995, letter)
    return fig


def build_fig1_v2(out):
    """fig1_method_v2 (the first version, fig1_method, is kept in Illustrator by the authors): without the first's panel a."""
    paper_style()
    png = save(draw_fig1_v2(), out, "fig1_method_v2")
    write_stats(out, "fig1v2", dict(
        schematic="panel a draws the architecture in code (architecture), each pass a loop through the blocks that act in "
                  "it, its icons cut from the authors' Illustrator figure (assets/fig1_*.svg), and under the command's "
                  "arrow that figure's interface examples without their labels (assets/fig1_input_*.svg); panel b is the first "
                  "version's panel c (pipeline_schematic, made-up densities), narrowed, its key under the noise panel",
        inputs=list(INPUT_TILES)))
    return png


# ================================================================ Figure 2d: the cursor user study


STUDY_DIRS = ("cursor_study",)  # under results/: the study's sessions (study_T<t>_U<k>, condition_grid.yaml) and those
# recorded with the short protocols (study_short_U<k>, T1 under condition_study.yaml, 2026-11-24/25), told by protocol
STUDY_GROUPS = tuple(((t,), t) for t in ("T1", "T2", "T3", "T4", "T5"))  # panel d's groups, as panel b's tasks
OBSTACLE_TASKS = ("T2", "T3", "T4", "T5")  # pooled in the stats the text quotes
STACK = ("hit", "collision", "wrong_target", "timeout")  # panel d's bars, bottom up: the arm's colour, then the grays' ramp


def study_sessions(results):
    """Every logged trial of the study, by session: {(folder, participant, protocol, visit): [trial]}. A session is one
    participant's visit under one protocol (a user profile, and a task), counted separately when a participant plays
    several; the calibration runs are left out."""
    sessions = {}
    for study in STUDY_DIRS:
        root = Path(results) / study
        if not root.exists():
            continue
        runs = [r for r in find_runs(root) if r[0] != "sim" and not r[1].endswith("_calibration")]
        trials, _ = load_trials(runs)
        for r in trials:
            protocol, visit = r["run"].rsplit("_s", 1)[0], r["run"].rsplit("_s", 1)[1].split("_")[0]
            sessions.setdefault((study, r["participant"], protocol, int(visit)), []).append(r)
    return sessions


def group_rates(sessions, tasks):
    """Per session that played the tasks: each arm's success (%) over those tasks' trials."""
    out = {}
    for key, trials in sessions.items():
        own = [r for r in trials if r["task"] in tasks]
        if not own:
            continue
        out[key] = {arm: 100 * float(np.mean([r["outcome"] == "hit" for r in own if r["arm"] == arm])) for arm in ARMS
                    if any(r["arm"] == arm for r in own)}
    return out


def outcome_shares(sessions, tasks):
    """Each arm's share of trials per outcome (%) on the tasks: the mean, over the sessions that played them, of the
    session's own shares (the session is the unit, as in group_rates)."""
    per = {}
    for trials in sessions.values():
        for arm in ARMS:
            own = [r["outcome"] for r in trials if r["task"] in tasks and r["arm"] == arm]
            if own:
                per.setdefault(arm, []).append([100 * own.count(o) / len(own) for o in STACK])
    return {arm: dict(zip(STACK, np.mean(v, 0).tolist())) for arm, v in per.items()}


def draw_study_outcomes(fig, sessions, rect):
    """Panel d: how the real users' trials ended, per task and arm: a stacked bar of the outcomes' shares, success in
    the arm's colour, then collisions, wrong targets and timeouts in grays (outcome_shares: the mean of the task's
    sessions' shares), the bar's success written over it on one line, at the size at which two digits and a gap fit the
    bar's slot (small in a narrow panel). Each task keeps its slot, named with its number of sessions, an empty one
    marked as such; the outcomes' key is the caller's to place (outcome_key). Returns {task: {arm: {outcome: share}}}."""
    ax = fig.add_axes(rect)
    width, inset = 0.9 / len(ARMS), 0.94   # an arm's slot in the task's; the bar's part of it
    size = min(FS_TEXT - 1, width / len(STUDY_GROUPS) * rect[2] * fig.get_figwidth() * 72 / 1.3)   # two digits are 1.1 em wide
    lift = 1.2 * 100 / (rect[3] * fig.get_figheight() * 72)                                        # 1.2 pt, in percent
    out, counts = {}, []
    for i, (tasks, label) in enumerate(STUDY_GROUPS):
        shares = outcome_shares(sessions, tasks)
        counts.append(len(group_rates(sessions, tasks)))
        if not shares:
            ax.text(i, 50, "no sessions\nyet", ha="center", va="center", fontsize=FS_TEXT, color=INK_2, style="italic")
            continue
        out[label] = {arm: {o: round(v, 1) for o, v in sh.items()} for arm, sh in shares.items()}
        for k, arm in enumerate(a for a in ARMS if a in shares):
            x0, bottom = i - 0.45 + k * width, 0.0
            for o in STACK:
                v = shares[arm][o]
                if v <= 0:
                    continue
                color = ARM_COLOR[arm] if o == "hit" else OUTCOME_GRAY[o]
                ax.add_patch(Rectangle((x0 + (1 - inset) / 2 * width, bottom), inset * width, v, facecolor=color, edgecolor="white",
                                       lw=0.5, zorder=2))
                bottom += v
            ax.text(x0 + width / 2, 100 + lift, f"{shares[arm]['hit']:.0f}", ha="center", va="bottom", fontsize=size, color=INK,
                    weight="semibold" if arm == MARS_KEY else "normal", clip_on=False)
    ax.set(xlim=(-0.5, len(STUDY_GROUPS) - 0.5), ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xticks=range(len(STUDY_GROUPS)))
    ax.set_xticklabels([f"{label}\nn = {n}" for (_, label), n in zip(STUDY_GROUPS, counts)], fontsize=FS_TICK, linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("Trials (%)", labelpad=1)
    return out


def outcome_key():
    """Panel d's key: (handles, labels, handler map), success as the four arms' colours side by side."""
    success = tuple(Rectangle((0, 0), 1, 1, facecolor=ARM_COLOR[a], lw=0) for a in ARMS)
    handles = [success] + [Rectangle((0, 0), 1, 1, facecolor=OUTCOME_GRAY[o], lw=0) for o in STACK[1:]]
    return handles, [OUTCOME_LABEL[o] for o in STACK], {tuple: HandlerTuple(ndivide=None, pad=0)}


# ================================================================ Figure 3: LIBERO


LIBERO_RUNS = Path("libero_sim") / "replication" / "users"  # under results/: <user>/test/<arm>/<run>/trial_*.npz (user_study.sh)
LIBERO_USERS = {"rotation": "U1\nrotation 60°", "lowdof": "U2\nno vertical", "lag": "U3\nlag + turn"}  # the users, as
# libero/configs/users/<user>.yaml name them: a fixed 3-D rotation of 60 degrees, the command's vertical component
# dropped, a lag-and-turn field
LIBERO_ARMS = ("fc", "frs", "mars")  # drawing order. The ablation "frs_shallow" (FRS at MARS's depth and prefix without the
# module) is left out of the extended abstract's figure; put it back before "mars" to draw it beside MARS (its label and
# colour are kept below, and fig3_libero_ablation.pdf is that figure)
LIBERO_LABEL = {"fc": "Flow control", "frs": "FRS", "frs_shallow": f"FRS at {MARS}'s setting, no module", "mars": MARS}
LIBERO_COLOR = {"fc": ARM_COLOR["flow_control"], "frs": ARM_COLOR["frs"], "frs_shallow": "#a39e93", "mars": ARM_COLOR[MARS_KEY]}
LIBERO_EXAMPLES = ("3d9c5dda", "d27c18ea", "4832be44", "9eb1e0a4")  # panel c's resets (pair ids' first 8 characters), the
# rotation user's, one per task: MARS succeeds and every other arm fails on each (tasks 1, 6, 4, 7)
LIBERO_OBJECTS = {"akita_black_bowl_1": "bowl", "cream_cheese_1": "cheese", "wine_bottle_1": "bottle", "plate_1": "plate",
                  "wooden_cabinet_1": "cabinet", "flat_stove_1": "stove", "wine_rack_1": "rack"}
LIBERO_TARGETS = {8: ("akita_black_bowl_1", "plate_1"), 6: ("cream_cheese_1", "akita_black_bowl_1"),
                  1: ("akita_black_bowl_1", "flat_stove_1"), 4: ("akita_black_bowl_1", "wooden_cabinet_1"),
                  5: ("plate_1", "flat_stove_1"), 7: ("flat_stove_1",)}  # each task's object and destination
LIBERO_TASK = {1: "bowl on the stove", 4: "bowl on the cabinet", 5: "plate to the stove", 6: "cheese in the bowl",
               7: "turn on the stove", 8: "bowl on the plate"}  # panel c's titles
LIBERO_BOX = ((-0.47, 0.16), (-0.3, 0.27), (0.88, 1.2))  # panel c's extent (m): x, y, z
FIG3_H = 2.3  # in (3.05 before the paper's page budget): the scene 1.55 square, the bars 1.45 high, panel c's rows 0.86 apart
LIBERO_ZOOM = 1.5  # panel c's 3-D zoom: its axes are wider than tall, and the drawing is fitted to the shorter side


def libero_data(results):
    """Every test trial of the LIBERO study, per user and arm: {user: {arm: [trial]}}, a trial a dict of its record's
    fields the figure uses, its pair id (the shared reset) and the video beside it."""
    root = Path(results) / LIBERO_RUNS
    keep = ("task_id", "task_description", "success", "eef_pos", "object_names", "object_pos", "pair_id", "init_state_id")
    out = {}
    for user in LIBERO_USERS:
        out[user] = {}
        for arm in LIBERO_ARMS:
            runs = sorted((root / user / "test" / arm).glob("*/"))
            if len(runs) != 1:
                raise FileNotFoundError(f"{root / user / 'test' / arm}: expected one run, found {len(runs)}")
            trials = []
            for f in sorted(runs[0].glob("trial_*.npz")):
                z = np.load(f, allow_pickle=False)
                trials.append({k: z[k].item() if z[k].ndim == 0 else z[k] for k in keep} | {"video": f.with_suffix(".mp4")})
            out[user][arm] = trials
    return out


def wilson(k, n, z=1.96):
    """[rate, lower, upper] (%), the Wilson 95% interval."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [100 * p, 100 * (c - h), 100 * (c + h)]


def video_frame(path, k=0):
    """Frame k of a trial's video (the agent view), as an image array, through ffmpeg."""
    png = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{k})", "-frames:v", "1",  # nosec B603 B607
                          "-f", "image2pipe", "-vcodec", "png", "-"], check=True, capture_output=True).stdout
    import io
    return plt.imread(io.BytesIO(png), format="png")


def draw_libero_bars(ax, L):
    """Success per user and arm: a light bar to the pooled success (60 trials), its Wilson 95% interval in ink, each task's
    success (10 trials) as a dot, the arms of a user side by side; MARS's value in bold."""
    users = list(LIBERO_USERS)
    width = 0.85 / len(LIBERO_ARMS)
    stats = {}
    for i, user in enumerate(users):
        left = i - width * len(LIBERO_ARMS) / 2
        for k, arm in enumerate(LIBERO_ARMS):
            trials = L[user][arm]
            m, lo, hi = wilson(sum(t["success"] for t in trials), len(trials))
            tasks = sorted({t["task_id"] for t in trials})
            per_task = [100 * np.mean([t["success"] for t in trials if t["task_id"] == task]) for task in tasks]
            stats[f"{user}|{arm}"] = dict(success_wilson=[round(v, 1) for v in (m, lo, hi)], n=len(trials),
                                          per_task={str(task): round(v, 1) for task, v in zip(tasks, per_task)})
            x0 = left + k * width
            xc = x0 + width / 2
            color = LIBERO_COLOR[arm]
            ax.add_patch(Rectangle((x0 + 0.06 * width, 0), 0.88 * width, m, facecolor=color, alpha=0.18, lw=0, zorder=1))
            ax.plot([x0 + 0.06 * width, x0 + 0.94 * width], [m, m], color=color, lw=2.0, zorder=3)
            ax.plot([xc, xc], [lo, hi], color=INK, lw=0.8, zorder=3.5, solid_capstyle="butt")
            jitter = np.linspace(-0.22, 0.22, len(per_task)) * width
            ax.scatter(xc + jitter, per_task, s=5, color=color, edgecolor="white", lw=0.3, zorder=4)
            ax.text(xc, max(hi, max(per_task)) + 3, f"{m:.0f}", ha="center", va="bottom", fontsize=FS_TEXT, color=INK,
                    weight="bold" if arm == "mars" else "normal")
    ax.set(xlim=(-0.5, len(users) - 0.5), ylim=(0, 112), yticks=[0, 25, 50, 75, 100], xticks=range(len(users)))
    ax.set_xticklabels([LIBERO_USERS[u] for u in users], fontsize=FS_TICK, linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("Success (%)", labelpad=1)
    return stats


def draw_libero_paths(ax, L, pid, user="rotation"):
    """One shared reset in 3-D, seen as panel a's frame shows the scene (the robot at the back; that frame is mirrored
    left to right against the simulator's y, so y is drawn negated to match it): the table, the objects where they start
    (the task's object and its destination as the scenes' target, named), and each arm's gripper path, MARS on top."""
    by_arm = {arm: next(t for t in L[user][arm] if t["pair_id"].startswith(pid)) for arm in LIBERO_ARMS}
    first = by_arm["mars"]
    names = [str(n) for n in first["object_names"]]
    targets = LIBERO_TARGETS.get(first["task_id"], ())
    (x0, x1), (y0, y1), (z0, z1) = LIBERO_BOX
    table = z0 + 0.02
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax.add_collection3d(Poly3DCollection([[(x0, -y0, table), (x1, -y0, table), (x1, -y1, table), (x0, -y1, table)]],
                                         facecolor="#f3f1ea", edgecolor=GRID, lw=0.5, zorder=0))
    pos = dict(zip(names, first["object_pos"][0]))
    for name, p in pos.items():
        target = name in targets
        style = TARGET_STYLE if target else dict(facecolor="#ecebe6", edgecolor="#b5b3ab", lw=0.6)
        ax.scatter([p[0]], [-p[1]], [table], s=28 if target else 18, c=[style["facecolor"]], edgecolors=[style["edgecolor"]],
                   linewidths=style["lw"], depthshade=False, zorder=2)
    for arm in LIBERO_ARMS:
        e = by_arm[arm]["eef_pos"]
        mars = arm == "mars"
        ax.plot(e[:, 0], -e[:, 1], e[:, 2], color=LIBERO_COLOR[arm], lw=1.3 if mars else 0.8, alpha=1 if mars else 0.85,
                zorder=5 if mars else 3)
    e = first["eef_pos"]
    ax.scatter([e[0, 0]], [-e[0, 1]], [e[0, 2]], s=9, c=[INK], depthshade=False, zorder=6)
    ax.set(xlim=(x0, x1), ylim=(-y1, -y0), zlim=(z0, z1))
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=LIBERO_ZOOM)
    ax.view_init(elev=38, azim=0)
    ax.set_axis_off()
    ax.apply_aspect()   # a 3-D axes is shrunk to a square when drawn: take that position now, for the title and the names
    title = ax.text2D(0.5, -0.05, LIBERO_TASK.get(first["task_id"], first["task_description"]), transform=ax.transAxes,
                      fontsize=FS_TICK, color=INK, ha="center", va="top")   # under the table
    paths = [np.c_[t["eef_pos"][:, 0], -t["eef_pos"][:, 1], t["eef_pos"][:, 2]] for t in by_arm.values()]
    on_table = lambda n: np.array([pos[n][0], -pos[n][1], table])  # noqa: E731
    place_labels(ax, [(on_table(n), LIBERO_OBJECTS.get(n, n)) for n in targets], np.concatenate(paths),
                 avoid=[title.get_window_extent(ax.figure.canvas.get_renderer()).extents],
                 others=[on_table(n) for n in pos if n not in targets])
    return dict(task=first["task_id"], init_state=first["init_state_id"], success={arm: bool(t["success"]) for arm, t in by_arm.items()})


def place_labels(ax, marks, points, gap=0.065, avoid=(), others=()):
    """Name each mark ((x, y, z), text) of a 3-D axes beside it, on whichever of eight sides covers the fewest of `points`
    ([N, 3], the drawn paths) and the other marks and names, as figure text (drawn over every panel). gap: inches;
    avoid: boxes (x0, y0, x1, y1) in display units that no name may cover (the panel's title); others: the places
    (x, y, z) of marks without a name, which no name may cover either."""
    from mpl_toolkits.mplot3d import proj3d
    fig = ax.figure
    ax.apply_aspect()   # the marks' places on the page are those of the drawn (square) axes, not of the rectangle asked for
    r = fig.canvas.get_renderer()
    proj = ax.get_proj()
    screen = lambda xyz: ax.transData.transform(np.c_[proj3d.proj_transform(*np.asarray(xyz, float).T, proj)[:2]])  # noqa: E731
    pts = screen(points)
    anchors = screen([m for m, _ in marks])
    g = gap * fig.dpi
    sides = [((1, 0), "left", "center"), ((-1, 0), "right", "center"), ((0, 1), "center", "bottom"), ((0, -1), "center", "top"),
             ((0.8, 0.8), "left", "bottom"), ((-0.8, 0.8), "right", "bottom"), ((0.8, -0.8), "left", "top"), ((-0.8, -0.8), "right", "top")]
    taken = [(a[0] - g, a[1] - g, a[0] + g, a[1] + g) for a in anchors] + [tuple(b) for b in avoid]   # the marks themselves
    if len(others):
        h = 0.04 * fig.dpi   # an unnamed mark's half-width
        taken += [(o[0] - h, o[1] - h, o[0] + h, o[1] + h) for o in screen(others)]
    for (_, text), a in zip(marks, anchors):
        probe = fig.text(0, 0, text, fontsize=FS_TICK)
        bb = probe.get_window_extent(r)
        probe.remove()
        w, h = bb.width, bb.height
        best = None
        for k, ((dx, dy), ha, va) in enumerate(sides):
            x, y = a[0] + dx * g, a[1] + dy * g
            x0 = x - {"left": 0, "right": w, "center": w / 2}[ha]
            y0 = y - {"bottom": 0, "top": h, "center": h / 2}[va]
            box = (x0, y0, x0 + w, y0 + h)
            hits = ((pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) & (pts[:, 1] >= box[1]) & (pts[:, 1] <= box[3])).sum()
            clash = sum(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken)
            score = (hits + 50 * clash, k)   # ties keep the side listed first
            if best is None or score < best[0]:
                best = (score, x, y, ha, va, box)
        _, x, y, ha, va, box = best
        taken.append(box)
        fig.text(*fig.transFigure.inverted().transform((x, y)), text, fontsize=FS_TICK, color=INK, ha=ha, va=va, zorder=10)


def build_fig3(out, results):
    paper_style()
    L = libero_data(results)
    fig = plt.figure(figsize=(FULL_W, FIG3_H))
    # a: the scene, the first frame of panel c's first MARS trial
    first = next(t for t in L["rotation"]["mars"] if t["pair_id"].startswith(LIBERO_EXAMPLES[0]))
    ax = fig.add_axes([*inches(fig, 0.1, 0.55), *inches(fig, 1.55, 1.55)])
    ax.imshow(video_frame(first["video"]))
    ax.set(xticks=[], yticks=[])
    frame(ax)
    # b: success per user and arm, each user's glyph under its name
    rect = [*inches(fig, 2.25, 0.6), *inches(fig, 2.25, 1.45)]
    ax = fig.add_axes(rect)
    stats = draw_libero_bars(ax, L)
    # c: four shared resets in 3-D, the rotation user's, two to a row
    examples = {}
    for k, pid in enumerate(LIBERO_EXAMPLES):
        r, c = divmod(k, 2)
        ax = fig.add_axes([*inches(fig, 4.74 + c * 1.13, 1.44 - r * 0.86), *inches(fig, 1.1, 0.76)], projection="3d", computed_zorder=False)
        ax.set_facecolor("none")   # so a neighbour's labels are not covered: the left column drawn over the right
        ax.set_zorder(2 - c)
        examples[pid] = draw_libero_paths(ax, L, pid)
    handles = [plt.Line2D([], [], color=LIBERO_COLOR[a], lw=4, solid_capstyle="butt") for a in LIBERO_ARMS]
    fig.legend(handles, [LIBERO_LABEL[a] for a in LIBERO_ARMS], loc="center", bbox_to_anchor=(0.5, 0.1 / FIG3_H), ncol=len(handles),
               fontsize=FS_LEGEND, handlelength=1.1, columnspacing=1.3, handletextpad=0.45, borderaxespad=0)
    for x, letter in ((0.005, "a"), (1.83 / FULL_W, "b"), (4.72 / FULL_W, "c")):
        panel_label(fig, x, 0.99, letter)
    png = save(fig, out, "fig3_libero")
    write_stats(out, "fig3", dict(
        users={u: v.replace("\n", " ") for u, v in LIBERO_USERS.items()}, arms={a: LIBERO_LABEL[a] for a in LIBERO_ARMS},
        success=stats, examples=examples,
        note="LIBERO-Goal tasks 1, 4, 5, 6, 7, 8, 10 test trials each per arm on shared resets (user_study.sh); success with a "
             "Wilson 95% interval over the 60 trials, a dot per task; FC at gain 1.5, each arm at its tuned setting"))
    return png


# ================================================================ Figure 2: the simulated cursor grid


TASK_SEEDS = (11, 5, 8, 2, 7)  # one sampled layout per task for the illustration
SEED_RUNS = tuple(f"grid_s{k}" for k in range(5))  # the grid's runs (configs/grid.yaml), under results/cursor_sim/sweeps, one per
# training seed: 0 is the grid of record, tuned; 1-4 retrain every module and fine-tuned policy on its own draw of the
# demonstrations and are tested at seed 0's settings on the grid's trials (teleop trains nothing, so every seed has the grid's)
FT_ARM = "ft_mars_user"   # the policy fine-tuned on each obstacle task's 300 demonstrations (as many as its task module's),
# with the user modules refitted on it
GRID_BASELINES = ("teleop", "ft_flow_control", "ft_frs")
N_BOOT = 4000  # bootstrap draws for the 95% CIs over the seeds, then the trials
ROLLOUT_SEED = 7  # panel a's trials
FIG2_H = 4.07  # in, one column (COL_W): a (the users x tasks matrix) over b (the simulated users' success per task) over c
# (success against demonstration time) beside d (the real users' outcomes per task), each key centred over the first panel
# that uses it (the methods' over b, the outcomes' over d's numbers, in one line at the size d's width takes), c as high
# as d with its numbers and key; positions in inches from the bottom


def grid_data(results):
    """The grid's runs, one per training seed found (seed 0 is required; D["cell"](u, t, k) is run k's cell, the seed
    D["seeds"][k]). Every run is on the grid's trials, so methods compare trial for trial within a seed and a cell's
    numbers average over the seeds."""
    sweeps = Path(results) / "cursor_sim" / "sweeps"
    seeds = [k for k, run in enumerate(SEED_RUNS) if k == 0 or (sweeps / run / "test.json").exists()]
    runs = [json.loads((sweeps / SEED_RUNS[k] / "test.json").read_text()) for k in seeds]
    grid = runs[0]
    for k, run in zip(seeds[1:], runs[1:]):
        if run["test"].keys() != grid["test"].keys() or any(c["trials"]["side"] != grid["test"][key]["trials"]["side"]
                                                             for key, c in run["test"].items()):
            raise ValueError(f"seed {k}'s run ({SEED_RUNS[k]}) is not on the grid's trials")
    G = grid["args"]["sweep"]["grid"]
    users, tasks, noise = G["users"], G["tasks"], G["noises"][0]
    train = yaml.safe_load((config.CONFIG_DIR / "grid.yaml").read_text())["grid"]["train"]
    return dict(G=G, runs=runs, seeds=seeds, users=users, tasks=tasks, noise=noise, leads={},
                methods=[m for m in GRID_METHODS if m in grid["args"]["sweep"]["methods"]],
                obstacle_tasks=[t for t in tasks if G["cells"][f"{users[0]}x{t}"]["obstacle"]],
                cell=lambda u, t, k=0: runs[k]["test"][f"{u}x{t}|{noise}"], train={tuple(p) for p in train},
                test_n=grid["args"]["test_trials"])


def seed_values(D, u, t, m, key="success"):
    """A method's metric in a cell (%), one value per seed."""
    return [100 * D["cell"](u, t, k)["metrics"][m][key] for k in range(len(D["runs"]))]


def seed_mean(D, u, t, m, key="success"):
    return float(np.mean(seed_values(D, u, t, m, key)))


def lead_ci(D, u, t, a, b, n_boot=N_BOOT):
    """a's success minus b's in a cell (points): [mean over the seeds, 95% CI]. The trials pair within a seed; the CI
    resamples the seeds, then the trials within each (the README's five-seed comparisons, with the same draws)."""
    key = (u, t, a, b, n_boot)
    if key not in D["leads"]:
        hit = lambda k, m: np.array([o == "hit" for o in D["cell"](u, t, k)["trials"]["outcome"][m]], float)
        d = [hit(k, a) - hit(k, b) for k in range(len(D["runs"]))]
        rng = np.random.default_rng(zlib.crc32(f"{u}x{t}{a}{b}".encode()))
        boot = [np.mean([d[i][rng.integers(0, len(d[i]), len(d[i]))].mean() for i in rng.integers(0, len(d), len(d))])
                for _ in range(n_boot)]
        D["leads"][key] = [100 * float(np.mean([x.mean() for x in d])), 100 * float(np.percentile(boot, 2.5)),
                           100 * float(np.percentile(boot, 97.5))]
    return D["leads"][key]


def corruption_label(spec):
    if "scale" in spec:
        return f"gain ({spec['scale'][0]:g}, {spec['scale'][1]:g})"
    if "rotation_deg" in spec:
        return f"rotation {spec['rotation_deg']:g}°"
    return f"curl {spec['curl']:g}/s"


def task_label(spec):
    if not spec:
        return "no obstacle"
    if spec["kind"] == "ring":
        return f"ring at the {spec['around']}"
    return {"wall": "wall with a gap", "disc": "disc"}[spec["kind"]]


def cell_arms(D, cell, methods, k=0):
    """Run k's arms in a cell (its sweep names that seed's modules) at the settings that run tuned."""
    u, t = cell.split("x")
    return {m: with_setting(method_arm(D["runs"][k]["args"]["sweep"], m, cell), tuned(D["cell"](u, t, k))[m]) for m in methods}


def tuned(cell):
    """A test cell's tuned settings per method (runs before the joint tuning recorded `depths`)."""
    return cell.get("settings", cell.get("depths"))


CELL_FILL = {"U": "#dbe6f5", "T": "#e5dff7", "": "white"}  # a cell whose user module, task module, or neither was trained there


def user_glyph(ax, spec):
    """A user's readout in Figure 1a's terms: the straight push the user means (ink) and where the readout sends the
    cursor (the served colour): a gain, a rotation, or for a curl force field a clockwise-bending arrow."""
    start, aim = np.array([0.3, 0.2]), np.array([0.5, 0.5])
    ax.annotate("", xy=start + aim, xytext=start, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=4.5, shrinkA=0, shrinkB=0))
    served = dict(arrowstyle="-|>", color=SERVED, lw=0.9, mutation_scale=4.5, shrinkA=0, shrinkB=0)
    if "scale" in spec:
        end = start + np.array(spec["scale"]) * aim
    elif "rotation_deg" in spec:
        c, s = np.cos(np.radians(spec["rotation_deg"])), np.sin(np.radians(spec["rotation_deg"]))
        end = start + 0.9 * np.array([[c, -s], [s, c]]) @ aim   # anticlockwise, as the readout turns it
    else:   # the curl turns the cursor clockwise, by atan(tau * curl) at steady state, and slows it
        turn = -np.arctan(spec["tau"] * spec["curl"])
        c, s = np.cos(turn), np.sin(turn)
        end = start + 0.8 * np.array([[c, -s], [s, c]]) @ aim
        served["connectionstyle"] = "arc3,rad=-0.45"
    ax.annotate("", xy=end, xytext=start, arrowprops=served)
    ax.plot(*start, "o", color=INK, ms=1.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
    frame(ax)


def draw_users_tasks(fig, D, shown, top, left=None, right=None, side=0.74, pitch=0.8, row_h=0.2, scene=0.6, glyph_gap=0.06,
                     key_gap=0.16, key_step=0.15):
    """Figure 2a: the tasks as columns, each headed by its scene with a successful MARS trial (task_rollouts); the users as
    rows, each named beside its readout's glyph; each cell MARS's success (mean over the seeds), filled by what was
    trained there (the user modules on T1, each task module on one task with one user's module in the loop; the rest
    compositions never trained together). Without left the key is on the rows to the right and the block (names to key)
    is centred on the figure; with left (inches) the block starts there and the key sits in its top left corner, over the
    names and beside the scenes, its lines key_step apart. With right as well (a one-column figure) the columns end
    there, the names and glyphs before them, and a task's name stands over its scene, the scenes having no room between
    them. top inches its top. A scene is `scene` square, centred over its column of cells `side` wide. Returns the cells'
    numbers and the block's right edge."""
    users, tasks = D["users"], D["tasks"]
    names = [f"{u}  {corruption_label(D['G']['cells'][f'{u}x{tasks[0]}']['corruption'])}" for u in users]
    key = [("", f"cells: {MARS} success (%)" if left is None else f"{MARS} success (%)"), ("U", "user module trained"),
           ("T", "task module trained"), ("", "composed at test time")]
    r = fig.canvas.get_renderer()

    def width(text):   # inches, measured on a text removed again
        probe = fig.text(0, 0, text, fontsize=FS_TICK)
        w = probe.get_window_extent(r).width / fig.dpi
        probe.remove()
        return w

    name_w = max(width(n) for n in names)
    key_w = max(width(t) + (0.22 if i else 0) for i, (_, t) in enumerate(key))
    glyph = row_h - 0.03
    grid_w = (len(tasks) - 1) * pitch + side
    block = name_w + glyph_gap + glyph + 0.1 + grid_w + key_gap + key_w
    x0 = (FULL_W - block) / 2 if left is None else left
    gx = x0 + name_w + glyph_gap          # the glyphs' left edge
    cx = gx + glyph + 0.1                 # the first column's left edge
    if right is not None:
        cx = right - grid_w
        gx = cx - 0.1 - glyph
    kx = cx + grid_w + key_gap if left is None else x0   # the key's left edge
    stop = top - (0.11 if right is not None else 0)       # the scenes' top
    for j, t in enumerate(tasks):
        sx = cx + j * pitch + (side - scene) / 2
        ax = fig.add_axes([*inches(fig, sx, stop - scene), *inches(fig, scene, scene)])
        s = shown[t]
        draw_scene(ax, s["layouts"], s["task"], obstacle_style=OBSTACLE_STYLE)
        if s["path"] is not None:
            ax.plot(s["path"][:, 0], s["path"][:, 1], color=GRID_COLOR["mars"], lw=1.0, zorder=3)
        if right is not None:
            fig.text(*inches(fig, sx + scene / 2, top), t, fontsize=FS_TEXT - 0.5, color=INK, ha="center", va="top")
        else:   # beside the scene's top left corner, in the gap between the columns
            fig.text(*inches(fig, sx - 0.025, top - 0.01), t, fontsize=FS_TEXT - 0.5, color=INK, ha="right", va="top")
        frame(ax)
    values = {}
    row_y = [stop - scene - 0.06 - (i + 1) * row_h for i in range(len(users))]   # each row's bottom
    for i, (u, y) in enumerate(zip(users, row_y)):
        spec = D["G"]["cells"][f"{u}x{tasks[0]}"]["corruption"]
        fig.text(*inches(fig, gx - glyph_gap, y + row_h / 2), names[i], fontsize=FS_TICK, color=INK, ha="right", va="center")
        user_glyph(fig.add_axes([*inches(fig, gx, y + 0.015), *inches(fig, glyph, glyph)]), spec)
        for j, t in enumerate(tasks):
            kind = "U" if t == tasks[0] else "T" if (u, t) in D["train"] else ""
            x = cx + j * pitch
            fig.patches.append(Rectangle(inches(fig, x, y + 0.01), *inches(fig, side, row_h - 0.02), transform=fig.transFigure,
                                         facecolor=CELL_FILL[kind], edgecolor=GRID, lw=0.6))
            v = seed_mean(D, u, t, "mars")
            values[f"{u}x{t}"] = round(v, 1)
            fig.text(*inches(fig, x + side / 2, y + row_h / 2), f"{v:.0f}", fontsize=FS_TEXT, color=INK, ha="center", va="center")
            if kind:
                fig.text(*inches(fig, x + 0.05, y + row_h / 2), kind, fontsize=FS_TICK, color=INK_2, ha="left", va="center")
    key_y = [y + row_h / 2 for y in row_y] if left is None else [top - 0.08 - key_step * i for i in range(len(key))]
    key_size = FS_LEGEND if left is None else FS_LEGEND - 0.5
    for i, ((kind, text), yy) in enumerate(zip(key, key_y)):   # the key, a line per row (or stacked in the corner)
        if i == 0:
            fig.text(*inches(fig, kx, yy), text, fontsize=key_size, color=INK, ha="left", va="center")
            continue
        fig.patches.append(Rectangle(inches(fig, kx, yy - 0.06), *inches(fig, 0.15, 0.12), transform=fig.transFigure,
                                     facecolor=CELL_FILL[kind], edgecolor=GRID, lw=0.6))
        fig.text(*inches(fig, kx + 0.075, yy), kind, fontsize=key_size - 0.5, color=INK_2, ha="center", va="center")
        fig.text(*inches(fig, kx + 0.2, yy), text, fontsize=key_size, color=INK, ha="left", va="center")
    return values, cx + grid_w


def task_rollouts(D, device, n=8, seed=ROLLOUT_SEED):
    """One sampled layout per task and a successful MARS trial on it: the task's trained cell (T1 with the first user),
    seed 0's modules at their tuned depth, the first success of n trials with the grid's readout noise. A vision task
    module's scene tokens are attached as the sweep attaches them (cached under checkpoints/scene/fig3)."""
    out = {}
    for t, layout_seed in zip(D["tasks"], TASK_SEEDS):
        u = next((u for u in D["users"] if (u, t) in D["train"] and t != D["tasks"][0]), D["users"][0])
        arms = cell_arms(D, f"{u}x{t}", ["mars"])
        policies, adapters = load_checkpoints(arms, device)
        arm = arms["mars"]
        task = arm_task(arm)
        layouts = sample_layouts(np.random.default_rng(layout_seed), 1, (4, 4), task)
        attach_scene(layouts, scene_sources(adapters, policies), CHECKPOINTS / "scene" / "fig3", f"{u}x{t}",
                     lambda: SceneEncoder(SCENE_VLM_PATH, device=device))
        torch.manual_seed(seed)
        recs = run_trials(arm, layouts.tile(n), ExpertAgent(), readout_for(arm, np.random.default_rng(seed + 1), D["noise"]),
                          policies[arm["model"]], adapters, device)
        hits = [i for i, r in enumerate(recs) if r["outcome"] == "hit"]
        out[t] = dict(cell=f"{u}x{t}", layouts=layouts, task=task, path=np.asarray(recs[hits[0]]["path"], float) if hits else None,
                      trial=hits[0] if hits else None, hits=len(hits), of=n)
    return out


def draw_grid_bars(fig, D, rect):
    """Panel b: success per task and method over the seeds: a light bar to the mean over the four users, the mean as a
    line with its 95% t CI over the users in ink (the user is the unit, as the session in panel d), each user's mean over the seeds as a dot
    (hollow: a cell the arm's modules were trained on), a cell's dots joined across the methods. On T1 only the four
    arms that differ."""
    ax = fig.add_axes(rect)
    users, tasks, methods = D["users"], D["tasks"], D["methods"]
    width = 0.9 / len(methods)
    ax.set(xlim=(-0.5, len(tasks) - 0.5), ylim=(0, 108), yticks=[0, 25, 50, 75, 100], xticks=range(len(tasks)))
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_ylabel("Success (%)", labelpad=1)
    ax.tick_params(axis="x", length=0)
    trained = {"mars_user", "mars_task", "mars"}
    means = {}
    r = fig.canvas.get_renderer()
    line = 1.15 * FS_TEXT / 72 / (rect[3] * fig.get_figheight()) * 108   # a value label's height, in success points
    for i, t in enumerate(tasks):
        shown = [m for m in methods if t != "T1" or m in T1_METHODS]
        left = i - width * len(shown) / 2
        labels = []
        for u in users:   # one grid cell, method to method
            ax.plot(left + width * (np.arange(len(shown)) + 0.5), [seed_mean(D, u, t, m) for m in shown], "-", color="#c9c8c1",
                    lw=0.6, zorder=2)
        for k, m in enumerate(shown):
            vals = [seed_mean(D, u, t, m) for u in users]
            mean, lo, hi = t_ci(vals)
            means[f"{t}|{m}"] = [round(mean, 1), round(lo, 1), round(hi, 1)]
            x0 = left + k * width
            xc = x0 + width / 2
            ax.add_patch(Rectangle((x0 + 0.06 * width, 0), 0.88 * width, mean, facecolor=GRID_COLOR[m], alpha=0.18, lw=0, zorder=1))
            ax.plot([x0 + 0.06 * width, x0 + 0.94 * width], [mean, mean], color=GRID_COLOR[m], lw=2.0, zorder=3)
            ax.plot([xc, xc], [lo, hi], color=INK, lw=0.8, zorder=3.5, solid_capstyle="butt")
            for u, v in zip(users, vals):
                hollow = m in trained and (u, t) in D["train"]
                ax.plot(xc, v, "o", ms=2.6, color=GRID_COLOR[m], mfc="white" if hollow else GRID_COLOR[m], mew=0.8, zorder=4)
            labels.append(ax.text(xc, min(max(max(vals), hi), 108) + 2.5, f"{mean:.0f}", ha="center", va="bottom", fontsize=FS_TEXT,
                                  color=INK, weight="semibold" if m == "mars" else "normal", clip_on=False))   # above the CI (cut at the axis top)
        for prev, cur in zip(labels, labels[1:]):   # a label that would touch its left neighbour's goes a line above it
            a, b = prev.get_window_extent(r), cur.get_window_extent(r)
            if b.x0 < a.x1 + 1.5 / 72 * fig.dpi and b.y0 < a.y1 and a.y0 < b.y1:
                cur.set_y(prev.get_position()[1] + line)
    ax.set_xticklabels([f"{t}" for t in tasks], fontsize=FS_TICK)
    return means


def build_fig2(out, results, device):
    paper_style()
    D = grid_data(results)
    sessions = study_sessions(results)
    if not sessions:
        raise FileNotFoundError(f"no study sessions under {results}/cursor_study*")
    fig = plt.figure(figsize=(COL_W, FIG2_H))
    x, y = lambda inch: inch / COL_W, lambda inch: inch / FIG2_H   # noqa: E731
    left, right, plot_h = 0.44, COL_W - 0.03, 0.8                  # the plots' left and right edges, their height
    # a: the users x tasks matrix, each task headed by its scene and a MARS trial, each cell MARS's success
    shown = task_rollouts(D, device)
    cell_values, _ = draw_users_tasks(fig, D, shown, FIG2_H - 0.04, left=0.17, right=right, side=0.4, pitch=0.43, scene=0.4,
                                      row_h=0.19, key_step=0.135)
    # b: every method on every task, simulated users, under the methods' key (b, c and d's colours); its value labels
    # stand over the axis, so the key sits above them
    b_rect = (x(left), y(1.57), x(right - left), y(plot_h))
    task_cis = draw_grid_bars(fig, D, b_rect)
    strip = dict(loc="lower center", handletextpad=0.4, borderaxespad=0, borderpad=0)   # a key centred over its panel
    top = lambda rect: rect[1] + rect[3]   # noqa: E731
    handles = [plt.Line2D([], [], color=GRID_COLOR[m], lw=4, solid_capstyle="butt") for m in D["methods"]]
    fig.legend(handles, [GRID_LABEL[m] for m in D["methods"]], bbox_to_anchor=(x((left + right) / 2), top(b_rect) + y(0.16)),
               ncol=len(handles), fontsize=FS_LEGEND - 0.5, handlelength=0.9, columnspacing=0.8, **strip)   # the size that fits b's width
    # c: on the obstacle tasks, the arms against the time spent demonstrating each; beside it d: how the real users' trials
    # ended, per task, each bar's success over it and the outcomes' key over those (c's axis takes their height)
    c_w, between, head = 1.0, 0.42, 0.12   # c's width; from c to d's axis (d's letter, ticks and label); d's numbers and key
    d_left = left + c_w + between
    c_rect, d_rect = (x(left), y(0.33), x(c_w), y(plot_h + head)), (x(d_left), y(0.33), x(right - d_left), y(plot_h))
    demo_time = draw_demo_time(fig, demo_time_data(results), c_rect, labelled=(0.5, 2, 10, 60, 180))
    study_outcomes = draw_study_outcomes(fig, sessions, d_rect)
    renderer = fig.canvas.get_renderer()
    key = max(t.get_window_extent(renderer).y1 for t in fig.axes[-1].texts) / fig.bbox.height + y(1.5 / 72)   # the key's foot:
    handles, labels, handler_map = outcome_key()                                                           # clear of d's numbers
    fig.legend(handles, labels, handler_map=handler_map, bbox_to_anchor=(x((d_left + right) / 2), key),
               ncol=len(handles), fontsize=5, handlelength=0.9, handleheight=0.8, columnspacing=0.5,
               **{**strip, "handletextpad": 0.25})   # one line: 5 pt and close set is what d's width takes
    panel_label(fig, 0.005, 0.995, "a")
    panel_label(fig, 0.005, top(b_rect) + y(0.245), "b")
    panel_label(fig, 0.005, key + y(0.09), "c")
    panel_label(fig, x(d_left - 0.37), key + y(0.09), "d")
    png = save(fig, out, "fig2_cursor")
    users, tasks, methods, seeds = D["users"], D["tasks"], D["methods"], D["seeds"]
    cells = [(u, t) for u in users for t in tasks]
    obstacle = [(u, t) for u in users for t in D["obstacle_tasks"]]
    r1 = lambda v: [round(x, 1) for x in v]
    per_cell = {f"{u}x{t}": {m: round(seed_mean(D, u, t, m), 1) for m in methods} for u, t in cells}
    best_base = {f"{u}x{t}": max(GRID_BASELINES, key=lambda b: seed_mean(D, u, t, b)) for u, t in obstacle}
    lead_best = {f"{u}x{t}": r1(lead_ci(D, u, t, "mars", best_base[f"{u}x{t}"])) for u, t in obstacle}
    over_fine_tuned = {f"{u}x{t}": r1(lead_ci(D, u, t, "mars", FT_ARM)) for u, t in obstacle}
    obstacle_per_seed = {m: [float(np.mean([100 * D["cell"](u, t, k)["metrics"][m]["success"] for u, t in obstacle]))
                             for k in range(len(seeds))] for m in methods}
    beyond = lambda leads: dict(cells=int(sum(v[1] > 0 for v in leads.values())), of=len(leads),
                                level=[c for c, v in leads.items() if v[1] <= 0])
    write_stats(out, "fig2", dict(
        names={"MARS": "user + task modules (mars)", "MARS-T": "task module alone (mars_task)",
               "MARS-U": "user module alone, refitted on the task's fine-tuned policy (ft_mars_user)",
               "Flow control, FRS": "on the task's fine-tuned policy on T2-T5, the frozen policy on T1 (ft_flow_control, ft_frs)"},
        seeds=seeds, seed_runs=[f"results/cursor_sim/sweeps/{SEED_RUNS[k]}" for k in seeds],
        task_module_note="the task module is the vision module: pi0.5's vision tokens of a picture of the scene (vlm_image, "
                         "relative geometry), trained on 300 demonstrations with 32 rigid copies of each, rank 256",
        seed_note="every number is over the seeds: seed 0 is the grid of record; seeds 1-4 retrain every module (user modules "
                  "from 100 demonstrations, task modules from 300) and the fine-tuned policies (each obstacle task's policy "
                  "fine-tuned on 300 demonstrations, its user modules refitted on it; flow control and FRS play on them) on "
                  "their own draws and rerun them on the grid's trials; teleop trains nothing, so its is the grid's in every seed",
        ci_note=f"panel b: 95% t CIs over the four users (each user's success averaged over the seeds), the user the unit as "
                f"the session in panel d (the drawn lines stop at the axis); panel c: 95% t CIs over the training "
                f"seeds (demo_time); the leads: 95% CIs resampling the seeds, then the trials within each ({N_BOOT} draws)",
        users={u: corruption_label(D["G"]["cells"][f"{u}x{tasks[0]}"]["corruption"]) for u in users},
        tasks={t: dict(label=task_label(D["G"]["cells"][f"{users[0]}x{t}"]["obstacle"]), time_limit_s=D["G"]["cells"][f"{users[0]}x{t}"]["time_limit_s"] or 8.0) for t in tasks},
        test_trials_per_cell=D["test_n"], success_per_cell=per_cell,
        success_per_cell_per_seed={f"{u}x{t}": {m: r1(seed_values(D, u, t, m)) for m in methods} for u, t in cells},
        collision_per_cell={f"{u}x{t}": {m: round(seed_mean(D, u, t, m, "collision"), 1) for m in methods} for u, t in cells},
        task_means={t: {m: round(float(np.mean([per_cell[f"{u}x{t}"][m] for u in users])), 1) for m in methods} for t in tasks},
        task_means_ci=task_cis,
        obstacle_means={m: round(float(np.mean(v)), 1) for m, v in obstacle_per_seed.items()},
        obstacle_means_per_seed={m: r1(v) for m, v in obstacle_per_seed.items()},
        obstacle_means_sd_over_seeds={m: round(float(np.std(v, ddof=1)), 1) if len(v) > 1 else 0.0 for m, v in obstacle_per_seed.items()},
        demo_time=demo_time,
        composed_beats_all_baselines=beyond(lead_best), composed_lead_over_best_baseline=lead_best, best_baseline=best_base,
        composed_lead_range=[min(v[0] for v in lead_best.values()), max(v[0] for v in lead_best.values())],
        composed_over_fine_tuned=over_fine_tuned, composed_beats_fine_tuned=beyond(over_fine_tuned),
        t1_user_module_over_teleop={f"{u}x{tasks[0]}": r1(lead_ci(D, u, tasks[0], "mars", "teleop")) for u in users},
        tuned_settings={f"{u}x{t}": {f"s{s}": tuned(D["cell"](u, t, k)) for k, s in enumerate(seeds)} for u, t in cells},
        mars_ut_per_cell=cell_values,
        task_rollouts={t: {k: v[k] for k in ("cell", "trial", "hits", "of")} for t, v in shown.items()},
        t1_note="on T1 MARS-U is MARS, MARS-T is FRS and the fine-tuned arm is MARS, and flow control and FRS play the frozen "
                "policy (no obstacle, nothing to fine-tune on), so only four arms are drawn",
        flow_control_note="Kao et al.'s flow control on each task's fine-tuned policy, ic_gain 2.0, tau tuned per cell; FRS on "
                          "the same policy, pinned_steps tuned per cell",
        study=dict(
            sessions=[dict(folder=k[0], participant=k[1], protocol=k[2], visit=k[3]) for k in sessions],
            sessions_per_task={label: len(group_rates(sessions, tasks)) for tasks, label in STUDY_GROUPS},
            success={label: {arm: dict(mean_ci=[round(v, 1) for v in t_ci(vals)], sessions=len(vals))
                             for arm in ARMS if (vals := [r[arm] for r in rates.values() if arm in r])}
                     for tasks, label in STUDY_GROUPS if (rates := group_rates(sessions, tasks))},
            success_per_session={label: {"|".join(map(str, k)): {a: round(v, 1) for a, v in r.items()} for k, r in rates.items()}
                                 for tasks, label in STUDY_GROUPS if (rates := group_rates(sessions, tasks))},
            outcomes=study_outcomes,
            outcomes_obstacle_tasks={arm: {o: round(v, 1) for o, v in sh.items()}
                                     for arm, sh in outcome_shares(sessions, OBSTACLE_TASKS).items()},
            note="panel d: the session is the unit (a participant playing several user profiles counts once per profile); "
                 "the number over a bar is its success share; "
                 "the sessions of the study_short_U<k> protocols played T1 under condition_study.yaml (step gain mode, 40 ms "
                 "replans), those of the study_T<t>_U<k> protocols their task under condition_grid.yaml (time gain mode, 80 "
                 "ms); a bar stacks the mean of its task's sessions' outcome shares; success holds the means with 95% t CIs "
                 "over the sessions and success_per_session each session's (neither drawn), outcomes_obstacle_tasks T2-T5 pooled over "
                 "their sessions")))
    return png


# ================================================================ Figure 2c: success against the time spent demonstrating


DEMO_SECONDS = (30, 60, 120, 300, 600, 1200, 3600, 10800)  # the budgets, time spent demonstrating a task (s; _t<s> in names)
DEMO_RUNS = "demo_time"  # results/cursor_sim/sweeps/demo_time_s<k> (configs/grid_demo_time.yaml), one per training seed
DEMO_ARMS = {"ft_frs": "ft_frs_t{s}", "ft_flow_control": "ft_flow_control_t{s}", FT_ARM: "ft_mars_user_t{s}",
             "mars": "mars_t{s}"}  # panel c's arm: its method per budget (_t<s>), in drawing order (MARS on top);
# colours and labels are panel b's
DEMO_TASKS = {"T2": "disc_large", "T3": "wall_gap", "T4": "ring_goal", "T5": "ring_start"}  # the tasks' checkpoint names
GRID_DEMOS = 300  # the grid's task modules (and panel b's fine-tuned policies): 300 demonstrations of the task


def demo_time_data(results):
    """The demonstration-time runs, one per training seed found (seed 0 is required). An arm's value at a budget is its
    success averaged over the 16 obstacle cells, one value per seed. The runs play the grid's cells and trials: their
    teleop's outcomes must be the grid's (grid_s0's), trial for trial."""
    sweeps = Path(results) / "cursor_sim" / "sweeps"
    load = lambda name: json.loads((sweeps / name / "test.json").read_text())  # noqa: E731
    seeds = [k for k in range(5) if k == 0 or (sweeps / f"{DEMO_RUNS}_s{k}" / "test.json").exists()]
    runs = {k: load(f"{DEMO_RUNS}_s{k}") for k in seeds}
    grid = load("grid_s0")
    cells = list(runs[0]["test"])
    teleop = lambda run, c: run["test"][c]["trials"]["outcome"]["teleop"]  # noqa: E731
    for k, run in runs.items():
        if list(run["test"]) != cells or any(teleop(run, c) != teleop(grid, c) for c in cells):
            raise ValueError(f"{DEMO_RUNS}_s{k} is not on the grid's cells and trials")
    pooled = lambda run, m: 100 * float(np.mean([run["test"][c]["metrics"][m]["success"] for c in cells]))  # noqa: E731
    curve = {arm: {s: [pooled(run, method.format(s=s)) for run in runs.values()] for s in DEMO_SECONDS}
             for arm, method in DEMO_ARMS.items()}
    return dict(cells=cells, curve=curve, seeds={arm: seeds for arm in DEMO_ARMS})


def demo_log(task, seconds, seed=0):
    """The training log of the policy fine-tuned on a budget of a task's demonstrations (its args hold the count the
    budget held, the same draw as the task module's; its eval the training length picked)."""
    path = CHECKPOINTS / "policies" / "demo_time" / f"flow_goaldrop_{task}_ft_t{seconds}_s{seed}" / "train_log.json"
    return json.loads(path.read_text())


def mean_ci(values):
    """[mean, lower, upper]: the 95% t CI over the seeds, or the one value thrice."""
    return t_ci(values) if len(values) > 1 else [float(np.mean(values))] * 3


def draw_demo_time(fig, D, rect, bars="b", labelled=None):
    """Panel c: each arm's success on the 16 obstacle cells against the time spent demonstrating each task (log): MARS
    with the vision task module trained on the budget, and the three arms on the policy fine-tuned on it (MARS-U, flow
    control, FRS); the mean over the training seeds with its 95% t CI as a band, on panel b's success scale,
    and in grey the time the grid's 300 demonstrations take (panel b's task modules and fine-tuned policies; each task's
    at its mean demonstration, from the largest budget's draw). The methods' legend is the figure's. Returns the panel's
    numbers."""
    ax = fig.add_axes(rect)
    minutes = np.array(DEMO_SECONDS) / 60
    per_demo = {t: DEMO_SECONDS[-1] / demo_log(task, DEMO_SECONDS[-1])["args"]["n_demos"] for t, task in DEMO_TASKS.items()}
    grid_min = {t: GRID_DEMOS * v / 60 for t, v in per_demo.items()}
    lo, hi = min(grid_min.values()), max(grid_min.values())
    ax.axvspan(lo, hi, color=GRID, alpha=0.7, lw=0, zorder=1)
    ax.text(np.sqrt(lo * hi), 107, f"{GRID_DEMOS} demos ({bars})", ha="center", va="top", fontsize=FS_TEXT, color=INK_2)
    curve = {arm: np.array([mean_ci(D["curve"][arm][s]) for s in DEMO_SECONDS]) for arm in DEMO_ARMS}
    for arm in DEMO_ARMS:
        if len(D["seeds"][arm]) > 1:
            ax.fill_between(minutes, curve[arm][:, 1], curve[arm][:, 2], color=GRID_COLOR[arm], alpha=0.2, lw=0, zorder=2)
        ax.plot(minutes, curve[arm][:, 0], "-o", color=GRID_COLOR[arm], lw=1.3, ms=2.6, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(minutes, [f"{v:g}" if labelled is None or v in labelled else "" for v in minutes])   # a narrow panel names some
    ax.minorticks_off()
    ax.set(xlim=(minutes[0] / 1.4, minutes[-1] * 1.4), ylim=(0, 108), yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("Demonstration time (min)", labelpad=1)
    ax.set_ylabel("Success (%)", labelpad=1)
    ax.text(0.97, 0.37, "T2–T5", transform=ax.transAxes, ha="right", va="center", fontsize=FS_TEXT, color=INK_2)   # between the curves
    r1 = lambda v: [round(float(x), 1) for x in v]
    return dict(
        seconds=list(DEMO_SECONDS), seeds=D["seeds"], cells=len(D["cells"]),
        success={arm: {str(s): r1(c) for s, c in zip(DEMO_SECONDS, curve[arm])} for arm in DEMO_ARMS},
        success_per_seed={arm: {str(s): r1(D["curve"][arm][s]) for s in DEMO_SECONDS} for arm in DEMO_ARMS},
        demonstrations_per_budget={t: {str(s): demo_log(task, s)["args"]["n_demos"] for s in DEMO_SECONDS}
                                   for t, task in DEMO_TASKS.items()},
        fine_tuned_training_steps={t: {str(s): demo_log(task, s)["best_step"] for s in DEMO_SECONDS} for t, task in DEMO_TASKS.items()},
        grid_demonstrations_minutes={t: round(v, 1) for t, v in grid_min.items()},
        time_note="a budget's demonstrations each take their duration up to the goal's selection (the reach and the 0.3 s "
                  "hold), with no time between them; the grid's 300 at each task's mean duration from the largest budget's "
                  "draw")


# ================================================================


FIGURES = ("fig1", "fig1v2", "fig2", "fig3")
DEFAULT_FIGURES = ("fig1v2", "fig2", "fig3")  # fig1 on request only: the paper's fig1_method.pdf is the authors' Illustrator
# edit of it, which a rebuild would overwrite


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(DEFAULT_FIGURES))
    p.add_argument("--out", default=str(FIG_DIR), help="output folder (default: figures/)")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    out, results = Path(args.out), Path(args.results)
    builders = {"fig1": lambda: build_fig1(out), "fig1v2": lambda: build_fig1_v2(out), "fig2": lambda: build_fig2(out, results, args.device),
                "fig3": lambda: build_fig3(out, results)}
    for name in args.only:
        print(f"{name} -> {builders[name]()}", flush=True)


if __name__ == "__main__":
    main()
