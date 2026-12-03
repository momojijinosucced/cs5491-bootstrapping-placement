"""Print-size layouts for the two placement diagrams in the final report."""

from math import hypot

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon


WIDTH = 16 / 2.54 * 72  # 16 cm of usable width, expressed in typographic points


class Diagram:
    """Draw a single inline figure with point-based positions and 12-point labels."""

    def __init__(self, height, fonts):
        self.fonts = fonts
        self.figure = Figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
        self.ax = self.figure.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.axis("off")

    def text(self, x, y, label, *, color="#202d36", bold=False, align="center"):
        """Place a label using the same text metrics as the printed page."""
        self.ax.text(x, y, label, fontproperties=self.fonts[bold], color=color,
                     ha=align, va="center", zorder=6)

    def box(self, x, y, width, label, colors, *, bold=False, attention=False):
        """Place one operator at its centre, with a border for grayscale printing."""
        radius = 2 if attention else 3
        self.ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - 9), width, 18, boxstyle=f"round,pad=.1,rounding_size={radius}",
            fc=colors[0], ec=colors[1], lw=.8 if attention else .9, zorder=3 if attention else 4,
        ))
        self.text(x, y if attention else y + .15, label, bold=bold)

    def arrow(self, points, color, *, dashed=False, attention=False):
        """Draw the routed edge and a triangular head at its destination port."""
        for start, end in zip(points, points[1:]):
            self.ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                         lw=.95 if attention else 1.05, ls=(0, (3, 2)) if dashed else "-",
                         solid_capstyle="projecting" if attention else "round", zorder=1)
        (x0, y0), (x1, y1) = points[-2:]
        length = hypot(x1 - x0, y1 - y0)
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        back, side = (4.5, 2) if attention else (5.3, 2.25)
        self.ax.add_patch(Polygon([
            (x1, y1), (x1 - dx * back - dy * side, y1 - dy * back + dx * side),
            (x1 - dx * back + dy * side, y1 - dy * back - dx * side),
        ], fc=color, ec="none", zorder=2 if attention else 3))


# Rows alternate direction to keep every original and inserted edge readable at 16 cm.
# Each entry identifies the compiled node, printed name, grid column, row and box width.
MLP_LAYOUT = [
    ("X_in_mlp", "Input", 0, 0, 47), ("Conj_X_mlp", "Conj. X", 1, 0, 56),
    ("B1", "B1", 2, 0, 35), ("Mul_mask_mlp", "Mask X", 3, 0, 58),
    ("PCMM3_mlp", "PCMM3", 4, 0, 58), ("Mul_affine_mlp", "Affine X", 4, 1, 61),
    ("GELU_mlp", "GELU", 3, 1, 51), ("PCMM4_mlp", "PCMM4", 2, 1, 60),
    ("Add_res_mlp", "Residual add", 1, 1, 76), ("B2", "B2", 0, 1, 35),
    ("x_mask2_mlp", "Mask x", 0, 2, 57), ("sum_mu_mlp", "Sum μ", 1, 2, 48),
    ("M11", "M(11)", 2, 2, 46), ("mask_mu_mlp", "Mask μ", 3, 2, 54),
    ("div_768_mlp", "Divide μ", 4, 2, 62), ("add_z_mlp", "Center z", 4, 3, 60),
    ("mul_z_sq_mlp", "Square z", 3, 3, 60), ("sum_y_mlp", "Sum y", 2, 3, 52),
    ("mul_var_mlp", "Variance", 1, 3, 63), ("invsqrt_var_mlp", "Inv. sqrt", 0, 3, 60),
    ("mask_lam_mlp", "Mask λ", 0, 4, 56), ("mul_X_out_mlp", "Output mul.", 2, 4, 73),
    ("mul_z_gamma_mlp", "Scale z", 3, 4, 54), ("M2", "M(2)", 4, 4, 46),
    ("X_out_mlp", "Output", 2, 5, 55),
]
MLP_COLORS = {
    "Identity": ("#edf1f4", "#748795"), "Conjugate": ("#eee9f6", "#8c73a4"),
    "PolyEval4": ("#fbe5df", "#b86e60"), "PolyEval2": ("#fbe5df", "#b86e60"),
    "PCMM3": ("#e4eef9", "#779ac2"), "PCMM4": ("#e4eef9", "#779ac2"),
    "Mul": ("#e8f3e9", "#80a486"), "Sum": ("#f3eaf5", "#9b83a4"),
    "Add": ("#f3eaf5", "#9b83a4"), "B": ("#ffe7bf", "#b97f33"),
    "M": ("#fff6d9", "#b49b59"),
}


def named_mlp_edges(original_ops, case):
    """Replace archived insertion IDs with their unique role in this pair of MLP graphs."""
    names = {name: name for name in original_ops}
    for insertion in case["insertions"]:
        op = insertion["operator"]
        alias = (f"M{insertion['level_out']}" if op == "Modswitch"
                 else {"Bootstrap1": "B1", "Bootstrap2": "B2"}[op])
        names[insertion["node"]] = alias
    if len(set(names.values())) != len(names):
        raise ValueError("The saved MLP has duplicate insertion roles; this layout needs revision")
    return {(names[e["source"]], names[e["target"]]): (e["level"], e["ciphertexts"])
            for e in case["edges"]}


def draw_mlp_edge(canvas, nodes, edge, label):
    """Use side or top ports for ordinary edges and route residual and bypass arcs separately."""
    u, v = edge
    x, y, w, _ = nodes[u]
    a, b, k, _ = nodes[v]
    color, dashed, align = "#41505c", False, "center"
    if edge == ("X_in_mlp", "Add_res_mlp"):
        points = [(x, y+9), (x, 70), (a, 70), (a, b-9)]
        tx, ty = (x+a)/2, 64
    elif edge == ("Conj_X_mlp", "Mul_mask_mlp"):
        points = [(x, y-9), (x, 16), (a, 16), (a, b-9)]
        color, dashed = "#355f8b", True
        tx, ty = (x+a)/2, 8
        label += "  at L = 14"
    elif edge == ("x_mask2_mlp", "add_z_mlp"):
        points = [(x, y+9), (x, 181), (a-14, 181), (a-14, b-9)]
        tx, ty = (x+a)/2, 173.8
    elif y == b:
        direction = 1 if x < a else -1
        points = [(x+direction*w/2, y), (a-direction*k/2, b)]
        tx, ty = (points[0][0]+points[1][0])/2, y-8.3
        if "B1" in edge:
            color = "#8b581e"
    elif x == a:
        points = [(x, y+9), (a, b-9)]
        tx, align = (x+6, "left") if x < 350 else (x-6, "right")
        ty = (y+b)/2
        if u == "div_768_mlp":
            tx, align = x+4, "left"
    else:
        raise ValueError(f"Missing diagram route for {u} → {v}")
    canvas.arrow(points, color, dashed=dashed)
    canvas.text(tx, ty, label, color=color, align=align)


def mlp_placements(evidence, fonts):
    """Overlay complete, independently rescored MLP DAGs for inputs 6 and 14."""
    canvas = Diagram(357, fonts)
    xs, ys = [36, 129, 226, 323, 418], [42, 99, 154, 210, 258, 289]
    nodes = {node: (xs[c], ys[r], width, name) for node, name, c, r, width in MLP_LAYOUT}
    cases = evidence["placements_by_level"]
    original_ops = evidence["original_operators"]
    low, high = (named_mlp_edges(original_ops, cases[level]) for level in ("6", "14"))
    if (low.keys() - high.keys() != {("Conj_X_mlp", "B1"), ("B1", "Mul_mask_mlp")}
            or high.keys() - low.keys() != {("Conj_X_mlp", "Mul_mask_mlp")}):
        raise ValueError("The saved MLP pair no longer differs by only the opening B1")
    edges = low.keys() | high.keys()
    if set(nodes) != {node for edge in edges for node in edge}:
        raise ValueError("The stored MLP requires a different node layout")
    for node, (x, y, width, name) in nodes.items():
        op = original_ops.get(node, node[0])
        canvas.box(x, y, width, name, MLP_COLORS[op], bold=node in ("B1", "B2"))
    for edge in sorted(edges):
        labels = [graph[edge] for graph in (low, high) if edge in graph]
        level, count = labels[0]
        if len(set(labels)) > 1:
            if labels != [(6, count), (14, count)]:
                raise ValueError(f"Cannot label the changing level on {edge} with L")
            level = "L"
        draw_mlp_edge(canvas, nodes, edge, f"{level} ({count})")
    canvas.text(226, 57, "L = 6 only", color="#82531b")
    canvas.ax.plot([3, WIDTH-3], [303, 303], color="#728591", lw=.6,
                   solid_capstyle="round", zorder=1)
    canvas.text(5, 312, "Edge labels give level (ciphertexts). M(t) switches to level t.", align="left")
    for index, level in enumerate(("6", "14")):
        score = cases[level]["found"]
        stats = (f"L = {level}     {score['total_ms']:,.2f} ms     B1/B2 = "
                 f"{score['b1_ciphertexts']}/{score['b2_pairs']}     depth {score['depth']}"
                 f"     budget {score['budget']}     utilisation {100*score['utilization']:.1f}%")
        canvas.text(5, 329+16*index, stats, align="left")
    return canvas.figure


def attention_detail(evidence, fonts):
    """Trace selected edges at two input levels and attribute their change in modelled latency."""
    low, high = (evidence["placements_by_level"][key] for key in ("7", "8"))
    comparison = evidence["level7_placement_at_8"]
    edge_levels = [{(e["source"], e["target"]): e["level"] for e in case["edges"]}
                   for case in (low, high)]
    if not comparison["same_as_stored_level8"] or edge_levels[0].keys() != edge_levels[1].keys():
        raise ValueError("The attention detail compares levels with identical compiled placements")
    inputs = "X_in_attn"
    query, key, value = "Q_Wq_attn", "K_Wk_attn", "V_Wv_attn"
    product, divide, conjugate, sv = "QK_mul_attn", "qk_div2_attn", "Conj_V_attn", "SV_mul_attn"
    boot_levels = [{i["node"]: i["level_out"] for i in case["insertions"]
                    if i["operator"] == "Bootstrap2"} for case in (low, high)]
    successors = [v for u, v in edge_levels[0] if u == divide and v in boot_levels[0]]
    if len(successors) != 1:
        raise ValueError("Missing the B2 on the archived attention division branch")
    boot = successors[0]
    if boot_levels[0][boot] != boot_levels[1][boot]:
        raise ValueError("Inconsistent bootstrap output level")

    changes = {row["node"]: row["after_minus_before_ms"] for row in comparison["operator_changes"]}
    projections = sum(changes[node] for node in (value, key, query))
    qk = changes[product]
    full = high["found"]["total_ms"] - low["found"]["total_ms"]
    if min(projections, qk, full) <= 0:
        raise ValueError("The saved attention results no longer support the reported increases")
    canvas = Diagram(152, fonts)
    basic, matrix, bootstrap = ("#f3f4f4", "#78868d"), ("#e3edf6", "#7798b3"), ("#ffebc8", "#ae823e")
    boxes = {
        inputs: (24, 62, 43, "Input", basic), query: (135, 29, 46, "Q", matrix),
        key: (135, 63, 46, "K", matrix), value: (135, 96, 46, "V", matrix),
        product: (241, 46, 62, "QK", matrix), divide: (331, 46, 62, "Divide by 2", basic),
        boot: (423, 46, 43, "B2", bootstrap), conjugate: (241, 96, 62, "Conj. V", basic),
        sv: (331, 96, 62, "SV", matrix),
    }
    for node, box in boxes.items():
        canvas.box(*box, bold=node == boot, attention=True)

    def connect(u, v, points, label_at):
        """Label the selected physical edge with both scorer-propagated levels."""
        canvas.arrow(points, "#3e4f58", attention=True)
        canvas.text(*label_at, f"{edge_levels[0][u,v]}/{edge_levels[1][u,v]}")

    for target in (query, key, value):
        y = boxes[target][1]
        connect(inputs, target, [(45.5, 62), (64, 62), (64, y), (112, y)], (88, y-7))
    connect(query, product, [(158, 29), (186, 29), (186, 42), (210, 42)], (176, 22))
    connect(key, product, [(158, 63), (186, 63), (186, 50), (210, 50)], (174, 72))
    connect(product, divide, [(272, 46), (300, 46)], (286, 38))
    connect(divide, boot, [(362, 46), (401.5, 46)], (380, 38))
    connect(value, conjugate, [(158, 96), (210, 96)], (183, 89))
    connect(conjugate, sv, [(272, 96), (300, 96)], (286, 89))
    canvas.text(3, 7, "Edge levels at input 7 / input 8", align="left")
    canvas.text(423, 61, f"to {boot_levels[0][boot]}")
    canvas.ax.plot([2, WIDTH-2], [108, 108], color="#79858e", lw=.6)
    canvas.text(3, 120, f"Q, K and V projections add {projections:,.2f} ms. "
                        f"The QK product adds {qk:,.2f} ms.", align="left")
    canvas.text(3, 138, f"These four operators account for {100*(projections+qk)/full:.1f}% "
                        f"of the {full:,.2f} ms block increase.", align="left")
    return canvas.figure
