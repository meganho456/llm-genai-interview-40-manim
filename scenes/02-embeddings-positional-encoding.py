"""
LLM & GenAI Interview 40, #2: Embeddings and Positional Encoding.

Draft:  manim -qm llm02_embeddings_positional.py EmbeddingsPositionalVideo
Final:  manim -qh --frame_rate 30 llm02_embeddings_positional.py EmbeddingsPositionalVideo

No LaTeX. Narration (generic synthetic Kokoro af_heart voice, not any real
person's voice) is muxed externally; SEG_DUR are its measured segment
durations, GAP the silence between segments, so picture stays in sync.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG_DUR = [11.09, 9.94, 11.95, 11.43, 12.07, 10.82, 11.99, 10.50, 10.60, 12.52]
GAP = 0.75


def txt(s, size=30, color=INK, weight=None, font=SANS):
    return Text(s, font=font, font_size=size, color=color,
                weight=weight if weight else "NORMAL")


def panel(w, h):
    return RoundedRectangle(corner_radius=0.18, width=w, height=h,
                            stroke_color=PANEL_EDGE, stroke_width=2,
                            fill_color=PANEL, fill_opacity=0.92)


def caption_bar(text):
    bar = RoundedRectangle(corner_radius=0.16, width=12.4, height=0.66,
                           stroke_color=PANEL_EDGE, stroke_width=1.5,
                           fill_color="#0E1528", fill_opacity=0.95)
    bar.move_to([0, -3.42, 0])
    t = txt(text, size=27)
    if t.width > 11.9:
        t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center())
    return VGroup(bar, t)


def header(kicker, title):
    k = txt(kicker, size=22, color=YELLOW, weight=BOLD)
    k.to_edge(LEFT, buff=0.65).shift(UP * 3.32)
    t = txt(title, size=40, weight=BOLD)
    t.next_to(k, DOWN, buff=0.12, aligned_edge=LEFT)
    if t.width > 12.4:
        t.scale_to_fit_width(12.4)
    rule = Line(LEFT * 6.45, RIGHT * 6.45, color=PANEL_EDGE, stroke_width=2)
    rule.next_to(t, DOWN, buff=0.22)
    return VGroup(k, t, rule)


def curve_obj(points, color, width=5):
    m = VMobject()
    m.set_points_smoothly([np.array([x, y, 0.0]) for x, y in points])
    m.set_stroke(color=color, width=width)
    m.set_fill(opacity=0)
    return m


def chip(word, cx, cy, color=BLUE, w=1.9):
    box = RoundedRectangle(corner_radius=0.14, width=w, height=0.72,
                           stroke_color=color, stroke_width=2.5,
                           fill_color=PANEL, fill_opacity=0.95)
    box.move_to([cx, cy, 0])
    t = txt(word, size=28, color=color, weight=BOLD, font=MONO)
    t.move_to([cx, cy, 0])
    return VGroup(box, t)


def bars(cx, cy, heights, color, bw=0.34, gap=0.14, base=None):
    """Vector as vertical bars centered at (cx, cy); heights signed."""
    n = len(heights)
    total = n * bw + (n - 1) * gap
    parts = []
    if base is not None:
        axis = Line([cx - total / 2 - 0.15, cy, 0],
                    [cx + total / 2 + 0.15, cy, 0],
                    color=PANEL_EDGE, stroke_width=2.5)
        parts.append(axis)
    for i, h in enumerate(heights):
        x = cx - total / 2 + bw / 2 + i * (bw + gap)
        hh = max(abs(h), 0.05)
        r = Rectangle(width=bw, height=hh, stroke_width=0,
                      fill_color=color, fill_opacity=0.92)
        r.move_to([x, cy + (hh / 2 if h >= 0 else -hh / 2), 0])
        parts.append(r)
    return VGroup(*parts)


class BaseVideo(Scene):
    def mark(self, label):
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)

    def say(self, text, run_time=0.45):
        new = caption_bar(text)
        if self.caption is None:
            self.play(FadeIn(new, shift=UP * 0.15), run_time=run_time)
        else:
            self.play(FadeTransform(self.caption, new), run_time=run_time)
        self.caption = new

    def clear(self, *groups, run_time=0.6):
        anims = [FadeOut(g, shift=UP * 0.2) for g in groups if g is not None]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)

    def begin_seg(self, idx):
        self.mark(f"{idx:02d}")
        self.seg_t0 = self.time
        self.seg_idx = idx

    def end_seg(self):
        target = self.seg_t0 + SEG_DUR[self.seg_idx - 1] + GAP
        remaining = target - self.time
        if remaining > 0.05:
            self.wait(remaining)

    def title_card(self, badge_text, num_text, title_text, hook_text):
        badge = txt(badge_text, size=23, color=YELLOW, weight=BOLD)
        badge.move_to([0, 2.95, 0])
        num = txt(num_text, size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt(title_text, size=50, weight=BOLD)
        if title.width > 10.5:
            title.scale_to_fit_width(10.5)
        title_row = VGroup(num, title).arrange(RIGHT, buff=0.35)
        title_row.move_to([0, 2.15, 0])
        hook = txt(hook_text, size=30, color=MUTED)
        if hook.width > 12.2:
            hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.38, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title_row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        return badge, title_row, hook


class EmbeddingsPositionalVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()
        self.seg_lookup()
        self.seg_cluster()
        self.seg_permutation()
        self.seg_sinusoid()
        self.seg_add()
        self.seg_variants()
        self.seg_traps()
        self.seg_formula_code()
        self.seg_recap()

    # -- 01 hook -------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "LLM & GENAI INTERVIEW 40   •   TRANSFORMERS", "2.",
            "Embeddings + Positional Encoding",
            "Meaning plus order — how does a transformer get both?")
        rows = []
        specs = [(0.15, ["dog", "bites", "man"], "routine news", MUTED),
                 (-1.35, ["man", "bites", "dog"], "a headline!", ORANGE)]
        colors = {"dog": BLUE, "bites": GREEN, "man": ORANGE}
        for y, words, note, ncol in specs:
            chips = VGroup(*[chip(w, -3.6 + i * 2.25, y, colors[w])
                             for i, w in enumerate(words)])
            n = txt(note, size=27, color=ncol, weight=BOLD)
            n.move_to([3.9, y, 0])
            rows.append(VGroup(chips, n))
        self.play(FadeIn(rows[0], shift=UP * 0.2), run_time=0.7)
        self.say('"Dog bites man" — routine news.')
        self.play(FadeIn(rows[1], shift=UP * 0.2), run_time=0.7)
        self.say('"Man bites dog" — a headline!')
        swap = txt("same tokens  •  different order  •  different meaning",
                   size=28, color=YELLOW, weight=BOLD)
        swap.move_to([0, -2.45, 0])
        self.play(FadeIn(swap, shift=UP * 0.12), run_time=0.6)
        self.say("Same tokens, different meaning. Meaning AND order?")
        self.end_seg()
        self.clear(badge, title_row, hook, rows[0], rows[1], swap)

    # -- 02 embedding lookup ---------------------------------------------------
    def seg_lookup(self):
        self.begin_seg(2)
        head = header("STEP 1 · MEANING", "Token ID → embedding table lookup")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Each token becomes an ID…")
        tok = chip("dog", -5.2, 0.55, BLUE)
        idlab = txt("ID 4217", size=26, color=MUTED, weight=BOLD, font=MONO)
        idlab.move_to([-5.2, -0.15, 0])
        self.play(FadeIn(tok), FadeIn(idlab), run_time=0.6)
        # table: 6 rows x 8 cols of cells
        rng = np.random.default_rng(4)
        rows_g = []
        tx, ty = -1.55, 1.25
        for r in range(6):
            cells = VGroup()
            for c in range(8):
                v = rng.uniform(0.15, 0.95)
                cell = Rectangle(width=0.42, height=0.34, stroke_color=PANEL_EDGE,
                                 stroke_width=1.2, fill_color=BLUE,
                                 fill_opacity=float(v * 0.75))
                cell.move_to([tx + c * 0.48, ty - r * 0.44, 0])
                cells.add(cell)
            rows_g.append(cells)
        table = VGroup(*rows_g)
        tlab = txt("embedding table  [vocab × d_model]", size=24, color=MUTED,
                   weight=BOLD, font=MONO)
        tlab.move_to([tx + 1.68, ty + 0.55, 0])
        self.play(FadeIn(table), FadeIn(tlab), run_time=0.8)
        self.say("…and the ID looks up one learned row.")
        arrow = Arrow([-4.1, 0.35, 0], [tx - 0.45, ty - 2 * 0.44, 0],
                      color=YELLOW, stroke_width=5, buff=0.05)
        self.play(Create(arrow), run_time=0.6)
        # light up row 2
        lit = VGroup()
        for c in range(8):
            cell = Rectangle(width=0.42, height=0.34, stroke_color=YELLOW,
                             stroke_width=2.5, fill_color=YELLOW,
                             fill_opacity=0.85)
            cell.move_to([tx + c * 0.48, ty - 2 * 0.44, 0])
            lit.add(cell)
        self.play(FadeIn(lit), run_time=0.6)
        heights = [0.85, -0.45, 0.3, 1.0, -0.7, 0.55, -0.2, 0.65]
        vec = bars(4.55, -0.15, heights, BLUE, base=True)
        vlab = txt('vector for "dog"', size=25, color=BLUE, weight=BOLD)
        vlab.move_to([4.55, 1.05, 0])
        vnote = txt("d_model numbers\n(e.g. 512 or 4096)", size=23, color=MUTED)
        vnote.move_to([4.55, -1.55, 0])
        arrow2 = Arrow([tx + 3.75, ty - 2 * 0.44, 0], [3.15, 0.1, 0],
                       color=YELLOW, stroke_width=5, buff=0.05)
        self.play(Create(arrow2), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, scale=0.6) for b in vec],
                              lag_ratio=0.06, run_time=1.0),
                  FadeIn(vlab), FadeIn(vnote))
        self.say("That row is a vector: the token's starting meaning.")
        self.end_seg()
        self.clear(head, tok, idlab, table, tlab, arrow, lit, vec, vlab,
                   vnote, arrow2)

    # -- 03 clustering / analogy ---------------------------------------------
    def seg_cluster(self):
        self.begin_seg(3)
        head = header("THE GEOMETRY", "Similar meanings sit nearby")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Training arranges vectors by meaning.")
        card = panel(6.6, 4.3).move_to([-2.9, -0.35, 0])
        axes = VGroup(
            Line([-5.7, -2.1, 0], [-0.1, -2.1, 0], color=PANEL_EDGE, stroke_width=3),
            Line([-5.7, -2.1, 0], [-5.7, 1.4, 0], color=PANEL_EDGE, stroke_width=3))
        pts_spec = [("king", -2.2, 0.85, ORANGE), ("queen", -1.15, 0.45, ORANGE),
                    ("man", -4.3, -0.55, BLUE), ("woman", -3.25, -0.95, BLUE),
                    ("dog", -1.5, -1.55, GREEN), ("cat", -0.75, -1.15, GREEN)]
        pts = VGroup()
        for name, x, y, c in pts_spec:
            pts.add(VGroup(Dot([x, y, 0], radius=0.1, color=c),
                           txt(name, size=25, color=c, weight=BOLD)
                           .move_to([x + 0.55, y + 0.05, 0])))
        self.play(FadeIn(card), FadeIn(axes), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(p, scale=0.6) for p in pts],
                              lag_ratio=0.12, run_time=1.4))
        self.say("King near queen, dog near cat — clusters of meaning.")
        # analogy arrows: man->king and woman->queen parallel
        a1 = Arrow([-4.3, -0.55, 0], [-2.35, 0.75, 0], color=YELLOW,
                   stroke_width=4, buff=0.12)
        a2 = Arrow([-3.25, -0.95, 0], [-1.3, 0.35, 0], color=YELLOW,
                   stroke_width=4, buff=0.12)
        self.play(Create(a1), Create(a2), run_time=0.9)
        eq = VGroup(
            txt("king − man", size=30, color=INK, weight=BOLD, font=MONO),
            txt("+ woman", size=30, color=INK, weight=BOLD, font=MONO),
            txt("≈ queen", size=34, color=ORANGE, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        eq.move_to([3.7, 0.35, 0])
        note = txt("directions encode\nrelationships", size=25, color=MUTED)
        note.move_to([3.7, -1.55, 0])
        self.play(FadeIn(eq, shift=LEFT * 0.2), FadeIn(note), run_time=0.8)
        self.say("King minus man plus woman lands near queen.")
        self.end_seg()
        self.clear(head, card, axes, pts, a1, a2, eq, note)

    # -- 04 permutation invariance --------------------------------------------
    def seg_permutation(self):
        self.begin_seg(4)
        head = header("THE PROBLEM", "Attention alone ignores order")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("But attention alone is permutation invariant.")
        colors = {"dog": BLUE, "bites": GREEN, "man": ORANGE}
        words = ["dog", "bites", "man"]
        xs = [-3.4, 0.0, 3.4]
        chips = [chip(w, xs[i], 1.0, colors[w], w=2.4) for i, w in enumerate(words)]
        pos = VGroup(*[txt(f"pos {i}", size=23, color=MUTED, font=MONO)
                       .move_to([xs[i], 1.62, 0]) for i in range(3)])
        self.play(LaggedStart(*[FadeIn(c) for c in chips], lag_ratio=0.15,
                              run_time=0.9), FadeIn(pos))
        box = panel(4.6, 1.0).move_to([0, -0.25, 0])
        blab = txt("ATTENTION", size=30, color=YELLOW, weight=BOLD)
        blab.move_to([0, -0.25, 0])
        self.play(FadeIn(box), FadeIn(blab), run_time=0.6)
        self.say("Shuffle the tokens…")
        # swap dog and man chips (moving state)
        self.play(chips[0].animate.move_to([xs[2], 1.0, 0]),
                  chips[2].animate.move_to([xs[0], 1.0, 0]), run_time=1.2)
        outs = VGroup(*[chip(w + "'", xs[i], -1.55, colors[w], w=2.4)
                        for i, w in enumerate(["man", "bites", "dog"])])
        arrows = VGroup(*[Arrow([xs[i], -0.85, 0], [xs[i], -1.1, 0],
                                color=MUTED, stroke_width=4, buff=0.02)
                          for i in range(3)])
        self.play(FadeIn(arrows), FadeIn(outs, shift=DOWN * 0.15), run_time=0.8)
        self.say("…same outputs, just shuffled. Order vanishes!")
        warn = txt("no position info  →  a bag of tokens", size=28, color=RED,
                   weight=BOLD)
        warn.move_to([0, -2.5, 0])
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.6)
        self.end_seg()
        self.clear(head, *chips, pos, box, blab, outs, arrows, warn)

    # -- 05 sinusoidal ----------------------------------------------------------
    def seg_sinusoid(self):
        self.begin_seg(5)
        head = header("STEP 2 · ORDER", "Sinusoidal positional encoding")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("So we inject order with waves.")
        x0, x1 = -5.6, 3.4
        waves = []
        specs = [(1.15, 6.0, BLUE, "fast wave\ndim pair 0"),
                 (0.05, 2.2, GREEN, "medium\ndim pair 1"),
                 (-1.05, 0.8, ORANGE, "slow wave\ndim pair 2")]
        for cy, freq, color, lab in specs:
            pts = [[x0 + (x1 - x0) * u,
                    cy + 0.38 * math.sin(2 * math.pi * freq * u)]
                   for u in np.linspace(0, 1, 160)]
            w = curve_obj(pts, color, width=4.5)
            axis = Line([x0, cy, 0], [x1, cy, 0], color=PANEL_EDGE,
                        stroke_width=2)
            l = txt(lab, size=23, color=color, weight=BOLD)
            l.move_to([4.85, cy, 0])
            waves.append(VGroup(axis, w, l))
        xlab = txt("position in sequence →", size=24, color=MUTED)
        xlab.move_to([(x0 + x1) / 2, -1.95, 0])
        for i, w in enumerate(waves):
            self.play(Create(w[1]), FadeIn(w[0]), FadeIn(w[2]), run_time=0.9)
            self.say(["Fast waves mark nearby positions…",
                      "…each dimension pair, a different frequency…",
                      "…slow waves mark the broader location."][i])
        self.play(FadeIn(xlab), run_time=0.4)
        # moving position marker sweeping across
        marker = DashedLine([x0 + 0.4, 1.75, 0], [x0 + 0.4, -1.65, 0],
                            color=YELLOW, stroke_width=3.5)
        mlab = txt("pos", size=23, color=YELLOW, weight=BOLD, font=MONO)
        mlab.move_to([x0 + 0.4, 2.0, 0])
        self.play(FadeIn(marker), FadeIn(mlab), run_time=0.5)
        self.play(marker.animate.shift(RIGHT * 6.5),
                  mlab.animate.shift(RIGHT * 6.5), run_time=1.6)
        self.say("Every position gets a unique wave fingerprint.")
        self.end_seg()
        self.clear(head, *waves, xlab, marker, mlab)

    # -- 06 addition -------------------------------------------------------------
    def seg_add(self):
        self.begin_seg(6)
        head = header("COMBINE", "Meaning + order = input vector")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Then we simply add them.")
        emb_h = [0.85, -0.45, 0.3, 1.0, -0.7, 0.55]
        pos_h = [0.35, 0.55, -0.6, -0.3, 0.45, 0.25]
        sum_h = [a + b for a, b in zip(emb_h, pos_h)]
        groups = []
        specs = [(-4.3, emb_h, BLUE, 'embedding\n"dog"'),
                 (-0.55, pos_h, ORANGE, "position\nencoding (pos 2)"),
                 (3.9, sum_h, GREEN, "input vector\nto block 1")]
        for cx, h, color, lab in specs:
            g = bars(cx, 0.15, h, color, bw=0.36, gap=0.13, base=True)
            l = txt(lab, size=25, color=color, weight=BOLD)
            l.move_to([cx, -1.75, 0])
            groups.append((g, l))
        plus = txt("+", size=52, color=YELLOW, weight=BOLD, font=MONO)
        plus.move_to([-2.45, 0.15, 0])
        eqs = txt("=", size=52, color=YELLOW, weight=BOLD, font=MONO)
        eqs.move_to([1.75, 0.15, 0])
        self.play(FadeIn(groups[0][0]), FadeIn(groups[0][1]), run_time=0.7)
        self.say("Token embedding…")
        self.play(FadeIn(plus), FadeIn(groups[1][0]), FadeIn(groups[1][1]),
                  run_time=0.7)
        self.say("…plus position encoding…")
        self.play(FadeIn(eqs), run_time=0.4)
        # morph copies of emb+pos bars into the sum (moving state)
        morph_src = VGroup(*[b.copy() for b in groups[0][0][1:]],
                           *[b.copy() for b in groups[1][0][1:]])
        self.add(morph_src)
        self.play(Transform(morph_src, groups[2][0]), run_time=1.4)
        self.remove(morph_src)
        self.add(groups[2][0])
        self.play(FadeIn(groups[2][1]), run_time=0.5)
        self.say("…equals the input. Same dimension, ready for block one.")
        note = txt("element-wise addition — not concatenation", size=26,
                   color=MUTED, weight=BOLD)
        note.move_to([0, -2.6, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.end_seg()
        self.clear(head, groups[0][0], groups[0][1], groups[1][0],
                   groups[1][1], groups[2][0], groups[2][1], plus, eqs, note)

    # -- 07 variants ---------------------------------------------------------------
    def seg_variants(self):
        self.begin_seg(7)
        head = header("VARIANTS", "Three ways to encode position")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Three common designs.")
        cards = []
        specs = [
            (-4.25, "LEARNED", BLUE,
             "a second table,\ntrained end-to-end", "BERT · GPT-2",
             [0.5, -0.7, 0.9, -0.3, 0.6]),
            (0.0, "SINUSOIDAL", GREEN,
             "fixed sin / cos waves,\nno parameters", "original Transformer",
             [0.2, 0.8, 0.95, 0.5, -0.2]),
            (4.25, "RoPE", ORANGE,
             "rotate Q and K by\nposition in attention", "LLaMA · most LLMs",
             [0.9, 0.45, -0.1, -0.65, -0.95]),
        ]
        caps = ["Learned: a trained position table, like BERT and GPT.",
                "Sinusoidal: fixed waves, no learned parameters.",
                "RoPE: rotate queries and keys by position."]
        for (cx, name, color, body, foot, h), cap in zip(specs, caps):
            card = panel(3.9, 4.1).move_to([cx, -0.35, 0])
            t = txt(name, size=31, color=color, weight=BOLD)
            t.move_to([cx, 1.25, 0])
            mini = bars(cx, 0.12, [v*0.72 for v in h], color, bw=0.32, gap=0.12, base=True)
            b = txt(body, size=24, color=INK)
            b.move_to([cx, -1.05, 0])
            f = txt(foot, size=22, color=MUTED, weight=BOLD, font=MONO)
            f.move_to([cx, -1.95, 0])
            g = VGroup(card, t, mini, b, f)
            cards.append(g)
            self.play(FadeIn(g, shift=UP * 0.18), run_time=0.7)
            self.say(cap)
            self.wait(0.5)
        self.end_seg()
        self.clear(head, *cards)

    # -- 08 traps -------------------------------------------------------------------
    def seg_traps(self):
        self.begin_seg(8)
        head = header("WATCH OUT", "Traps that catch candidates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Watch the traps.")
        rows = []
        # trap 1: dense not one-hot, with mini bars
        specs = [
            (1.05, RED, "NOT one-hot",
             "dense, dimension d_model — every entry signals"),
            (-0.35, ORANGE, "Same token, same start",
             '"dog" starts identical — attention adds context'),
            (-1.75, YELLOW, "Position ≠ meaning",
             "WHERE vs WHAT — added, not merged"),
        ]
        caps = ["An embedding is dense, not one-hot.",
                "Same token, same starting vector; context comes later.",
                "Position says where; embedding says what."]
        for (y, color, title, body), cap in zip(specs, caps):
            card = panel(11.6, 1.15).move_to([0, y, 0])
            t = txt(title, size=28, color=color, weight=BOLD)
            t.move_to([-5.45 + t.width / 2, y, 0])
            b = txt(body, size=25, color=INK)
            if b.width > 6.4:
                b.scale_to_fit_width(6.4)
            b.move_to([5.45 - b.width / 2, y, 0])
            g = VGroup(card, t, b)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.7)
            self.say(cap)
            self.wait(0.5)
        self.end_seg()
        self.clear(head, *rows)

    # -- 09 formula + code ------------------------------------------------------------
    def seg_formula_code(self):
        self.begin_seg(9)
        head = header("THE FORMULA + CODE", "Sinusoid formula, three lines of code")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("In code, it is just a lookup plus a table.")
        fcard = panel(11.6, 1.5).move_to([0, 1.0, 0])
        f1 = txt("PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )",
                 size=30, color=BLUE, weight=BOLD, font=MONO)
        f2 = txt("PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )",
                 size=30, color=GREEN, weight=BOLD, font=MONO)
        for f in (f1, f2):
            if f.width > 11.0:
                f.scale_to_fit_width(11.0)
        f1.move_to([0, 1.32, 0]); f2.move_to([0, 0.68, 0])
        self.play(FadeIn(fcard), FadeIn(f1), FadeIn(f2), run_time=0.8)
        self.say("Even dimensions sine, odd dimensions cosine.")
        code_lines = [
            ("emb = nn.Embedding(vocab, d_model)", BLUE),
            ("x = emb(token_ids) + pos_encoding[:seq_len]", GREEN),
            ("x = transformer_blocks(x)   # attention adds context", MUTED),
        ]
        ccard = panel(11.6, 2.2).move_to([0, -1.35, 0])
        self.play(FadeIn(ccard), run_time=0.5)
        code_g = VGroup()
        for i, (line, color) in enumerate(code_lines):
            t = txt(line, size=29, color=color, font=MONO)
            if t.width > 11.0:
                t.scale_to_fit_width(11.0)
            t.move_to([-5.45 + t.width / 2, -0.75 - i * 0.62, 0])
            code_g.add(t)
            self.play(FadeIn(t, shift=RIGHT * 0.15), run_time=0.6)
        self.say("PyTorch: nn.Embedding, add positions, then the blocks.")
        self.end_seg()
        self.clear(head, fcard, f1, f2, ccard, code_g)

    # -- 10 recap ------------------------------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Meaning plus order")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Remember the split of labour.")
        rows_spec = [
            ("embeddings", "→", "WHAT the token means", BLUE),
            ("positional encoding", "→", "WHERE it sits", ORANGE),
            ("attention", "→", "context from neighbours", GREEN),
        ]
        rows = []
        caps = ["Embeddings give meaning.",
                "Positional encoding gives order.",
                "Attention mixes in context."]
        for i, ((a, arrow, b, c), cap) in enumerate(zip(rows_spec, caps)):
            y = 1.15 - i * 0.98
            card = panel(11.4, 0.85).move_to([0, y, 0])
            ta = txt(a, size=26, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt(arrow, size=30, color=YELLOW, weight=BOLD)
            tar.move_to([-0.9, y, 0])
            tb = txt(b, size=27, weight=BOLD)
            tb.move_to([-0.25 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.65)
            self.say(cap)
        qcard = panel(11.4, 1.25).move_to([0, -1.95, 0])
        q = txt("Follow-up: what breaks without positional encoding?",
                size=30, color=YELLOW, weight=BOLD)
        q.move_to([0, -1.95, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up: what breaks without positional encoding?")
        end = txt("Embeddings + Positional Encoding — 2 / 40", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.85, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, *rows, qcard, q, end, run_time=0.9)
        self.wait(0.4)
