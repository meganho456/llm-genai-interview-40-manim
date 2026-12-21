"""
LLM & GenAI Interview 40, #3: Attention Deep Dive: Q, K, V and Scaled
Dot-Product (pilot).

Render a draft (720p) from the folder containing this file:
    manim -qm llm03_attention_deep_dive.py AttentionDeepDiveVideo

Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 llm03_attention_deep_dive.py AttentionDeepDiveVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is
shown as on-screen captions, so this renders anywhere Manim + FFmpeg are
installed. The voiced final muxes generic synthetic (Kokoro af_heart)
narration segments onto this render; that voice is not any real person's
voice and not a clone. Segment timings below are the measured Kokoro
segment durations plus a fixed inter-segment gap, so picture and
narration stay in sync beat by beat.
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

# Measured Kokoro af_heart segment durations (seconds), segments 01..10.
SEG_DUR = [8.43, 9.17, 10.73, 7.85, 9.60, 8.02, 7.70, 9.34, 9.00, 8.70]
GAP = 0.75  # silence between narration segments

TOKENS = ["The", "animal", "didn't", "cross", "street", "because", "it"]
RAW = [2.0, 18.0, 4.0, 7.0, 10.0, 1.0, 5.0]      # illustrative Q.K scores
D_K = 64                                          # so sqrt(d_k) = 8


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


WEIGHTS = softmax([x / math.sqrt(D_K) for x in RAW])
WEIGHTS_RAW = softmax(RAW)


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


def chip(label, color=INK, edge=PANEL_EDGE, size=26, fill=PANEL):
    t = txt(label, size=size, color=color, weight=BOLD, font=MONO)
    box = RoundedRectangle(corner_radius=0.12, width=t.width + 0.42,
                           height=0.62, stroke_color=edge, stroke_width=2,
                           fill_color=fill, fill_opacity=0.95)
    t.move_to(box.get_center())
    return VGroup(box, t)


def vec_bars(cx, cy, heights, color, w=0.22, gap=0.14, max_h=1.0):
    """Little bar-chart glyph standing in for a vector."""
    g = VGroup()
    total = len(heights) * w + (len(heights) - 1) * gap
    x = cx - total / 2 + w / 2
    base = cy - max_h / 2
    for h in heights:
        bh = max(0.08, h * max_h)
        r = Rectangle(width=w, height=bh, stroke_width=0,
                      fill_color=color, fill_opacity=0.9)
        r.move_to([x, base + bh / 2, 0])
        g.add(r)
        x += w + gap
    g.add(Line([cx - total / 2 - 0.08, base, 0],
               [cx + total / 2 + 0.08, base, 0],
               color=PANEL_EDGE, stroke_width=2))
    return g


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


class AttentionDeepDiveVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()        # 01
        self.seg_qkv()         # 02
        self.seg_matrices()    # 03
        self.seg_scores()      # 04
        self.seg_scaling()     # 05
        self.seg_softmax_out() # 06
        self.seg_causal()      # 07
        self.seg_complexity()  # 08
        self.seg_code()        # 09
        self.seg_recap()       # 10

    # -- 01: hook ------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "LLM & GENAI INTERVIEW 40   •   TRANSFORMERS", "3.",
            "Attention Deep Dive: Q, K, V",
            "Scaled dot-product attention, step by step")
        words = ["The", "animal", "didn't", "cross", "the", "street",
                 "because", "it", "was", "tired"]
        chips = VGroup()
        for w in words:
            c = chip(w, size=25)
            chips.add(c)
        chips.arrange(RIGHT, buff=0.16)
        if chips.width > 12.3:
            chips.scale_to_fit_width(12.3)
        chips.move_to([0, -0.55, 0])
        self.say("“The animal didn't cross the street because it was tired.”")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in chips],
                              lag_ratio=0.08, run_time=1.4))
        it_c = chips[7].get_center()
        an_c = chips[1].get_center()
        st_c = chips[5].get_center()
        ring_it = RoundedRectangle(corner_radius=0.12,
                                   width=chips[7].width + 0.14, height=0.8,
                                   stroke_color=YELLOW, stroke_width=4,
                                   fill_opacity=0).move_to(it_c)
        self.play(Create(ring_it), run_time=0.6)
        self.say("How does “it” know what it refers to?")
        a1 = Arrow([it_c[0], it_c[1] + 0.45, 0], [an_c[0], an_c[1] + 0.45, 0],
                   color=GREEN, stroke_width=5, buff=0.08)
        a2 = Arrow([it_c[0] - 0.1, it_c[1] - 0.45, 0],
                   [st_c[0], st_c[1] - 0.45, 0],
                   color=RED, stroke_width=4, buff=0.08)
        lab1 = txt("animal ✓", size=25, color=GREEN, weight=BOLD)
        lab1.move_to([(it_c[0] + an_c[0]) / 2, 0.35, 0])
        lab2 = txt("street ✗", size=25, color=RED, weight=BOLD)
        lab2.move_to([(it_c[0] + st_c[0]) / 2, -1.55, 0])
        self.play(Create(a1), FadeIn(lab1), run_time=0.8)
        self.say("The animal — not the street. Attention finds that link.")
        self.play(Create(a2), FadeIn(lab2), run_time=0.7)
        self.end_seg()
        self.clear(badge, title_row, hook, chips, ring_it, a1, a2, lab1, lab2)

    # -- 02: Q, K, V intuition -------------------------------------------------
    def seg_qkv(self):
        self.begin_seg(2)
        head = header("THE INTUITION", "Every token makes three vectors")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        tok = chip("token:  it", color=YELLOW, edge=YELLOW, size=28)
        tok.move_to([0, 1.55, 0])
        self.play(FadeIn(tok, shift=DOWN * 0.15), run_time=0.6)
        self.say("Every token makes three vectors.")
        specs = [
            (-4.15, "Q — query", BLUE, "“what am I\nlooking for?”",
             [0.35, 0.8, 0.5, 1.0, 0.6]),
            (0.0, "K — key", ORANGE, "“what do I\noffer?”",
             [0.9, 0.4, 0.7, 0.3, 0.85]),
            (4.15, "V — value", GREEN, "“what I pass on\nif selected”",
             [0.55, 1.0, 0.35, 0.75, 0.45]),
        ]
        cards = []
        caps = ["Query: what am I looking for?",
                "Key: what do I offer?",
                "Value: what I pass on if selected."]
        for (x, title, color, note, heights), cap in zip(specs, caps):
            card = panel(3.7, 3.5).move_to([x, -0.75, 0])
            t = txt(title, size=31, color=color, weight=BOLD)
            t.move_to([x, 0.55, 0])
            bars = vec_bars(x, -0.45, heights, color)
            n = txt(note, size=25, color=MUTED)
            n.move_to([x, -1.95, 0])
            arrow = Arrow([x * 0.12, 1.24, 0], [x, 1.08, 0], color=color,
                          stroke_width=4, buff=0.05)
            g = VGroup(card, t, bars, n)
            cards.append(g)
            self.play(FadeIn(g, shift=UP * 0.18), Create(arrow), run_time=0.8)
            cards.append(arrow)
            self.say(cap)
            self.wait(0.55)
        self.end_seg()
        self.clear(head, tok, *cards)

    # -- 03: learned matrices ---------------------------------------------------
    def seg_matrices(self):
        self.begin_seg(3)
        head = header("WHERE THEY COME FROM", "Learned projection matrices")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("These come from learned matrices.")
        xcard = panel(2.9, 3.4).move_to([-4.6, -0.45, 0])
        xt = txt("X", size=44, color=INK, weight=BOLD, font=MONO)
        xt.move_to([-4.6, 0.55, 0])
        xsub = txt("token embeddings\nn × d_model", size=23, color=MUTED)
        xsub.move_to([-4.6, -0.75, 0])
        xbars = vec_bars(-4.6, -1.75, [0.5, 0.9, 0.65, 0.4], INK, max_h=0.7)
        xg = VGroup(xcard, xt, xsub, xbars)
        self.play(FadeIn(xg, shift=RIGHT * 0.2), run_time=0.8)
        rows = [
            (0.95, "W_Q", "Q", BLUE, "n × d_k"),
            (-0.45, "W_K", "K", ORANGE, "n × d_k"),
            (-1.85, "W_V", "V", GREEN, "n × d_v"),
        ]
        groups = []
        caps = ["Embeddings times W Q gives the queries…",
                "…times W K gives the keys…",
                "…times W V gives the values."]
        for (y, wname, out, color, shape), cap in zip(rows, caps):
            wchip = chip(wname, color=color, edge=color, size=28)
            wchip.move_to([-0.9, y, 0])
            a_in = Arrow([-3.05, y, 0], [-1.95, y, 0], color=MUTED,
                         stroke_width=4, buff=0.05)
            a_out = Arrow([0.15, y, 0], [1.6, y, 0], color=color,
                          stroke_width=4, buff=0.05)
            ocard = panel(3.6, 1.18).move_to([3.7, y, 0])
            ot = txt(f"{out}   ({shape})", size=29, color=color,
                     weight=BOLD, font=MONO)
            ot.move_to([3.7, y, 0])
            g = VGroup(a_in, wchip, a_out, ocard, ot)
            groups.append(g)
            self.play(FadeIn(g, shift=RIGHT * 0.2), run_time=0.8)
            self.say(cap)
            self.wait(0.4)
        note = txt("training tunes W_Q, W_K, W_V — “matching” is learned",
                   size=25, color=YELLOW, weight=BOLD)
        note.move_to([0.4, -2.72, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Training tunes them, so matching means something useful.")
        self.end_seg()
        self.clear(head, xg, note, *groups)

    # -- 04: scores as heatmap row ------------------------------------------------
    def seg_scores(self):
        self.begin_seg(4)
        head = header("STEP 1 · SCORE", "Dot the query with every key")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("scores  =  q_it · Kᵀ      (one score per token)",
                      size=30, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.62, 0])
        self.play(FadeIn(formula, shift=DOWN * 0.12), run_time=0.6)
        self.say("Now score the match: q for “it”, dotted with every key.")
        n = len(TOKENS)
        cw, gap = 1.52, 0.18
        total = n * cw + (n - 1) * gap
        x0 = -total / 2 + cw / 2
        cells, labels, vals, bars = [], [], [], []
        max_raw = max(RAW)
        for i, (tok, s) in enumerate(zip(TOKENS, RAW)):
            x = x0 + i * (cw + gap)
            frac = s / max_raw
            cell = Rectangle(width=cw, height=1.05, stroke_color=PANEL_EDGE,
                             stroke_width=2, fill_color=BLUE,
                             fill_opacity=0.08 + 0.85 * frac)
            cell.move_to([x, 0.35, 0])
            lab = txt(tok, size=24, color=INK, weight=BOLD, font=MONO)
            lab.move_to([x, 1.12, 0])
            val = txt(f"{s:.0f}", size=30,
                      color=YELLOW if s == max_raw else INK,
                      weight=BOLD, font=MONO)
            val.move_to([x, 0.35, 0])
            bh = 0.12 + 1.25 * frac
            bar = Rectangle(width=0.62, height=bh, stroke_width=0,
                            fill_color=YELLOW if s == max_raw else BLUE,
                            fill_opacity=0.9)
            bar.move_to([x, -1.85 + bh / 2, 0])
            cells.append(cell); labels.append(lab)
            vals.append(val); bars.append(bar)
        base = Line([-total / 2 - 0.2, -1.85, 0], [total / 2 + 0.2, -1.85, 0],
                    color=PANEL_EDGE, stroke_width=2)
        self.play(LaggedStart(*[FadeIn(VGroup(c, l, v), scale=0.85)
                                for c, l, v in zip(cells, labels, vals)],
                              lag_ratio=0.12, run_time=1.6))
        self.say("A big dot product means: this token is relevant to me.")
        self.play(FadeIn(base),
                  LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.1, run_time=1.2))
        note = txt("“animal” scores highest — illustrative values",
                   size=25, color=MUTED)
        note.move_to([0, -2.45, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.say("“Animal” wins by a lot. But raw scores have a problem…")
        self.end_seg()
        self.clear(head, formula, note, base, *cells, *labels, *vals, *bars)

    # -- 05: scaling --------------------------------------------------------------
    def _weight_panel(self, cx, title, weights, color, highlight=True):
        card = panel(5.6, 3.9).move_to([cx, -0.5, 0])
        t = txt(title, size=26, color=color, weight=BOLD)
        if t.width > 5.2:
            t.scale_to_fit_width(5.2)
        t.move_to([cx, 1.12, 0])
        parts = [card, t]
        bw, gap = 0.52, 0.2
        total = len(weights) * bw + (len(weights) - 1) * gap
        x = cx - total / 2 + bw / 2
        for tok, w in zip(TOKENS, weights):
            bh = max(0.05, 1.85 * w)
            is_max = highlight and w == max(weights)
            bar = Rectangle(width=bw, height=bh, stroke_width=0,
                            fill_color=YELLOW if is_max else color,
                            fill_opacity=0.92)
            bar.move_to([x, -1.55 + bh / 2, 0])
            lab = txt(tok[:4], size=18, color=MUTED, font=MONO)
            lab.move_to([x, -1.85, 0])
            parts += [bar, lab]
            if w > 0.12:
                vt = txt(f"{w:.2f}", size=20, color=INK, weight=BOLD,
                         font=MONO)
                vt.move_to([x, -1.55 + bh + 0.24, 0])
                parts.append(vt)
            x += bw + gap
        parts.append(Line([cx - total / 2 - 0.15, -1.55, 0],
                          [cx + total / 2 + 0.15, -1.55, 0],
                          color=PANEL_EDGE, stroke_width=2))
        return VGroup(*parts)

    def seg_scaling(self):
        self.begin_seg(5)
        head = header("STEP 2 · SCALE", "Divide by √d_k — or softmax saturates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("First, scale: divide by the square root of d k.")
        left = self._weight_panel(-3.2, "softmax(raw scores) — saturated",
                                  WEIGHTS_RAW, RED)
        self.play(FadeIn(left, shift=UP * 0.18), run_time=0.9)
        self.say("Unscaled, one winner takes everything; gradients vanish.")
        self.wait(0.7)
        right = self._weight_panel(3.2, "softmax(scores / √64) — usable",
                                   WEIGHTS, GREEN)
        arrow = Arrow([-0.25, -0.5, 0], [0.25, -0.5, 0], color=YELLOW,
                      stroke_width=5, buff=0.03)
        self.play(Create(arrow), FadeIn(right, shift=UP * 0.18), run_time=0.9)
        self.say("Scaled, the weights stay soft and trainable.")
        why = txt("Var(q·k) grows with d_k  →  std ≈ √d_k  →  divide it out",
                  size=25, color=YELLOW, weight=BOLD, font=MONO)
        if why.width > 12.2:
            why.scale_to_fit_width(12.2)
        why.move_to([0, -2.62, 0])
        self.play(FadeIn(why, shift=UP * 0.12), run_time=0.6)
        self.say("Dot-product variance grows with dimension — divide it out.")
        self.end_seg()
        self.clear(head, left, right, arrow, why)

    # -- 06: softmax weights -> weighted sum of V ---------------------------------
    def seg_softmax_out(self):
        self.begin_seg(6)
        head = header("STEPS 3–4 · MIX", "Softmax weights blend the values")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Softmax turns scores into weights that sum to one.")
        order = sorted(range(len(TOKENS)), key=lambda i: -WEIGHTS[i])
        top = order[:3]
        rest_w = 1.0 - sum(WEIGHTS[i] for i in top)
        rows_spec = [(TOKENS[i], WEIGHTS[i]) for i in top] + \
                    [("all others", rest_w)]
        groups, arrows = [], []
        for i, (tok, w) in enumerate(rows_spec):
            y = 1.25 - i * 0.95
            lab = txt(f"{w:.2f} ×  V[{tok}]", size=27, color=INK,
                      weight=BOLD, font=MONO)
            lab.move_to([-5.9 + lab.width / 2, y, 0])
            track = Rectangle(width=2.7, height=0.34,
                              stroke_color=PANEL_EDGE, stroke_width=2,
                              fill_color="#0E1528", fill_opacity=1)
            track.move_to([-0.35, y, 0])
            bw = max(0.06, 2.7 * w)
            bar = Rectangle(width=bw, height=0.34, stroke_width=0,
                            fill_color=GREEN if i == 0 else BLUE,
                            fill_opacity=0.9)
            bar.move_to([-0.35 - 1.35 + bw / 2, y, 0])
            g = VGroup(lab, track, bar)
            groups.append(g)
            arrows.append(Arrow([1.15, y, 0], [2.15, -0.18, 0],
                                color=GREEN if i == 0 else MUTED,
                                stroke_width=4 if i == 0 else 3, buff=0.05))
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in groups],
                              lag_ratio=0.18, run_time=1.5))
        total = txt("Σ weights = 1.00", size=25, color=YELLOW, weight=BOLD,
                    font=MONO)
        total.move_to([-3.4, -2.15, 0])
        self.play(FadeIn(total), run_time=0.5)
        self.say("Then the output is a weighted sum of values…")
        out_card = panel(3.9, 2.9).move_to([4.25, -0.18, 0])
        out_t = txt("output for “it”", size=27, color=YELLOW, weight=BOLD)
        out_t.move_to([4.25, 0.85, 0])
        out_bars = vec_bars(4.25, -0.25, [0.7, 0.95, 0.5, 0.8, 0.6], GREEN)
        out_n = txt("“it” + mostly-animal\nmeaning blended in", size=23,
                    color=MUTED)
        out_n.move_to([4.25, -1.35, 0])
        out_g = VGroup(out_card, out_t, out_bars, out_n)
        self.play(*[Create(a) for a in arrows], FadeIn(out_g, scale=0.9),
                  run_time=1.1)
        self.say("…mostly “animal”, blended into a context-aware “it”.")
        self.end_seg()
        self.clear(head, total, out_g, *groups, *arrows)

    # -- 07: causal mask ------------------------------------------------------------
    def seg_causal(self):
        self.begin_seg(7)
        head = header("FOR GENERATION", "Causal mask: never peek at the future")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("For generation, add a causal mask.")
        toks = ["The", "animal", "crossed", "because", "it", "was"]
        n = len(toks)
        cell, gap = 0.58, 0.07
        total = n * cell + (n - 1) * gap
        x0, y0 = -total / 2 - 1.15, 0.92
        row_labels, col_labels, rows = [], [], []
        for j, tok in enumerate(toks):
            lab = txt(tok, size=21, color=MUTED, font=MONO)
            lab.rotate(-0.5)
            lab.move_to([x0 + j * (cell + gap) + cell / 2, y0 + 0.58, 0])
            col_labels.append(lab)
        for i, tok in enumerate(toks):
            lab = txt(tok, size=22, color=INK, weight=BOLD, font=MONO)
            lab.move_to([x0 - 0.25 - lab.width / 2,
                          y0 - i * (cell + gap) - cell / 2, 0])
            row_labels.append(lab)
            row = VGroup()
            for j in range(n):
                allowed = j <= i
                c = Rectangle(width=cell, height=cell,
                              stroke_color=PANEL_EDGE, stroke_width=1.5,
                              fill_color=GREEN if allowed else "#1A1226",
                              fill_opacity=0.75 if allowed else 0.9)
                c.move_to([x0 + j * (cell + gap) + cell / 2,
                            y0 - i * (cell + gap) - cell / 2, 0])
                mark = txt("✓" if allowed else "✗", size=24,
                           color=BG if allowed else RED, weight=BOLD)
                mark.move_to(c.get_center())
                row.add(VGroup(c, mark))
            rows.append(row)
        self.play(FadeIn(VGroup(*col_labels)), FadeIn(VGroup(*row_labels)),
                  run_time=0.7)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows],
                              lag_ratio=0.16, run_time=1.7))
        self.say("Each position sees itself and the past — never the future.")
        side = VGroup(
            txt("masked → −∞", size=27, color=RED, weight=BOLD,
                font=MONO),
            txt("softmax gives them\nweight 0", size=25, color=MUTED),
            txt("that's what makes\nnext-token prediction\nhonest", size=25,
                color=YELLOW, weight=BOLD),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        side.move_to([4.15, -0.35, 0])
        self.play(FadeIn(side, shift=LEFT * 0.2), run_time=0.8)
        self.say("Masked scores become minus infinity: zero weight after softmax.")
        self.end_seg()
        self.clear(head, side, VGroup(*col_labels), VGroup(*row_labels), *rows)

    # -- 08: complexity trap ---------------------------------------------------------
    def seg_complexity(self):
        self.begin_seg(8)
        head = header("WATCH OUT", "The trap: attention is O(n² · d)")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("The trap is cost: every token compares with every token.")
        specs = [(-4.3, 0.95, "n = 1k", "1M scores", BLUE),
                 (-0.6, 1.9, "n = 2k", "4M scores", ORANGE),
                 (3.6, 3.8, "n = 4k", "16M scores", RED)]
        groups = []
        for x, side, nlab, slab, color in specs:
            sq = Rectangle(width=side, height=side, stroke_color=color,
                           stroke_width=3, fill_color=color, fill_opacity=0.28)
            sq.move_to([x, -0.55 + (side - 0.95) / 2 - 0.45, 0])
            # align bottoms at y=-1.95
            sq.move_to([x, -1.95 + side / 2, 0])
            nl = txt(nlab, size=27, color=INK, weight=BOLD, font=MONO)
            nl.move_to([x, -2.35, 0])
            sl = txt(slab, size=24, color=color, weight=BOLD, font=MONO)
            sl.move_to([x, -1.95 + side + 0.32, 0])
            g = VGroup(sq, nl, sl)
            groups.append(g)
        self.play(FadeIn(groups[0], shift=UP * 0.15), run_time=0.7)
        self.say("One thousand tokens: a million scores per head, per layer.")
        self.play(FadeIn(groups[1], shift=UP * 0.15), run_time=0.7)
        self.say("Double the context…")
        self.play(FadeIn(groups[2], shift=UP * 0.15), run_time=0.8)
        self.say("…and the score matrix quadruples. That's the n-squared wall.")
        self.end_seg()
        self.clear(head, *groups)

    # -- 09: formula + code ------------------------------------------------------------
    def seg_code(self):
        self.begin_seg(9)
        head = header("THE FORMULA, IN CODE", "Scaled dot-product attention")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Attention(Q, K, V) = softmax( QKᵀ / √d_k ) V",
                      size=33, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.3:
            formula.scale_to_fit_width(12.3)
        formula.move_to([0, 1.58, 0])
        self.play(FadeIn(formula, shift=DOWN * 0.12), run_time=0.7)
        self.say("In code, it is just a few lines.")
        lines = [
            "def attention(Q, K, V, mask=None):",
            "    scores = Q @ K.T / math.sqrt(d_k)",
            "    scores = scores.masked_fill(mask, -inf)  # causal",
            "    weights = softmax(scores, dim=-1)",
            "    return weights @ V",
        ]
        card = panel(11.6, 3.35).move_to([0, -0.85, 0])
        self.play(FadeIn(card), run_time=0.5)
        line_objs = []
        for i, s in enumerate(lines):
            t = txt(s, size=27, color=INK, font=MONO)
            if t.width > 11.0:
                t.scale_to_fit_width(11.0)
            t.move_to([-5.45 + t.width / 2, 0.32 - i * 0.58, 0])
            line_objs.append(t)
        caps = [None,
                "Q times K transpose, over root d k…",
                "…apply the causal mask…",
                "…softmax into weights…",
                "…and mix the values. That's attention."]
        hl = None
        for t, cap in zip(line_objs, caps):
            self.play(FadeIn(t, shift=RIGHT * 0.15), run_time=0.55)
            if cap:
                new_hl = RoundedRectangle(
                    corner_radius=0.08, width=11.25, height=0.52,
                    stroke_color=YELLOW, stroke_width=2.5, fill_opacity=0)
                new_hl.move_to([0, t.get_center()[1], 0])
                if hl is None:
                    self.play(Create(new_hl), run_time=0.4)
                else:
                    self.play(Transform(hl, new_hl), run_time=0.4)
                    new_hl = hl
                hl = new_hl
                self.say(cap)
                self.wait(0.35)
        self.end_seg()
        self.clear(head, formula, card, hl, *line_objs)

    # -- 10: recap + follow-up -----------------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Queries seek, keys advertise, values deliver")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Recap.")
        rows_spec = [
            ("Q — query", "what I seek", BLUE),
            ("K — key", "what I offer", ORANGE),
            ("V — value", "what I pass on", GREEN),
        ]
        rows = []
        for i, (a, b, c) in enumerate(rows_spec):
            y = 1.15 - i * 0.92
            card = panel(11.4, 0.8).move_to([0, y, 0])
            ta = txt(a, size=26, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt("→", size=28, color=YELLOW, weight=BOLD)
            tar.move_to([-1.7, y, 0])
            tb = txt(b, size=27, weight=BOLD)
            tb.move_to([-1.05 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.6)
            self.say(["Queries seek.", "Keys advertise.",
                      "Values deliver."][i])
            self.wait(0.35)
        qcard = panel(11.4, 1.3).move_to([0, -1.85, 0])
        q = txt("Follow-up: why scale by √d_k — and what breaks\n"
                "if d_k gets huge?", size=29, color=YELLOW, weight=BOLD)
        q.move_to([0, -1.85, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up: why the square root — and what if d k gets huge?")
        end = txt("Attention Deep Dive — 3 / 40", size=24, color=MUTED,
                  font=MONO)
        end.move_to([0, -2.78, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, qcard, q, end, *rows, run_time=0.9)
        self.wait(0.4)
