"""
LLM & GenAI Interview 40, #4: Decoder-Only Generation and Sampling.

Draft:  manim -qm llm04_generation_sampling.py GenerationSamplingVideo
Final:  manim -qh --frame_rate 30 llm04_generation_sampling.py GenerationSamplingVideo

No LaTeX. Narration is generic synthetic speech (Kokoro af_heart) muxed
afterwards; segment timings are the measured segment durations plus a
fixed gap, so picture and narration stay in sync beat by beat.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, Text, Transform, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Measured Kokoro af_heart segment durations (seconds), segments 01..10.
SEG_DUR = [9.09, 11.31, 12.39, 11.18, 11.56, 11.07, 12.63, 12.14, 13.89, 12.22]
GAP = 0.75  # silence between narration segments

CANDS = ["Paris", "London", "Berlin", "Madrid", "Rome"]
BASE_P = [0.60, 0.20, 0.10, 0.06, 0.04]
BAR_COLORS = [BLUE, "#7FB8FF", "#A8CCFF", MUTED, MUTED]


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


def chip(label, color=INK, edge=PANEL_EDGE, fill=PANEL, size=26):
    t = txt(label, size=size, color=color, weight=BOLD, font=MONO)
    box = RoundedRectangle(corner_radius=0.14, width=t.width + 0.42,
                           height=0.62, stroke_color=edge, stroke_width=2,
                           fill_color=fill, fill_opacity=0.95)
    t.move_to(box.get_center())
    return VGroup(box, t)


def bars_group(probs, labels=CANDS, colors=None, x_label=-5.55, x0=-4.35,
               max_w=6.6, y_top=1.15, dy=0.72, h=0.44, decimals=0):
    """Horizontal probability bars; fixed submobject structure so groups
    with the same labels can Transform into each other."""
    colors = colors or BAR_COLORS
    parts = []
    for i, (p, lab, c) in enumerate(zip(probs, labels, colors)):
        y = y_top - i * dy
        lt = txt(lab, size=25, color=INK, weight=BOLD)
        lt.move_to([x_label, y, 0])
        track = Rectangle(width=max_w, height=h, stroke_color=PANEL_EDGE,
                          stroke_width=1.5, fill_color="#0E1528",
                          fill_opacity=1)
        track.move_to([x0 + max_w / 2, y, 0])
        w = max(0.05, max_w * p)
        bar = Rectangle(width=w, height=h, stroke_width=0,
                        fill_color=c, fill_opacity=0.92)
        bar.move_to([x0 + w / 2, y, 0])
        vt = txt(f"{p * 100:.{decimals}f}%", size=24, color=c, weight=BOLD,
                 font=MONO)
        vt.move_to([x0 + max_w + 0.62, y, 0])
        parts += [lt, track, bar, vt]
    return VGroup(*parts)


def temp_probs(T):
    q = [p ** (1.0 / T) for p in BASE_P]
    s = sum(q)
    return [v / s for v in q]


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


class GenerationSamplingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()
        self.seg_loop()
        self.seg_softmax()
        self.seg_greedy()
        self.seg_temperature()
        self.seg_topk()
        self.seg_topp()
        self.seg_practice()
        self.seg_traps()
        self.seg_recap()

    # -- 01: hook ------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "LLM & GENAI INTERVIEW 40   •   GENERATION", "4.",
            "Decoder-Only Generation & Sampling",
            "Same prompt. Same model. Different answer — why?")
        prompt = chip('prompt: "The capital of France is…"', color=YELLOW,
                      edge=YELLOW, size=25)
        prompt.move_to([0, 0.45, 0])
        self.play(FadeIn(prompt, shift=UP * 0.15), run_time=0.6)
        cards = []
        for x, lab, body, color in [
                (-3.15, "RUN 1", "“Paris, and it is\nfamous for the\nEiffel Tower.”", BLUE),
                (3.15, "RUN 2", "“Paris — a city\nof art, history,\nand cafés.”", ORANGE)]:
            card = panel(5.4, 2.5).move_to([x, -1.35, 0])
            lt = txt(lab, size=23, color=color, weight=BOLD, font=MONO)
            lt.move_to([x, -0.42, 0])
            bt = txt(body, size=27)
            bt.move_to([x, -1.55, 0])
            cards.append(VGroup(card, lt, bt))
        self.say("Same prompt, same model…")
        self.play(FadeIn(cards[0], shift=UP * 0.2), run_time=0.7)
        self.say("…two different answers. The weights didn't change.")
        self.wait(0.8)
        self.play(FadeIn(cards[1], shift=UP * 0.2), run_time=0.7)
        self.say("The randomness comes from sampling.")
        self.end_seg()
        self.clear(badge, title_row, hook, prompt, cards[0], cards[1])

    # -- 02: autoregressive loop ---------------------------------------------
    def seg_loop(self):
        self.begin_seg(2)
        head = header("THE LOOP", "One token at a time, then repeat")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("A decoder-only model writes one token at a time.")
        words = ["The", "capital", "of", "France", "is"]
        chips = VGroup(*[chip(w) for w in words]).arrange(RIGHT, buff=0.22)
        chips.move_to([-1.1, 1.05, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in chips],
                              lag_ratio=0.18, run_time=1.2))
        model = panel(5.6, 1.15).move_to([-1.1, -0.55, 0])
        mtxt = txt("MODEL  →  next-token distribution", size=25, color=BLUE,
                   weight=BOLD, font=MONO)
        if mtxt.width > 5.2:
            mtxt.scale_to_fit_width(5.2)
        mtxt.move_to(model.get_center())
        a1 = Arrow([-1.1, 0.62, 0], [-1.1, 0.12, 0], color=BLUE,
                   stroke_width=5, buff=0.05)
        self.play(Create(a1), FadeIn(model), FadeIn(mtxt), run_time=0.8)
        self.wait(1.4)
        self.say("Read everything so far, predict the next token…")
        new_chip = chip("Paris", color=GREEN, edge=GREEN)
        new_chip.next_to(chips, RIGHT, buff=0.22)
        a2 = Arrow([new_chip.get_center()[0], -0.05, 0],
                   [new_chip.get_center()[0], 0.62, 0], color=GREEN,
                   stroke_width=5, buff=0.05)
        self.play(Create(a2), FadeIn(new_chip, shift=UP * 0.15), run_time=0.8)
        self.say("…append it, and repeat. Autoregressive generation.")
        self.wait(1.2)
        steps = VGroup(*[chip(s, size=22) for s in
                         ["1 read", "2 predict", "3 append", "4 repeat ↺"]]
                       ).arrange(RIGHT, buff=0.25)
        steps.move_to([0, -1.85, 0])
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.12) for s in steps],
                              lag_ratio=0.2, run_time=1.0))
        self.end_seg()
        self.clear(head, chips, model, mtxt, a1, a2, new_chip, steps)

    # -- 03: logits -> softmax -------------------------------------------------
    def seg_softmax(self):
        self.begin_seg(3)
        head = header("EACH STEP", "Logits in, probabilities out")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        logits = [3.2, 2.1, 1.4, 0.9, 0.5]
        lrows = VGroup()
        for i, (lab, z) in enumerate(zip(CANDS, logits)):
            t = txt(f"{lab:<7} {z:+.1f}", size=26, color=MUTED, font=MONO)
            t.move_to([-5.15, 1.15 - i * 0.72, 0])
            lrows.add(t)
        lhead = txt("logits z", size=24, color=YELLOW, weight=BOLD, font=MONO)
        lhead.move_to([-5.15, 1.85, 0])
        self.play(FadeIn(lhead),
                  LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in lrows],
                              lag_ratio=0.15, run_time=1.0))
        self.say("The model outputs logits — one score per vocabulary token.")
        self.wait(2.0)
        arrow = Arrow([-3.55, -0.3, 0], [-2.75, -0.3, 0], color=YELLOW,
                      stroke_width=6, buff=0.05)
        sm = txt("softmax", size=24, color=YELLOW, weight=BOLD, font=MONO)
        sm.move_to([-3.15, 0.34, 0])
        formula = txt("pᵢ = exp(zᵢ) / Σ exp(zⱼ)", size=26, color=YELLOW,
                      weight=BOLD, font=MONO)
        formula.move_to([1.6, 1.85, 0])
        self.play(Create(arrow), FadeIn(sm), FadeIn(formula), run_time=0.8)
        bars = bars_group(BASE_P, x_label=-1.55, x0=-0.45, max_w=4.6)
        self.play(FadeIn(bars, shift=RIGHT * 0.2), run_time=1.0)
        self.say("Softmax makes probabilities: Paris 60%, London 20%…")
        self.wait(2.0)
        note = txt("…over the whole vocabulary — top 5 shown",
                   size=23, color=MUTED)
        note.move_to([1.6, -2.15, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.say("Now: how do we pick the next token?")
        self.end_seg()
        self.clear(head, lrows, lhead, arrow, sm, formula, bars, note)

    # -- 04: greedy trap -------------------------------------------------------
    def seg_greedy(self):
        self.begin_seg(4)
        head = header("GREEDY DECODING", "Always pick the top token")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rule = chip("next = argmax p   (no randomness)", color=BLUE,
                    edge=BLUE, size=26)
        rule.move_to([0, 1.35, 0])
        self.play(FadeIn(rule, shift=UP * 0.15), run_time=0.7)
        self.say("Greedy decoding always picks the most likely token.")
        phrase = ["the", "cat", "sat.", "the", "cat", "sat.", "the", "cat", "sat."]
        chips = VGroup(*[chip(w, size=24,
                              color=RED if i >= 3 else INK,
                              edge=RED if i >= 6 else PANEL_EDGE)
                         for i, w in enumerate(phrase)]
                       ).arrange(RIGHT, buff=0.18)
        if chips.width > 12.2:
            chips.scale_to_fit_width(12.2)
        chips.move_to([0, 0.15, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.16, run_time=1.8))
        self.wait(1.4)
        self.say("Sounds safe — but it can fall into loops.")
        loop = txt("↺  each repetition makes the next one more likely",
                   size=27, color=RED, weight=BOLD)
        loop.move_to([0, -0.95, 0])
        self.play(FadeIn(loop, shift=UP * 0.12), run_time=0.7)
        self.say("The same phrase, again and again.")
        self.wait(1.2)
        fix = txt("Sampling adds controlled randomness instead.",
                  size=27, color=GREEN, weight=BOLD)
        fix.move_to([0, -1.75, 0])
        self.play(FadeIn(fix, shift=UP * 0.12), run_time=0.7)
        self.end_seg()
        self.clear(head, rule, chips, loop, fix)

    # -- 05: temperature --------------------------------------------------------
    def seg_temperature(self):
        self.begin_seg(5)
        head = header("TEMPERATURE", "Reshape the distribution")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = panel(4.3, 2.5).move_to([4.35, 0.15, 0])
        f1 = txt("pᵢ ∝ exp(zᵢ / T)", size=26, color=YELLOW, weight=BOLD,
                 font=MONO)
        f1.move_to([4.35, 0.95, 0])
        tread = txt("T = 1.0", size=44, color=BLUE, weight=BOLD, font=MONO)
        tread.move_to([4.35, 0.05, 0])
        fnote = txt("divide logits by T,\nthen softmax", size=23, color=MUTED)
        fnote.move_to([4.35, -0.72, 0])
        self.play(FadeIn(formula), FadeIn(f1), FadeIn(tread), FadeIn(fnote),
                  run_time=0.8)
        bars = bars_group(BASE_P, max_w=5.4, decimals=1)
        self.play(FadeIn(bars, shift=RIGHT * 0.2), run_time=0.8)
        self.say("Temperature rescales the logits before softmax.")

        def morph(T, color, cap):
            nonlocal bars, tread
            new_bars = bars_group(temp_probs(T), max_w=5.4, decimals=1)
            new_t = txt(f"T = {T:.1f}", size=44, color=color, weight=BOLD,
                        font=MONO)
            new_t.move_to(tread.get_center())
            self.say(cap)
            self.play(Transform(bars, new_bars),
                      Transform(tread, new_t), run_time=1.5)

        self.wait(1.6)
        morph(0.2, GREEN, "Low T sharpens: the favorite takes almost all.")
        self.wait(2.2)
        morph(2.0, ORANGE, "High T flattens: long shots get a real chance.")
        self.end_seg()
        self.clear(head, formula, f1, tread, fnote, bars)

    # -- 06: top-k ---------------------------------------------------------------
    def seg_topk(self):
        self.begin_seg(6)
        head = header("TOP-K SAMPLING", "Keep only the k best")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        badge = chip("k = 3", color=YELLOW, edge=YELLOW, size=28)
        badge.move_to([4.9, 1.55, 0])
        self.play(FadeIn(badge), run_time=0.5)
        bars = bars_group(BASE_P, max_w=6.2)
        self.play(FadeIn(bars, shift=RIGHT * 0.2), run_time=0.8)
        self.say("Top-k keeps only the k most likely tokens.")
        cut = DashedLine([-6.3, -0.62, 0], [2.6, -0.62, 0], color=RED,
                         stroke_width=5)
        cutlab = txt("✗ cut off", size=24, color=RED, weight=BOLD)
        cutlab.move_to([3.6, -0.62, 0])
        self.play(Create(cut), FadeIn(cutlab), run_time=0.7)
        self.say("Below third place: gone, however close it was.")
        self.wait(1.6)
        renorm = [0.60 / 0.90, 0.20 / 0.90, 0.10 / 0.90, 0.0, 0.0]
        colors = [GREEN, GREEN, GREEN, "#3A4358", "#3A4358"]
        new_bars = bars_group(renorm, colors=colors, max_w=6.2)
        self.play(Transform(bars, new_bars), run_time=1.3)
        self.say("Then renormalize the survivors and sample from them.")
        self.wait(1.4)
        note = txt("fixed k — same count, confident or not",
                   size=24, color=MUTED)
        note.move_to([-1.2, -2.35, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.end_seg()
        self.clear(head, badge, bars, cut, cutlab, note)

    # -- 07: top-p -----------------------------------------------------------------
    def seg_topp(self):
        self.begin_seg(7)
        head = header("TOP-P (NUCLEUS)", "Keep enough probability mass")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cum = [0.60, 0.80, 0.90, 0.96, 1.00]
        bars = bars_group(BASE_P, max_w=5.6, y_top=1.3, dy=0.62, h=0.4)
        self.play(FadeIn(bars, shift=RIGHT * 0.2), run_time=0.8)
        cumlabs = VGroup()
        for i, c in enumerate(cum):
            t = txt(f"Σ {c:.2f}", size=23,
                    color=GREEN if c <= 0.90 else MUTED, weight=BOLD,
                    font=MONO)
            t.move_to([3.35, 1.3 - i * 0.62, 0])
            cumlabs.add(t)
        self.say("Top-p adapts: add tokens until the mass reaches p.")
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in cumlabs],
                              lag_ratio=0.2, run_time=1.2))
        bracket = Line([-6.38, 1.62, 0], [-6.38, -0.28, 0], color=GREEN,
                       stroke_width=5)
        blab = txt("nucleus\np = 0.90", size=23, color=GREEN, weight=BOLD)
        blab.move_to([5.25, 0.55, 0])
        self.play(Create(bracket), FadeIn(blab), run_time=0.7)
        self.wait(1.4)
        self.say("Smallest set reaching ninety percent — that's the nucleus.")
        self.wait(1.4)
        # adaptivity: confident vs flat mini rows
        rows = []
        for y, lab, probs, keep in [
                (-1.75, "confident → keep 1", [0.92, 0.05, 0.03], 1),
                (-2.45, "uncertain → keep many",
                 [0.22, 0.20, 0.19, 0.17, 0.12, 0.10], 5)]:
            lt = txt(lab, size=23, color=MUTED, weight=BOLD)
            lt.move_to([-4.35, y, 0])
            cells = VGroup()
            x = -1.9
            for i, p in enumerate(probs):
                w = 0.35 + 2.2 * p
                r = Rectangle(width=w, height=0.42, stroke_width=0,
                              fill_color=GREEN if i < keep else "#3A4358",
                              fill_opacity=0.92)
                r.move_to([x + w / 2, y, 0])
                cells.add(r)
                x += w + 0.08
            rows.append(VGroup(lt, cells))
        self.play(FadeIn(rows[0], shift=UP * 0.12), run_time=0.6)
        self.say("Confident step: keep few.")
        self.play(FadeIn(rows[1], shift=UP * 0.12), run_time=0.6)
        self.say("Uncertain step: keep many. The count adapts.")
        self.end_seg()
        self.clear(head, bars, cumlabs, bracket, blab, rows[0], rows[1])

    # -- 08: practical settings ------------------------------------------------------
    def seg_practice(self):
        self.begin_seg(8)
        head = header("IN PRACTICE", "Settings you can defend")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        code = panel(7.6, 3.6).move_to([-2.35, -0.35, 0])
        lines = [
            ("# code / factual", MUTED),
            ("temperature=0.2, top_p=0.9", GREEN),
            ("", INK),
            ("# creative writing", MUTED),
            ("temperature=0.9, top_p=0.95", ORANGE),
        ]
        code_txt = VGroup()
        for i, (s, c) in enumerate(lines):
            if not s:
                continue
            t = txt(s, size=27, color=c, weight=BOLD, font=MONO)
            t.move_to([-5.75 + t.width / 2, 0.95 - i * 0.62, 0])
            code_txt.add(t)
        self.play(FadeIn(code), run_time=0.6)
        self.say("Code and factual answers: low temperature, near 0.2.")
        self.wait(1.8)
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1)
                                for t in code_txt[:2]],
                              lag_ratio=0.3, run_time=0.8))
        self.say("Creative writing: higher, top-p around 0.9.")
        self.wait(1.8)
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1)
                                for t in code_txt[2:]],
                              lag_ratio=0.3, run_time=0.8))
        knob = panel(4.2, 3.6).move_to([4.15, -0.35, 0])
        kt = txt("TUNE ONE\nKNOB\nAT A TIME", size=34, color=YELLOW,
                 weight=BOLD)
        kt.move_to(knob.get_center())
        self.play(FadeIn(knob, shift=UP * 0.15), FadeIn(kt), run_time=0.7)
        self.say("And tune one knob at a time, so you know what helped.")
        self.end_seg()
        self.clear(head, code, code_txt, knob, kt)

    # -- 09: traps ---------------------------------------------------------------------
    def seg_traps(self):
        self.begin_seg(9)
        head = header("WATCH OUT", "Two traps that catch candidates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Two traps.")
        cx = -3.15
        card1 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t1 = txt("TRAP 1 · T = 0", size=27, color=RED, weight=BOLD)
        t1.move_to([cx, 1.18, 0])
        b1 = txt("≠ guaranteed\ndeterministic", size=32, weight=BOLD)
        b1.move_to([cx, 0.25, 0])
        n1 = txt("batching + floating point\ncan flip close calls",
                 size=24, color=MUTED)
        n1.move_to([cx, -1.35, 0])
        g1 = VGroup(card1, t1, b1, n1)
        self.play(FadeIn(g1, shift=UP * 0.18), run_time=0.8)
        self.say("Temperature zero is not guaranteed deterministic when served.")
        self.wait(2.6)
        cx = 3.15
        card2 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t2 = txt("TRAP 2 · sampling", size=27, color=ORANGE, weight=BOLD)
        t2.move_to([cx, 1.18, 0])
        b2 = txt("≠ knowledge", size=32, weight=BOLD)
        b2.move_to([cx, 0.25, 0])
        n2 = txt("it reshuffles what the model\nbelieves — no new facts",
                 size=24, color=MUTED)
        n2.move_to([cx, -1.35, 0])
        g2 = VGroup(card2, t2, b2, n2)
        self.play(FadeIn(g2, shift=UP * 0.18), run_time=0.8)
        self.say("And sampling never adds knowledge.")
        self.wait(1.8)
        self.end_seg()
        self.clear(head, g1, g2)

    # -- 10: recap + follow-up ------------------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Predict, reshape, trim, sample")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Recap the pipeline.")
        rows_spec = [
            ("model", "predicts a distribution", BLUE),
            ("temperature", "reshapes it", ORANGE),
            ("top-k / top-p", "trim it", GREEN),
            ("sample", "pick the next token, repeat ↺", YELLOW),
        ]
        rows = []
        for i, (a, b, c) in enumerate(rows_spec):
            y = 1.25 - i * 0.82
            card = panel(11.4, 0.72).move_to([0, y, 0])
            ta = txt(a, size=25, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt("→", size=28, color=YELLOW, weight=BOLD)
            tar.move_to([-1.6, y, 0])
            tb = txt(b, size=26, weight=BOLD)
            tb.move_to([-1.05 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows],
                              lag_ratio=0.22, run_time=1.4))
        self.say("Predict, reshape, trim, then sample.")
        self.wait(2.0)
        qcard = panel(11.4, 1.25).move_to([0, -2.05, 0])
        q = txt("Follow-up: distribution is flat — top-k or top-p?",
                size=29, color=YELLOW, weight=BOLD)
        if q.width > 10.8:
            q.scale_to_fit_width(10.8)
        q.move_to([0, -2.05, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up: when it's flat, which trims better?")
        self.wait(1.4)
        end = txt("Generation & Sampling — 4 / 40", size=24, color=MUTED,
                  font=MONO)
        end.move_to([0, -2.85, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, *rows, qcard, q, end, run_time=0.9)
        self.wait(0.4)
