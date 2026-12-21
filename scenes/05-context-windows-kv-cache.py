"""
LLM & GenAI Interview 40, #5: Context Windows and the KV Cache (pilot).

Draft:  manim -qm llm05_context_kv_cache.py ContextKVCacheVideo
Final:  manim -qh --frame_rate 30 llm05_context_kv_cache.py ContextKVCacheVideo

No LaTeX, no TTS in-scene. Voiced final muxes generic synthetic Kokoro
af_heart narration (not any real person's voice, not a clone) at cumulative
segment starts. SEG_DUR = measured Kokoro durations; GAP between segments.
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

SEG_DUR = [10.41, 11.22, 11.16, 11.82, 10.50, 11.43, 11.73, 15.38, 12.65, 10.94]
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


def token(x, y, label, color, w=0.92, h=0.62, size=21, fill_op=0.22):
    box = RoundedRectangle(corner_radius=0.1, width=w, height=h,
                           stroke_color=color, stroke_width=2.5,
                           fill_color=color, fill_opacity=fill_op)
    box.move_to([x, y, 0])
    t = txt(label, size=size, color=INK, weight=BOLD, font=MONO)
    if t.width > w - 0.12:
        t.scale_to_fit_width(w - 0.12)
    t.move_to([x, y, 0])
    return VGroup(box, t)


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


class ContextKVCacheVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()
        self.seg_window()
        self.seg_sliding()
        self.seg_naive()
        self.seg_quadratic()
        self.seg_cache()
        self.seg_formula()
        self.seg_example()
        self.seg_traps()
        self.seg_recap()

    # -- 01 hook -------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "LLM & GENAI INTERVIEW 40   •   FOUNDATIONS", "5.",
            "Context Windows & the KV Cache",
            "Why do long chats get slow, pricey — and forgetful?")
        cards = []
        specs = [(-4.15, "SLOWER", "each reply\ntakes longer", ORANGE),
                 (0.0, "PRICIER", "every token\ncosts more", YELLOW),
                 (4.15, "FORGETFUL", "the start of the\nchat vanishes", RED)]
        for x, big, small, color in specs:
            card = panel(3.7, 2.15).move_to([x, -0.8, 0])
            b = txt(big, size=36, color=color, weight=BOLD).move_to([x, -0.32, 0])
            s = txt(small, size=24, color=MUTED).move_to([x, -1.22, 0])
            cards.append(VGroup(card, b, s))
        self.say("A long chat gets slower, pricier, and forgetful…")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards],
                              lag_ratio=0.25, run_time=1.3))
        self.wait(2.6)
        self.say("Two ideas explain it: the context window + KV cache.")
        self.end_seg()
        self.clear(badge, title_row, hook, *cards)

    # -- 02 what the window is ----------------------------------------------
    def seg_window(self):
        self.begin_seg(2)
        head = header("THE CONTEXT WINDOW", "Everything the model can attend to")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("The context window: every token it can attend to at once.")
        # window frame
        frame = RoundedRectangle(corner_radius=0.2, width=11.6, height=2.5,
                                 stroke_color=BLUE, stroke_width=4,
                                 fill_color=BLUE, fill_opacity=0.05)
        frame.move_to([0, 0.15, 0])
        flab = txt("CONTEXT WINDOW", size=23, color=BLUE, weight=BOLD, font=MONO)
        flab.move_to([-4.15, 1.62, 0])
        self.play(Create(frame), FadeIn(flab), run_time=0.8)
        groups = [("your prompt", BLUE, ["You", "are", "a", "tutor"]),
                  ("chat history", ORANGE, ["Hi!", "…", "thanks"]),
                  ("generated so far", GREEN, ["Sure", "—", "first"])]
        x = -5.05
        all_toks, labels = [], []
        caps = ["Your prompt…", "…the whole chat history…",
                "…and everything generated so far."]
        for gi, (lab, color, words) in enumerate(groups):
            toks = []
            for w in words:
                toks.append(token(x, 0.35, w, color))
                x += 1.02
            x += 0.35
            g = VGroup(*toks)
            lt = txt(lab, size=23, color=color, weight=BOLD)
            lt.move_to([g.get_center()[0], -0.55, 0])
            self.say(caps[gi])
            self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.15) for t in toks],
                                  lag_ratio=0.15, run_time=0.9), FadeIn(lt))
            all_toks += toks
            labels.append(lt)
        self.wait(1.4)
        ghost = token(0, -1.85, "outside the window = invisible to the model",
                      MUTED, w=7.6, h=0.62, size=24, fill_op=0.06)
        self.play(FadeIn(ghost, shift=UP * 0.12), run_time=0.6)
        self.say("Nothing outside the window exists for the model.")
        self.end_seg()
        self.clear(head, frame, flab, *all_toks, *labels, ghost)

    # -- 03 sliding / truncation ---------------------------------------------
    def seg_sliding(self):
        self.begin_seg(3)
        head = header("WHEN IT FILLS UP", "The window slides — early tokens drop")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("But the window has a fixed size. When it fills…")
        n = 12
        xs = [-5.5 + i * 1.0 for i in range(n)]
        toks = [token(xs[i], 0.55, f"t{i+1}", BLUE)
                for i in range(n)]
        # dim the not-yet-in-window ones
        for t in toks[8:]:
            t.set_opacity(0.35)
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in toks],
                              lag_ratio=0.06, run_time=1.1))
        win = RoundedRectangle(corner_radius=0.16, width=8.15, height=1.35,
                               stroke_color=YELLOW, stroke_width=4,
                               fill_color=YELLOW, fill_opacity=0.05)
        win.move_to([(xs[0] + xs[7]) / 2, 0.55, 0])
        wlab = txt("window: 8 tokens", size=24, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([win.get_center()[0], 1.62, 0])
        self.play(Create(win), FadeIn(wlab), run_time=0.7)
        self.say("…something has to go.")
        dropped = []
        for step in range(4):
            new_center_x = (xs[step + 1] + xs[step + 8]) / 2
            drop = toks[step]
            x_mark = txt("✗", size=34, color=RED, weight=BOLD)
            x_mark.move_to([xs[step], 0.55, 0])
            self.play(
                win.animate.move_to([new_center_x, 0.55, 0]),
                wlab.animate.move_to([new_center_x, 1.62, 0]),
                drop.animate.shift(DOWN * 1.25).set_opacity(0.25),
                toks[step + 8].animate.set_opacity(1.0),
                FadeIn(x_mark, scale=0.6),
                run_time=0.85)
            dropped.append(x_mark)
            if step == 0:
                self.say("Many systems slide it forward, truncating the start.")
        self.wait(1.2)
        note = txt("the beginning literally falls out", size=29, color=RED,
                   weight=BOLD).move_to([0, -1.95, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("So the beginning of the chat is simply gone.")
        self.end_seg()
        self.clear(head, *toks, win, wlab, *dropped, note)

    # -- 04 naive recomputation ----------------------------------------------
    def seg_naive(self):
        self.begin_seg(4)
        head = header("GENERATION, NAIVELY", "Recompute every key and value, every step")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("To write a new token, attention needs K and V for every past token.")
        rows = []
        for step in range(4):
            y = 1.15 - step * 0.92
            lab = txt(f"step {step+1}", size=24, color=MUTED, weight=BOLD,
                      font=MONO).move_to([-5.55, y, 0])
            toks = []
            for i in range(step + 1):
                is_new = i == step
                toks.append(token(-4.15 + i * 1.25, y,
                                  f"K{i+1},V{i+1}",
                                  GREEN if is_new else ORANGE, w=1.12, h=0.6,
                                  size=20))
            note = txt("new" if step == 0 else "recomputed!",
                       size=23, color=GREEN if step == 0 else ORANGE,
                       weight=BOLD)
            note.move_to([-4.15 + (step + 1) * 1.25 + 0.55, y, 0])
            g = VGroup(lab, *toks, note)
            rows.append(g)
            self.play(FadeIn(g, shift=LEFT * 0.15), run_time=0.75)
            if step == 1:
                self.say("Naively, you recompute all of them at every step.")
        self.wait(2.2)
        legend = VGroup(
            token(-3.85, -2.35, "K,V", GREEN, w=0.95, h=0.55, size=20),
            txt("computed once", size=23, color=MUTED).move_to([-1.55, -2.35, 0]),
            token(0.6, -2.35, "K,V", ORANGE, w=0.95, h=0.55, size=20),
            txt("wasted recomputation", size=23, color=ORANGE)
            .move_to([2.85, -2.35, 0]),
        )
        self.play(FadeIn(legend), run_time=0.6)
        self.say("Orange work is thrown away and redone. Again and again.")
        self.end_seg()
        self.clear(head, *rows, legend)

    # -- 05 O(n^2) ------------------------------------------------------------
    def seg_quadratic(self):
        self.begin_seg(5)
        head = header("THE COST", "Total work grows like n²")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Step one: one token of work. Step two: two. Step three: three…")
        base_y = -2.05
        bars = []
        for i in range(8):
            h = 0.34 * (i + 1)
            bar = Rectangle(width=0.78, height=h, stroke_width=0,
                            fill_color=ORANGE if i >= 5 else BLUE,
                            fill_opacity=0.9)
            bar.move_to([-5.3 + i * 1.12, base_y + h / 2, 0])
            num = txt(str(i + 1), size=22, color=MUTED, font=MONO)
            num.move_to([-5.3 + i * 1.12, base_y - 0.32, 0])
            bars.append(VGroup(bar, num))
        axis = Line([-5.95, base_y, 0], [3.1, base_y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        self.play(Create(axis), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars],
                              lag_ratio=0.16, run_time=1.7))
        curve = curve_obj([[-5.3 + i * 1.12,
                            base_y + 0.34 * (i + 1) ** 2 / 8 + 0.1]
                           for i in range(8)], YELLOW, width=4)
        self.play(Create(curve), run_time=0.9)
        self.wait(1.4)
        formula = txt("1 + 2 + 3 + … + n  ≈  n² / 2", size=38, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([-1.55, 1.55, 0])
        self.say("Add it up: total work grows like n squared.")
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.7)
        self.wait(1.0)
        big = panel(3.6, 2.5).move_to([4.95, 0.35, 0])
        big_t = txt("n = 8,000\n→ ~32M token-\ncomputations", size=26,
                    color=RED, weight=BOLD).move_to([4.95, 0.35, 0])
        self.play(FadeIn(VGroup(big, big_t), shift=LEFT * 0.15), run_time=0.7)
        self.say("For long chats, that gets brutal fast.")
        self.end_seg()
        self.clear(head, axis, *bars, curve, formula, big, big_t)

    # -- 06 KV cache -----------------------------------------------------------
    def seg_cache(self):
        self.begin_seg(6)
        head = header("THE FIX", "Cache the past — compute only the new token")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("The KV cache stores past keys and values — every layer, every head.")
        # cache grid: 2 rows (K, V) x growing columns
        cache_panel = panel(7.5, 2.9).move_to([-1.95, 0.1, 0])
        clab = txt("KV CACHE  (per layer, per head)", size=23, color=BLUE,
                   weight=BOLD, font=MONO).move_to([-1.95, 1.78, 0])
        self.play(FadeIn(cache_panel), FadeIn(clab), run_time=0.7)
        cols = []
        col_x0 = -5.15
        for i in range(6):
            x = col_x0 + i * 1.18
            k = token(x, 0.62, f"K{i+1}", BLUE, w=1.02, h=0.58, size=20)
            v = token(x, -0.18, f"V{i+1}", ORANGE, w=1.02, h=0.58, size=20)
            cols.append(VGroup(k, v))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cols[:4]],
                              lag_ratio=0.2, run_time=1.2))
        self.say("Past K and V sit in memory, ready to attend over.")
        # new token arrives, computed once, appended (twice)
        for j, idx in enumerate([4, 5]):
            new_tok = token(4.35, 0.85, f"t{idx+1}", GREEN, w=1.05, h=0.66)
            new_lab = txt("new token:\ncompute K,V once", size=23, color=GREEN,
                          weight=BOLD).move_to([4.35, 1.72, 0])
            arrow = Arrow([3.65, 0.45, 0], [2.05, 0.45, 0], color=GREEN,
                          stroke_width=5, buff=0.05)
            self.play(FadeIn(new_tok, shift=DOWN * 0.15), FadeIn(new_lab),
                      run_time=0.6)
            self.play(Create(arrow), run_time=0.5)
            self.play(FadeIn(cols[idx], shift=RIGHT * 0.3),
                      FadeOut(new_tok), FadeOut(arrow), FadeOut(new_lab),
                      run_time=0.7)
            if j == 0:
                self.say("Compute only the newest token, then append it.")
        self.wait(1.2)
        note = txt("per step: O(n) attention, no recomputation", size=28,
                   color=GREEN, weight=BOLD, font=MONO).move_to([0, -1.95, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Each step now costs attention over n — not recomputing n.")
        self.end_seg()
        self.clear(head, cache_panel, clab, *cols, note)

    # -- 07 memory formula ------------------------------------------------------
    def seg_formula(self):
        self.begin_seg(7)
        head = header("THE PRICE", "Cache memory, in one formula")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("But storage is not free. Cache size equals…")
        terms = [
            ("2", YELLOW, "K and V"),
            ("× layers", BLUE, "every layer"),
            ("× heads", BLUE, "every head"),
            ("× head_dim", ORANGE, "numbers\nper head"),
            ("× seq_len", GREEN, "every token"),
            ("× bytes", RED, "per number"),
        ]
        row = VGroup()
        for s, c, _ in terms:
            row.add(txt(s, size=40, color=c, weight=BOLD, font=MONO))
        row.arrange(RIGHT, buff=0.34)
        if row.width > 11.4:
            row.scale_to_fit_width(11.4)
        row.move_to([0, 0.75, 0])
        caps = ["…two, for K and V…", "…times layers…", "…times heads…",
                "…times head dimension…", "…times sequence length…",
                "…times bytes per number."]
        for t, cap in zip(row, caps):
            self.play(FadeIn(t, shift=UP * 0.15), run_time=0.5)
            self.say(cap, run_time=0.35)
        subs = VGroup()
        for t, (s, c, sub) in zip(row, terms):
            st = txt(sub, size=21, color=MUTED)
            st.move_to([t.get_center()[0], -0.35, 0])
            subs.add(st)
        self.play(FadeIn(subs), run_time=0.6)
        self.wait(1.8)
        note = txt("it grows with every single token you generate", size=29,
                   color=YELLOW, weight=BOLD).move_to([0, -1.75, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("And it grows with every token you generate.")
        self.end_seg()
        self.clear(head, row, subs, note)

    # -- 08 concrete GB + batch squeeze -----------------------------------------
    def seg_example(self):
        self.begin_seg(8)
        head = header("REAL NUMBERS", "≈ 4 GB for one conversation")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Thirty-two layers, thirty-two heads, head dimension 128…")
        calc = txt("2 × 32 × 32 × 128 × 8,000 × 2 bytes", size=36, color=INK,
                   weight=BOLD, font=MONO).move_to([0, 1.35, 0])
        self.play(FadeIn(calc, shift=UP * 0.12), run_time=0.7)
        big = txt("≈ 4 GB", size=72, color=RED, weight=BOLD, font=MONO)
        big.move_to([-3.6, 0.15, 0])
        big_sub = txt("of KV cache\nper conversation", size=25, color=MUTED)
        big_sub.move_to([-3.6, -1.05, 0])
        self.wait(1.6)
        self.play(FadeIn(big, scale=0.85), FadeIn(big_sub), run_time=0.8)
        self.say("…eight thousand tokens: about four gigabytes. One chat.")
        self.wait(2.4)
        # GPU memory bar: weights + cache x8
        gpu_lab = txt("GPU memory", size=24, color=MUTED, weight=BOLD)
        gpu_lab.move_to([3.35, 0.78, 0])
        track = Rectangle(width=5.6, height=0.85, stroke_color=PANEL_EDGE,
                          stroke_width=2, fill_color="#0E1528", fill_opacity=1)
        track.move_to([3.35, 0.05, 0])
        weights = Rectangle(width=1.7, height=0.85, stroke_width=0,
                            fill_color=BLUE, fill_opacity=0.9)
        weights.move_to([3.35 - 2.8 + 0.85, 0.05, 0])
        wlab = txt("weights", size=20, color=INK, weight=BOLD)
        wlab.move_to(weights.get_center())
        self.play(FadeIn(gpu_lab), FadeIn(track), FadeIn(weights),
                  FadeIn(wlab), run_time=0.7)
        cache_bar = Rectangle(width=3.85, height=0.85, stroke_width=0,
                              fill_color=RED, fill_opacity=0.9)
        cache_bar.move_to([3.35 - 2.8 + 1.7 + 3.85 / 2, 0.05, 0])
        clab = txt("cache x8 = 32 GB", size=22, color=INK,
                   weight=BOLD)
        clab.move_to(cache_bar.get_center())
        self.say("Batch eight users and the cache alone eats 32 gigabytes…")
        self.play(FadeIn(cache_bar, shift=RIGHT * 0.2), FadeIn(clab),
                  run_time=0.9)
        self.wait(1.4)
        squeeze = txt("memory ⇄ batch size: the serving trade-off", size=27,
                      color=YELLOW, weight=BOLD).move_to([0, -2.1, 0])
        self.play(FadeIn(squeeze, shift=UP * 0.12), run_time=0.6)
        self.say("…squeezing the batch size you can serve.")
        self.end_seg()
        self.clear(head, calc, big, big_sub, gpu_lab, track, weights, wlab,
                   cache_bar, clab, squeeze)

    # -- 09 traps -----------------------------------------------------------------
    def seg_traps(self):
        self.begin_seg(9)
        head = header("WATCH OUT", "Two traps that catch candidates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Two traps.")
        cx = -3.15
        card1 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t1 = txt("TRAP 1 · cache ≠ longer window", size=26, color=RED,
                 weight=BOLD)
        if t1.width > 5.1:
            t1.scale_to_fit_width(5.1)
        t1.move_to([cx, 1.18, 0])
        rows1 = VGroup(
            txt("cache → cheaper filling", size=26, color=GREEN, weight=BOLD,
                font=MONO),
            txt("cache → bigger window  ✗", size=26, color=RED, weight=BOLD,
                font=MONO),
        ).arrange(DOWN, buff=0.5)
        if rows1.width > 5.0:
            rows1.scale_to_fit_width(5.0)
        rows1.move_to([cx, -0.3, 0])
        n1 = txt("the limit is architectural", size=24, color=MUTED)
        n1.move_to([cx, -1.95, 0])
        g1 = VGroup(card1, t1, rows1, n1)
        self.play(FadeIn(g1, shift=UP * 0.18), run_time=0.8)
        self.say("The cache doesn't extend the window — it makes filling it cheaper.")
        self.wait(2.8)
        cx = 3.15
        card2 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t2 = txt("TRAP 2 · lost in the middle", size=26, color=ORANGE,
                 weight=BOLD)
        if t2.width > 5.1:
            t2.scale_to_fit_width(5.1)
        t2.move_to([cx, 1.18, 0])
        # U-shaped recall: high at start/end, dip in middle
        us = np.linspace(0, 1, 80)
        pts = [[cx - 1.9 + 3.8 * u,
                -1.05 + 1.15 * (0.25 + 0.75 * (2 * u - 1) ** 2)] for u in us]
        recall = curve_obj(pts, ORANGE, width=5)
        ax = Line([cx - 1.9, -1.05, 0], [cx + 1.9, -1.05, 0],
                  color=PANEL_EDGE, stroke_width=3)
        labs = VGroup(
            txt("start", size=21, color=MUTED).move_to([cx - 1.75, -1.38, 0]),
            txt("middle", size=21, color=RED, weight=BOLD)
            .move_to([cx, -1.38, 0]),
            txt("end", size=21, color=MUTED).move_to([cx + 1.75, -1.38, 0]),
            txt("recall", size=21, color=MUTED).move_to([cx - 2.25, 0.35, 0]),
        )
        n2 = txt("longer context ≠ better recall", size=24, color=MUTED)
        if n2.width > 5.0:
            n2.scale_to_fit_width(5.0)
        n2.move_to([cx, -1.95, 0])
        g2 = VGroup(card2, t2, ax, labs, n2)
        self.play(FadeIn(g2, shift=UP * 0.18), run_time=0.8)
        self.play(Create(recall), run_time=1.0)
        self.wait(1.6)
        self.say("And longer context isn't better recall — the middle gets missed.")
        self.end_seg()
        self.clear(head, g1, g2, recall)

    # -- 10 recap + follow-up ------------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Window = what it sees · Cache = memory for speed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("So remember…")
        rows_spec = [
            ("CONTEXT WINDOW", "limits what the model can see", BLUE),
            ("KV CACHE", "trades memory for speed", GREEN),
        ]
        rows = []
        for i, (a, b, c) in enumerate(rows_spec):
            y = 1.05 - i * 1.15
            card = panel(11.4, 0.95).move_to([0, y, 0])
            ta = txt(a, size=25, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt("→", size=30, color=YELLOW, weight=BOLD)
            tar.move_to([-1.55, y, 0])
            tb = txt(b, size=27, weight=BOLD)
            tb.move_to([-0.95 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.7)
            self.say("The window limits what the model can see." if i == 0
                     else "The KV cache trades memory for speed.")
            self.wait(0.6)
        self.wait(1.6)
        qcard = panel(11.4, 1.35).move_to([0, -1.55, 0])
        q = txt("Follow-up: how much KV cache for a 128k context?",
                size=30, color=YELLOW, weight=BOLD).move_to([0, -1.55, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up: how much cache would 128k context need?")
        end = txt("Context Windows & the KV Cache — 5 / 40", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, rows[0], rows[1], qcard, q, end, run_time=0.9)
        self.wait(0.4)
