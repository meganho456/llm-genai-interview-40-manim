"""
LLM & GenAI Interview 40, #1: Tokenization and BPE (pilot).

Render a draft (720p) from the folder containing this file:
    manim -qm llm01_tokenization_bpe.py TokenizationVideo

Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 llm01_tokenization_bpe.py TokenizationVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is
shown as on-screen captions, so this renders anywhere Manim + FFmpeg are
installed. The voiced final muxes generic synthetic (Kokoro af_heart)
narration segments (see narration manifest) onto this render; that voice
is not any real person's voice and not a clone. Segment timings below are
the measured Kokoro segment durations plus a fixed inter-segment gap, so
picture and narration stay in sync beat by beat. Token splits and IDs on
screen are illustrative (exact splits differ by tokenizer).
"""
import os

from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, Text, Transform, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Measured Kokoro af_heart segment durations (seconds), segments 01..10.
SEG_DUR = [8.58, 9.28, 9.17, 9.60, 9.02, 9.47, 9.11, 9.28, 8.81, 9.86]
GAP = 0.75  # silence between narration segments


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


def token_box(label, color=BLUE, size=30, h=0.78, min_w=0.85, id_label=None):
    """A rounded token chip; optional small ID under the label."""
    t = txt(label, size=size, color=INK, weight=BOLD, font=MONO)
    w = max(min_w, t.width + 0.42)
    box = RoundedRectangle(corner_radius=0.14, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color="#101A30", fill_opacity=1)
    t.move_to(box.get_center() + (UP * 0.10 if id_label else 0))
    parts = [box, t]
    if id_label:
        i = txt(id_label, size=19, color=color, font=MONO)
        i.move_to(box.get_center() + DOWN * 0.24)
        parts.append(i)
    return VGroup(*parts)


def token_row(labels, colors=None, size=30, h=0.78, buff=0.18, ids=None):
    if colors is None:
        colors = [BLUE] * len(labels)
    boxes = VGroup(*[
        token_box(lab, color=c, size=size, h=h,
                  id_label=(ids[i] if ids else None))
        for i, (lab, c) in enumerate(zip(labels, colors))])
    boxes.arrange(RIGHT, buff=buff)
    return boxes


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
        """idx is 1-based. Records segment start; narration starts here."""
        self.mark(f"{idx:02d}")
        self.seg_t0 = self.time
        self.seg_idx = idx

    def end_seg(self):
        """Pad with a hold so the segment lasts SEG_DUR + GAP in total."""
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


class TokenizationVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()        # 01
        self.seg_bytes()       # 02
        self.seg_bpe()         # 03-04, one continuous corpus
        self.seg_splits()      # 05
        self.seg_cost()        # 06
        self.seg_trap()        # 07
        self.seg_code()        # 08
        self.seg_vocab()       # 09
        self.seg_recap()       # 10

    # -- 01: hook ------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "LLM & GENAI INTERVIEW 40   •   FOUNDATIONS", "1.",
            "Tokenization & BPE",
            "Why can't models count the r's in “strawberry”?")
        # Left card: the word arrives pre-chunked, r's buried in pieces.
        lx = -3.15
        lcard = panel(5.5, 2.9).move_to([lx, -0.85, 0])
        llab = txt("what the model sees", size=24, color=MUTED, weight=BOLD)
        llab.move_to([lx, 0.18, 0])
        pieces = token_row(["str", "aw", "berry"],
                           colors=[BLUE, ORANGE, GREEN], size=34, h=0.9)
        pieces.move_to([lx, -0.75, 0])
        lnote = txt("3 tokens — the r's are buried inside",
                    size=23, color=MUTED)
        if lnote.width > 5.0:
            lnote.scale_to_fit_width(5.0)
        lnote.move_to([lx, -1.78, 0])
        left = VGroup(lcard, llab, pieces, lnote)
        self.play(FadeIn(left, shift=UP * 0.2), run_time=0.8)
        self.say("“Strawberry” arrives as a few chunks, not letters.")
        self.wait(0.9)

        rx = 3.15
        rcard = panel(5.5, 2.9).move_to([rx, -0.85, 0])
        rlab = txt("what you pay for", size=24, color=MUTED, weight=BOLD)
        rlab.move_to([rx, 0.18, 0])
        big = txt("per token", size=52, color=YELLOW, weight=BOLD)
        big.move_to([rx, -0.62, 0])
        rnote = txt("not per word, not per character", size=23, color=MUTED)
        rnote.move_to([rx, -1.78, 0])
        right = VGroup(rcard, rlab, big, rnote)
        self.play(FadeIn(right, shift=UP * 0.2), run_time=0.8)
        self.say("And billing is per token — never per word.")
        self.wait(0.7)
        self.say("Models never see words. They see tokens.")
        self.end_seg()
        self.clear(badge, title_row, hook, left, right)

    # -- 02: characters -> bytes ----------------------------------------------
    def seg_bytes(self):
        self.begin_seg(2)
        head = header("THE INTUITION", "Text starts as bytes")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Under the hood, text starts as bytes.")

        rows = []
        specs = [("c", "99", BLUE), ("a", "97", BLUE), ("t", "116", BLUE),
                 ("é", "195 169", ORANGE)]
        for i, (ch, by, c) in enumerate(specs):
            x = -3.9 + i * 2.6
            ch_box = token_box(ch, color=c, size=40, h=1.0, min_w=1.15)
            ch_box.move_to([x, 0.45, 0])
            arrow = Arrow([x, -0.20, 0], [x, -0.80, 0], color=MUTED,
                          stroke_width=4, buff=0.05)
            by_box = token_box(by, color=c, size=30, h=0.85, min_w=1.15)
            by_box.move_to([x, -1.35, 0])
            rows.append(VGroup(ch_box, arrow, by_box))
        self.play(LaggedStart(*[FadeIn(r, shift=DOWN * 0.15) for r in rows],
                              lag_ratio=0.18, run_time=1.6))
        self.say("Each character becomes one or more byte values…")
        note = txt("é needs two bytes (UTF-8) — most ASCII needs one",
                   size=25, color=ORANGE, weight=BOLD)
        note.move_to([0, -2.30, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.wait(0.8)
        alphabet = panel(11.4, 0.95).move_to([0, 1.62, 0])
        alab = txt("base alphabet: 256 possible byte values — covers any text",
                   size=27, color=GREEN, weight=BOLD)
        if alab.width > 10.9:
            alab.scale_to_fit_width(10.9)
        alab.move_to([0, 1.62, 0])
        self.play(FadeIn(alphabet, shift=DOWN * 0.12), FadeIn(alab),
                  run_time=0.7)
        self.say("…from a universal alphabet of 256 symbols.")
        self.end_seg()
        self.clear(head, *rows, note, alphabet, alab)

    # -- 03-04: BPE merges on a small corpus -----------------------------------
    def _corpus_row(self, words, y, highlight=None):
        """words: list of list of token labels. highlight: label to colour."""
        groups = VGroup()
        for word in words:
            colors = [YELLOW if (highlight and lab == highlight) else BLUE
                      for lab in word]
            groups.add(token_row(word, colors=colors, size=28, h=0.72,
                                 buff=0.12))
        groups.arrange(RIGHT, buff=0.65)
        if groups.width > 7.4:
            groups.scale_to_fit_width(7.4)
        groups.move_to([-1.95, y, 0])
        return groups

    def _vocab_card(self, entries, size_label):
        cx = 4.55
        card = panel(3.7, 4.3).move_to([cx, -0.3, 0])
        title = txt("VOCABULARY", size=24, color=MUTED, weight=BOLD)
        title.move_to([cx, 1.45, 0])
        size_t = txt(size_label, size=34, color=YELLOW, weight=BOLD,
                     font=MONO)
        size_t.move_to([cx, 0.88, 0])
        parts = [card, title, size_t]
        for i, e in enumerate(entries):
            chip = token_box(e, color=GREEN, size=26, h=0.62, min_w=1.5)
            chip.move_to([cx, 0.25 - i * 0.78, 0])
            parts.append(chip)
        note = txt("+ new token\nper merge", size=21, color=MUTED)
        note.move_to([cx, -2.08, 0])
        parts.append(note)
        return VGroup(*parts)

    def seg_bpe(self):
        head = header("THE MECHANISM", "BPE: merge the most frequent pair")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        # 03: corpus of characters + pair counts
        self.begin_seg(3)
        corpus_lab = txt("training corpus (characters)", size=24,
                         color=MUTED, weight=BOLD)
        corpus_lab.move_to([-1.95, 1.72, 0])
        words = [["t", "h", "e"], ["t", "h", "e", "m"],
                 ["o", "t", "h", "e", "r"]]
        corpus = self._corpus_row(words, 0.95)
        self.play(FadeIn(corpus_lab), run_time=0.4)
        self.say("BPE learns merges from a training corpus.")
        self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.12) for g in corpus],
                              lag_ratio=0.25, run_time=1.2))

        counts = VGroup(
            txt("pair counts:", size=25, color=MUTED, weight=BOLD),
            txt("(t, h) × 3", size=29, color=YELLOW, weight=BOLD, font=MONO),
            txt("(h, e) × 3", size=29, color=MUTED, font=MONO),
            txt("(e, m) × 1", size=29, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        counts.move_to([-3.6, -0.85, 0])
        self.play(FadeIn(counts, shift=UP * 0.15), run_time=0.8)
        self.say("Count every neighbouring pair…")
        self.wait(0.7)

        vocab = self._vocab_card([], "256")
        self.play(FadeIn(vocab, shift=LEFT * 0.2), run_time=0.7)
        self.say("…starting from the 256 byte symbols.")
        self.end_seg()

        # 04: merges happen, vocabulary grows
        self.begin_seg(4)
        merged1 = self._corpus_row(
            [["th", "e"], ["th", "e", "m"], ["o", "th", "e", "r"]],
            0.95, highlight="th")
        vocab1 = self._vocab_card(["th"], "257")
        self.say("Merge the most frequent pair: t + h becomes “th”.")
        self.play(Transform(corpus, merged1), Transform(vocab, vocab1),
                  run_time=1.5)
        self.wait(0.8)

        merged2 = self._corpus_row(
            [["the"], ["the", "m"], ["o", "the", "r"]],
            0.95, highlight="the")
        vocab2 = self._vocab_card(["th", "the"], "258")
        self.say("Then “th” + e merges into “the”.")
        self.play(Transform(corpus, merged2), Transform(vocab, vocab2),
                  run_time=1.5)
        self.wait(0.6)

        merged3 = self._corpus_row(
            [["the"], ["them"], ["other"]], 0.95, highlight="them")
        vocab3 = self._vocab_card(["th", "the", "them"], "259")
        self.say("Repeat thousands of times — vocabulary keeps growing.")
        self.play(Transform(corpus, merged3), Transform(vocab, vocab3),
                  run_time=1.5)
        note = txt("real tokenizers: tens of thousands of merges",
                   size=24, color=MUTED)
        note.move_to([-1.95, -2.2, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.end_seg()
        self.clear(head, corpus_lab, corpus, counts, vocab, note)

    # -- 05: common = 1 token, rare = pieces ------------------------------------
    def seg_splits(self):
        self.begin_seg(5)
        head = header("THE RESULT", "Common words: 1 token. Rare words: pieces")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Frequent text collapses; rare text splits.")

        specs = [
            ("the", ["the"], ["id 262"], GREEN, "1 token"),
            ("tokenization", ["token", "iz", "ation"],
             ["id 5963", "id 259", "id 2065"], BLUE, "3 tokens"),
            ("strawberry", ["str", "aw", "berry"],
             ["id 496", "id 716", "id 19772"], ORANGE, "3 tokens"),
        ]
        rows = []
        for i, (word, pieces, ids, c, count) in enumerate(specs):
            y = 1.15 - i * 1.45
            w = txt(word, size=30, color=MUTED, weight=BOLD, font=MONO)
            w.move_to([-5.9 + w.width / 2, y, 0])
            arrow = Arrow([-3.15, y, 0], [-2.55, y, 0], color=MUTED,
                          stroke_width=4, buff=0.05)
            boxes = token_row(pieces, colors=[c] * len(pieces), size=30,
                              h=0.95, ids=ids)
            boxes.move_to([-2.35 + boxes.width / 2, y, 0])
            cnt = txt(count, size=26, color=c, weight=BOLD)
            cnt.move_to([5.35, y, 0])
            rows.append(VGroup(w, arrow, boxes, cnt))
        caps = ["Common word: a single token.",
                "Rarer word: familiar pieces.",
                "Each piece is an integer ID the model reads."]
        for row, cap in zip(rows, caps):
            self.play(FadeIn(row, shift=UP * 0.15), run_time=0.8)
            self.say(cap)
            self.wait(0.8)
        note = txt("splits & IDs illustrative — they differ by tokenizer",
                   size=22, color=MUTED)
        note.move_to([0, -2.55, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.end_seg()
        self.clear(head, *rows, note)

    # -- 06: numbers / code / other languages cost more -------------------------
    def seg_cost(self):
        self.begin_seg(6)
        head = header("WHY IT MATTERS", "Some text costs more tokens")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("The same meaning can cost very different tokens.")

        specs = [
            ("English prose", 10, GREEN, "“the cat sat…”"),
            ("code", 17, BLUE, "for i in range(…):"),
            ("long numbers", 21, ORANGE, "1234567890… digit chunks"),
            ("many other languages", 26, RED, "more pieces"),
        ]
        bars = []
        x0 = -2.0
        for i, (lab, n, c, example) in enumerate(specs):
            y = 1.25 - i * 1.08
            l = txt(lab, size=26, color=INK, weight=BOLD)
            l.move_to([-6.3 + l.width / 2, y, 0])
            w = 0.17 * n
            bar = Rectangle(width=w, height=0.52, stroke_width=0,
                            fill_color=c, fill_opacity=0.9)
            bar.move_to([x0 + w / 2, y, 0])
            val = txt(f"{n}", size=27, color=c, weight=BOLD, font=MONO)
            val.move_to([x0 + w + 0.45, y, 0])
            ex = txt(example, size=21, color=MUTED, font=MONO)
            if ex.width > 4.6:
                ex.scale_to_fit_width(4.6)
            ex.move_to([x0 + w + 0.95 + ex.width / 2, y, 0])
            if ex.get_right()[0] > 6.5:
                ex.shift(LEFT * (ex.get_right()[0] - 6.5))
            bars.append(VGroup(l, bar, val, ex))
        unit = txt("tokens for comparable content (illustrative)",
                   size=22, color=MUTED)
        unit.move_to([0, -2.62, 0])
        caps = ["English prose is cheap.",
                "Code and long numbers split into more pieces…",
                "…and many languages get fewer merges.",
                "More tokens: more cost, faster-filled context."]
        for bar, cap in zip(bars, caps):
            self.play(FadeIn(bar, shift=RIGHT * 0.2), run_time=0.75)
            self.say(cap)
            self.wait(0.55)
        self.play(FadeIn(unit), run_time=0.5)
        self.end_seg()
        self.clear(head, *bars, unit)

    # -- 07: trap ----------------------------------------------------------------
    def seg_trap(self):
        self.begin_seg(7)
        head = header("WATCH OUT", "Trap: a token is not a word")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Trap: a token is not a word.")

        # Left: whitespace changes the token.
        lx = -3.15
        lcard = panel(5.5, 3.9).move_to([lx, -0.35, 0])
        lt = txt("whitespace matters", size=27, color=RED, weight=BOLD)
        lt.move_to([lx, 1.18, 0])
        a = token_box("token", color=BLUE, size=30, h=0.95, id_label="id 4037")
        a.move_to([lx - 1.25, 0.15, 0])
        b = token_box("␣token", color=ORANGE, size=30, h=0.95,
                      id_label="id 11241")
        b.move_to([lx + 1.35, 0.15, 0])
        neq = txt("≠", size=40, color=YELLOW, weight=BOLD)
        neq.move_to([lx + 0.05, 0.15, 0])
        lnote = txt("a leading space = a different token",
                    size=23, color=MUTED)
        if lnote.width > 5.0:
            lnote.scale_to_fit_width(5.0)
        lnote.move_to([lx, -1.15, 0])
        lnote2 = txt("␣ marks the space", size=21, color=MUTED)
        lnote2.move_to([lx, -1.85, 0])
        left = VGroup(lcard, lt, a, b, neq, lnote, lnote2)
        self.play(FadeIn(left, shift=UP * 0.18), run_time=0.8)
        self.say("Even a leading space makes a different token.")
        self.wait(0.9)

        # Right: 4 chars ≈ 1 token rule of thumb.
        rx = 3.15
        rcard = panel(5.5, 3.9).move_to([rx, -0.35, 0])
        rt = txt("rule of thumb (English)", size=27, color=ORANGE,
                 weight=BOLD)
        rt.move_to([rx, 1.18, 0])
        big = txt("≈ 4 chars", size=46, color=YELLOW, weight=BOLD, font=MONO)
        big.move_to([rx, 0.35, 0])
        eq = txt("per token", size=30, color=INK, weight=BOLD)
        eq.move_to([rx, -0.55, 0])
        rnote = txt("100 words ≈ 130 tokens, roughly", size=23, color=MUTED)
        rnote.move_to([rx, -1.45, 0])
        right = VGroup(rcard, rt, big, eq, rnote)
        self.play(FadeIn(right, shift=UP * 0.18), run_time=0.8)
        self.say("English averages roughly four characters per token.")
        self.end_seg()
        self.clear(head, left, right)

    # -- 08: code snippet ---------------------------------------------------------
    def seg_code(self):
        self.begin_seg(8)
        head = header("IN CODE", "Encode → IDs → decode")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("In code, it is just encode and decode.")

        card = panel(8.6, 2.9).move_to([-1.55, 0.55, 0])
        lines = [
            'ids  = encode("hello world")',
            "# ids -> [15339, 1917]  (example)",
            "text = decode(ids)",
            'assert text == "hello world"',
        ]
        code = VGroup()
        for i, s in enumerate(lines):
            c = MUTED if s.startswith("#") else INK
            t = txt(s, size=29, color=c, font=MONO)
            t.move_to([-5.45 + t.width / 2, 1.45 - i * 0.62, 0])
            code.add(t)
        self.play(FadeIn(card, shift=UP * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.12) for t in code],
                              lag_ratio=0.3, run_time=1.6))
        self.say("Encoding turns text into integer IDs…")

        # Highlight the decode line (key line).
        hl = RoundedRectangle(corner_radius=0.1, width=8.2, height=0.58,
                              stroke_color=YELLOW, stroke_width=3,
                              fill_color=YELLOW, fill_opacity=0.10)
        hl.move_to([-1.55, 1.45 - 2 * 0.62, 0])
        self.play(Create(hl), run_time=0.6)
        self.say("…and decoding reverses it exactly.")

        # Round-trip visual on the right.
        rx = 4.75
        top = token_box("hello world", color=GREEN, size=26, h=0.8)
        top.move_to([rx, 1.55, 0])
        arr1 = Arrow([rx, 1.05, 0], [rx, 0.55, 0], color=MUTED,
                     stroke_width=4, buff=0.05)
        mid = token_row(["15339", "1917"], colors=[BLUE, ORANGE], size=24,
                        h=0.7, buff=0.14)
        mid.move_to([rx, 0.05, 0])
        arr2 = Arrow([rx, -0.45, 0], [rx, -0.95, 0], color=MUTED,
                     stroke_width=4, buff=0.05)
        bot = token_box("hello world", color=GREEN, size=26, h=0.8)
        bot.move_to([rx, -1.45, 0])
        rt = VGroup(top, arr1, mid, arr2, bot)
        self.play(FadeIn(rt, shift=UP * 0.15), run_time=0.9)
        note = txt("lossless round trip — pieces may look strange",
                   size=25, color=YELLOW, weight=BOLD)
        note.move_to([-1.55, -1.75, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Lossless round trip, however strange the pieces look.")
        self.end_seg()
        self.clear(head, card, code, hl, rt, note)

    # -- 09: vocabulary-size tradeoff ---------------------------------------------
    def seg_vocab(self):
        self.begin_seg(9)
        head = header("THE TRADEOFF", "Vocabulary size: shorter vs bigger")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Vocabulary size is a tradeoff.")

        # Slider track
        track = Line([-4.6, 1.35, 0], [4.6, 1.35, 0], color=PANEL_EDGE,
                     stroke_width=6)
        lab_l = txt("small vocab", size=24, color=MUTED, weight=BOLD)
        lab_l.move_to([-4.6, 1.85, 0])
        lab_r = txt("large vocab", size=24, color=MUTED, weight=BOLD)
        lab_r.move_to([4.6, 1.85, 0])
        self.play(Create(track), FadeIn(lab_l), FadeIn(lab_r), run_time=0.7)

        def state(u):
            """u in [0,1]: slider position -> dot + two bars."""
            dot = Dot([-4.6 + u * 9.2, 1.35, 0], radius=0.19, color=YELLOW)
            seq_w = 6.4 - 3.9 * u          # sequence length shrinks
            emb_w = 1.6 + 4.8 * u          # embedding table grows
            parts = [dot]
            for y, w, c, lab in [
                    (0.25, seq_w, GREEN, "sequence length"),
                    (-1.05, emb_w, ORANGE, "embedding table")]:
                l = txt(lab, size=25, color=INK, weight=BOLD)
                l.move_to([-6.3 + l.width / 2, y, 0])
                bar = Rectangle(width=w, height=0.55, stroke_width=0,
                                fill_color=c, fill_opacity=0.9)
                bar.move_to([-2.6 + w / 2, y, 0])
                parts += [l, bar]
            return VGroup(*parts)

        cur = state(0.12)
        self.play(FadeIn(cur), run_time=0.7)
        self.say("Small vocabulary: long sequences, tiny table.")
        self.wait(0.8)
        nxt = state(0.88)
        self.play(Transform(cur, nxt), run_time=1.8)
        self.say("Bigger vocabulary: shorter sequences…")
        note = txt("…but a larger embedding table, and rarer tokens "
                   "train less often", size=26, color=YELLOW, weight=BOLD)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.30, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("…with rarer tokens that train less often.")
        self.end_seg()
        self.clear(head, track, lab_l, lab_r, cur, note)

    # -- 10: recap + follow-up ------------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Models read token IDs")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("So remember:")
        rows_spec = [
            ("text → bytes → merges", "→", "token IDs the model reads", BLUE),
            ("token ≠ word", "→", "≈4 chars/token, space matters", ORANGE),
        ]
        rows = []
        for i, (a, arrow, b, c) in enumerate(rows_spec):
            y = 1.05 - i * 1.15
            card = panel(11.4, 0.95).move_to([0, y, 0])
            ta = txt(a, size=25, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt(arrow, size=30, color=YELLOW, weight=BOLD)
            tar.move_to([-0.45, y, 0])
            tb = txt(b, size=26, weight=BOLD)
            if tb.width > 5.1:
                tb.scale_to_fit_width(5.1)
            tb.move_to([0.15 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.7)
            self.say("Bytes, merged by frequency, become token IDs."
                     if i == 0 else
                     "A token is not a word — whitespace matters.")
            self.wait(0.7)

        qcard = panel(11.4, 1.35).move_to([0, -1.55, 0])
        q = txt("Follow-up: why not character-level or word-level?",
                size=30, color=YELLOW, weight=BOLD)
        q.move_to([0, -1.55, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up: why not character-level, or word-level?")
        end = txt("Tokenization & BPE — 1 / 40", size=24, color=MUTED,
                  font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, rows[0], rows[1], qcard, q, end, run_time=0.9)
        self.wait(0.4)
