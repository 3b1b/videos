from manim_imports_ext import *
from _2026.cross_entropy.entropy import bit_string_mobject
from _2026.cross_entropy.entropy import int_to_bit_string
from _2026.cross_entropy.language_models import NextTokenPredictions
from _2026.cross_entropy.language_models import qwen_predict_next_token
from _2026.arithmetic_coding.arithmetic_coding import HuffmanEncoding
from _2026.arithmetic_coding.arithmetic_coding import ShowEncodingScene
from _2026.arithmetic_coding.arithmetic_coding import StackedProbDistribution
from _2026.arithmetic_coding.arithmetic_coding import get_next_char_distribution
from _2026.arithmetic_coding.arithmetic_coding import CHAR_ALPHABET


def get_pred_comp_loops(scene):
    root = scene.file_writer.output_directory.parent.parent
    return Group(
        VideoMobject(str(root / "cross_entropy/Paul Assets/Loops/Prediction.mp4")),
        VideoMobject(str(root / "cross_entropy/Paul Assets/Loops/Comrpession.mp4")),
    )


class HutterPrizeWinners(InteractiveScene):
    def construct(self):
        # Add title
        title = Text("Hutter Prize", font_size=90)
        subtitle = Text("Compress 1GB of Wikipedia")
        subtitle.set_width(title.get_width() + 1)
        subtitle.next_to(title, DOWN).set_color(BLUE)
        title_group = VGroup(title, subtitle)
        title_group.to_edge(UP)
        self.add(title_group)

        # Show compression
        text = "Wikipedia"
        bits = VGroup(
            int_to_bit_string(8, ord(c)).set_color(color)
            for c, color in zip(text, it.cycle([GREY_C, GREY_B]))
        )
        bits.arrange(RIGHT, buff=SMALL_BUFF)
        bits.set_width(FRAME_WIDTH - 1)
        bits.next_to(title_group, DOWN, buff=0.5)
        len_tracker = ValueTracker(len(bits.family_members_with_points()))

        def get_len():
            return int(len_tracker.get_value())

        arrows = VGroup(
            Vector(0.5 * v, fill_color=RED, thickness=5)
            for v in [RIGHT, LEFT]
        )

        def update_arrows(arrows):
            arrows[0].next_to(bits, LEFT, SMALL_BUFF)
            arrows[1].next_to(bits, RIGHT, SMALL_BUFF)

        arrows.add_updater(update_arrows)

        def update_bits(bits):
            new_len = get_len()
            if new_len == 8 * len(text):
                return
            random.seed(int(new_len))
            new_bits = int_to_bit_string(new_len)
            new_bits.match_height(bits)
            new_bits.move_to(bits)
            bits.set_submobjects(new_bits)

        self.play(FadeIn(bits))
        self.play(FadeIn(arrows))
        self.play(
            len_tracker.animate.set_value(15),
            UpdateFromFunc(bits, update_bits),
            run_time=4,
            rate_func=rush_from,
        )
        self.wait()
        self.play(FadeOut(arrows), FadeOut(bits))

        # Winner grid
        winners = VGroup(map(Text, [
            "Winners",
            "V. Ivanov",
            "D. Freelan",
            "I. Marcouch & K. Orav",
            "K. Orav & B. Knoll",
            "K. Orav",
            "S. Kumar",
        ]))
        sizes = VGroup(map(Text, [
            "Size",
            "100MB",
            "108MB",
            "109MB",
            "110MB",
            "112MB",
            "114MB",
        ]))
        prizes = VGroup(map(Text, [
            "Prize",
            "€37,300",
            "€5,240",
            "€5,050",
            "€7,950",
            "€6,911",
            "€5,187",
        ]))
        row_height = 0.75
        row = VGroup(
            Rectangle(group.get_width(), 0.75)
            for group in [winners, sizes, prizes]
        )
        row.arrange(RIGHT, buff=0)
        row.set_stroke(GREY_A, 1)
        table = row.get_grid(len(winners), 1, buff=0)
        table.set_fill(BLACK, 1)
        table[0].set_stroke(WHITE, 3)
        entries = VGroup()

        for row, winner, size, prize in zip(table, winners, sizes, prizes):
            entries.add(VGroup())
            for box, text in zip(row, [winner, size, prize]):
                text.scale(0.8)
                text.move_to(box)
                entries[-1].add(text)

        filled_table = VGroup(table, entries)
        filled_table.set_width(FRAME_WIDTH / 2 - 1)
        filled_table.next_to(title_group, DOWN, buff=1.5).to_edge(RIGHT)
        self.add(table, entries[0])
        for entry in entries[:0:-1]:
            self.play(FadeIn(entry, shift=1e-1 * UP, lag_ratio=5e-2))
        self.wait()
        self.play(filled_table.animate.scale(0.8, about_edge=UR))
        self.wait()

        # Highlight
        rects = VGroup(SurroundingRectangle(entry, buff=0.05) for entry in entries[1:])
        rects.set_stroke(YELLOW, 2)
        for rect in rects:
            rect.match_width(rects, stretch=True)
            rect.match_x(rects, LEFT)
        self.play(LaggedStartMap(ShowCreation, rects))
        self.wait()


class CompressedMessage(InteractiveScene):
    def construct(self):
        # Show ascii encoding
        message = Text("message", font_size=72)
        message.move_to(2 * UP)
        bits = VGroup(
            int_to_bit_string(8, ord(c)).set_color(color)
            for c, color in zip(message.get_text(), it.cycle([GREY_C, GREY_B]))
        )
        bits.arrange(RIGHT, buff=SMALL_BUFF)
        bits.set_width(FRAME_WIDTH - 1)
        bits.next_to(message, DOWN, buff=1.5)

        message.save_state()
        for letter, byte in zip(message, bits):
            letter.next_to(byte, UP, SMALL_BUFF)

        self.play(
            ShowIncreasingSubsets(message),
            ShowIncreasingSubsets(bits),
            run_time=1,
            rate_func=linear,
        )
        self.wait()

        # Compress down
        arrows = VGroup(
            Vector(0.5 * v, fill_color=RED, thickness=5)
            for v in [RIGHT, LEFT]
        )
        len_tracker = ValueTracker(len(bits.family_members_with_points()))

        def get_len():
            return int(len_tracker.get_value())

        compressed_expr = Text("compressed(message)", font_size=72)
        compressed_expr["compressed"].set_fill(TEAL)
        compressed_expr.next_to(bits, UP, buff=1.5)
        equals = Tex(R"=", font_size=72).rotate(90 * DEG)
        equals.move_to(midpoint(bits.get_top(), compressed_expr.get_bottom()))

        def update_arrows(arrows):
            arrows[0].next_to(bits, LEFT, SMALL_BUFF)
            arrows[1].next_to(bits, RIGHT, SMALL_BUFF)

        arrows.add_updater(update_arrows)

        def update_bits(bits):
            new_len = get_len()
            if new_len == 8 * len(message.get_text()):
                return
            random.seed(int(new_len))
            new_bits = int_to_bit_string(new_len)
            new_bits.match_height(bits)
            new_bits.move_to(bits)
            bits.set_submobjects(new_bits)

        brace = always_redraw(lambda: Brace(bits, DOWN))
        brace_label = always_redraw(lambda: brace.get_text(f"{get_len()} bits").set_color(YELLOW))

        fade_rect = BackgroundRectangle(VGroup(brace, brace_label), buff=SMALL_BUFF)
        fade_rect.set_fill(BLACK, 1)

        self.add(brace, brace_label)
        self.play(
            LaggedStart(
                ReplacementTransform(message, compressed_expr["message"][0]),
                VFadeIn(compressed_expr["compressed"][0]),
                FadeIn(compressed_expr["("][0]),
                FadeIn(compressed_expr[")"][0]),
                Write(equals),
                time_span=(0, 1),
            ),
            VFadeIn(arrows),
            UpdateFromFunc(bits, update_bits),
            FadeOut(fade_rect, time_span=(1, 2)),
            len_tracker.animate(run_time=3).set_value(20),
        )
        self.play(FadeOut(arrows))
        self.wait()

        # Show the length
        frame = self.frame
        len_func = Text("len()", font_size=72).set_color(YELLOW)
        len_func.move_to(compressed_expr).to_edge(LEFT)
        compressed_expr.target = compressed_expr.generate_target()
        compressed_expr.target.next_to(len_func["("], RIGHT, SMALL_BUFF)
        len_func[")"][0].next_to(compressed_expr.target, RIGHT, SMALL_BUFF)
        len_func.refresh_bounding_box()

        info_expr = Tex(R"-\log_2\left(P(\text{message})\right)", font_size=72)
        approx = Tex(R"\approx", font_size=72)
        approx.next_to(len_func, RIGHT)
        info_expr.next_to(approx, RIGHT)

        bits_group = VGroup(equals, brace_label, brace, bits)
        bits_group.clear_updaters()
        bits_group.target = bits_group.generate_target()
        bits_group.target[2].rotate(PI)
        bits_group.target.arrange(DOWN, SMALL_BUFF)
        bits_group.target.next_to(len_func, DOWN, MED_SMALL_BUFF)

        self.play(
            LaggedStart(
                MoveToTarget(compressed_expr),
                Write(len_func),
                MoveToTarget(bits_group, path_arc=30 * DEG),
                frame.animate.set_height(10, about_edge=UP).match_x(VGroup(info_expr, len_func)),
                lag_ratio=0.1
            ),
            AnimationGroup(
                Write(approx),
                FadeIn(info_expr[R"-\log_2\left(P("]),
                FadeIn(info_expr[R")\right)"]),
                time_span=(0.5, 1.5)
            ),
            FadeTransform(
                compressed_expr["message"][0].copy(),
                info_expr[R"\text{message}"][0],
                path_arc=30 * DEG,
                run_time=1.5,
            )
        )
        self.wait()

        # Graph information
        info_rect = SurroundingRectangle(info_expr)
        info_rect.set_stroke(BLUE, 2)
        info_word = Text("Information", font_size=60)
        info_word.set_color(BLUE)
        info_word.next_to(info_rect, DOWN, MED_SMALL_BUFF)

        comp_group = VGroup(len_func, compressed_expr, approx)
        comp_group.save_state()

        axes = Axes((0, 1, 1 / 16), (0, 10), width=15, height=8)
        axes.shift(info_expr.get_corner(UL) + 0.5 * LEFT - axes.y_axis.get_top())
        h_lines = VGroup(
            Line(axes.c2p(0, y), axes.c2p(1, y)).set_stroke(GREY, 1, 0.5)
            for y in range(1, 10)
        )
        axes.add(h_lines)
        bit_labels = VGroup(
            Text(f"{n} bits" if n > 1 else f"{n} bit").next_to(h_lines[n - 1], LEFT, MED_SMALL_BUFF)
            for n in range(10)
        )
        bit_labels.set_color(GREY)

        graph = axes.get_graph(lambda x: -math.log2(x), x_range=(1e-3, 1, 1e-2))
        graph.set_stroke(BLUE, 3)

        x_tracker = ValueTracker(0.5)
        get_x = x_tracker.get_value
        x_tip = ArrowTip(angle=90 * DEG)
        x_tip.set_color(TEAL)
        x_tip.add_updater(lambda m: m.move_to(axes.x_axis.n2p(get_x()), UP))
        x_label = Tex(R"P = 1 / 2")
        x_label.make_number_changeable("2").f_always.set_value(lambda: 1 / get_x())
        x_label.always.next_to(x_tip, DOWN, SMALL_BUFF)

        v_line = Line().set_stroke(TEAL, 1)
        h_line = Line().set_stroke(TEAL, 1)
        v_line.add_updater(lambda m: m.put_start_and_end_on(
            axes.c2p(get_x(), 0),
            axes.i2gp(get_x(), graph),
        ))
        h_line.add_updater(lambda m: m.put_start_and_end_on(
            axes.i2gp(get_x(), graph),
            axes.c2p(0, graph.underlying_function(get_x())),
        ))
        graph_dot = GlowDot(color=BLUE)
        graph_dot.add_updater(lambda m: m.move_to(axes.i2gp(get_x(), graph)))

        alt_def = Tex(R"= \log_{1/2}\left(P(\text{message})\right)", font_size=72)
        alt_def.next_to(info_expr, RIGHT, buff=0.2)

        self.play(ShowCreation(info_rect))
        self.play(
            frame.animate.reorient(0, 0, 0, (9.68, -2.34, 0.00), 10.80),
            Write(axes, lag_ratio=1e-2, time_span=(0.5, 2)),
            comp_group.animate.fade(0.5).scale(0.5).to_corner(UL),
            FadeOut(bits_group, scale=0.5, shift=LEFT),
            ShowCreation(graph, time_span=(1, 2)),
            VFadeIn(x_tip),
            VFadeIn(x_label),
            FadeOut(info_rect),
            FadeIn(info_word, 0.25 * DOWN),
            run_time=2
        )
        self.play(
            ShowCreation(h_line, suspend_mobject_updating=True),
            ShowCreation(v_line, suspend_mobject_updating=True),
            FadeIn(graph_dot),
            FadeIn(bit_labels[1]),
        )
        self.wait()
        self.play(TransformMatchingTex(info_expr.copy(), alt_def, path_arc=20 * DEG))
        self.wait()
        line_ghosts = VGroup()
        self.add(line_ghosts)
        max_bits_shown = 8
        for n in range(1, max_bits_shown):
            line_ghosts.add(VGroup(v_line, h_line).copy().clear_updaters())
            self.play(
                x_tracker.animate.set_value(get_x() / 2),
                FadeOut(bit_labels[n]),
                FadeIn(bit_labels[n + 1]),
            )
            self.wait()

        # Example equation
        example = VGroup(
            Tex(
                R"P = \left(\frac{1}{2}\right)^{k}",
                t2c={"k": BLUE, "p": TEAL}
            ),
            Tex(R"\Leftrightarrow").rotate(90 * DEG),
            TexText("$k$ bits of information", t2c={"k": BLUE})
        )
        example.arrange(DOWN)
        example.scale(1.5)
        example.move_to(graph, RIGHT)
        x_label.suspend_updating()

        self.play(LaggedStart(
            TransformFromCopy(x_label[-3:], example[0][R"\frac{1}{2}"][0]),
            TransformFromCopy(bit_labels[max_bits_shown][0], example[0]["k"]),
            FadeIn(example[0][R"\left("]),
            FadeIn(example[0][R"\right)"]),
            TransformFromCopy(x_label[0], example[0]["P"]),
            TransformFromCopy(x_label[1], example[0]["="]),
        ))
        self.play(FadeIn(example[1:], lag_ratio=0.1))
        self.wait()
        x_label.resume_updating()
        self.add(x_label)

        # Bring back result
        graph_group = Group(
            axes, bit_labels[max_bits_shown], graph, graph_dot, line_ghosts,
            x_tip, x_label, h_line, v_line, example,
        )

        self.play(
            frame.animate.reorient(0, 0, 0, (1.66, -2.08, 0.00), 11.75),
            Restore(comp_group),
            FadeOut(alt_def, RIGHT),
            graph_group.animate.scale(0.5).move_to(info_expr.get_corner(DL), UL).shift(0.25 * LEFT + 0.75 * DOWN),
            run_time=2
        )
        self.wait()

        # Examples
        texts = VGroup(
            Text("“Hello”"),
            Text("“Quiescent frogs”"),
        )
        texts.scale(2)
        arrows = Vector(2 * RIGHT, thickness=8).replicate(2)
        encodings = VGroup(
            int_to_bit_string(12),
            int_to_bit_string(100).arrange_in_grid(n_cols=16),
        )
        encodings.scale(1.75)
        for text, arrow, encoding in zip(texts, arrows, encodings):
            group = VGroup(text, arrow, encoding)
            group.arrange(RIGHT, buff=MED_LARGE_BUFF)
            group.move_to(frame).shift(1.5 * DOWN)

        graph_group.clear_updaters()
        self.play(LaggedStart(
            FadeOut(graph_group),
            FadeIn(texts[0]),
            GrowArrow(arrows[0]),
            ShowIncreasingSubsets(encodings[0]),
        ))
        self.wait()
        self.play(LaggedStart(
            FadeOut(texts[0], 0.25 * UP),
            FadeIn(texts[1], 0.25 * UP),
            ReplacementTransform(*arrows),
            FadeOut(encodings[0]),
            ShowIncreasingSubsets(encodings[1]),
        ))
        self.wait()

        # Increment the probability
        encoding = encodings[1]

        p, lp, rp = p_wrapper = Tex(R"P()", font_size=144)
        for vect, paren in zip([LEFT, RIGHT], [lp, rp]):
            paren.scale(2)
            paren.match_height(encoding, stretch=True)
            paren.next_to(encoding, vect, buff=0.1)
        p.next_to(lp, LEFT)

        prob = Tex(R"\left(\frac{1}{2}\right)^{100} = ", font_size=96)
        prob.next_to(p, LEFT, LARGE_BUFF).shift(0.2 * UP)
        prob["="].scale(2, about_edge=LEFT)
        exp = prob.make_number_changeable("100")
        exp.set_value(len(encoding))
        exp.set_color(YELLOW)
        new_bits = int_to_bit_string(10)
        new_bits.match_height(encoding[0])
        for n, bit in enumerate(new_bits):
            bit.match_y(encoding[-1])
            bit.match_x(encoding[-16 + n])

        self.play(LaggedStart(
            self.frame.animate.shift(0.5 * RIGHT),
            FadeTransformPieces(info_expr.copy()[R"P"], prob),
            FadeOut(texts[1], scale=0.5, shift=DL),
            FadeOut(arrows[1], scale=0.5, shift=DL),
            FadeIn(p_wrapper),
            lag_ratio=0.2
        ))
        self.wait()
        last_new_bit = VGroup()
        last_new_bit.save_state()
        for n in range(5):
            new_bit = new_bits[n]
            new_bit.save_state()
            new_bit.set_color(YELLOW)
            new_exp = Integer(exp.get_value() + 1)
            new_exp.replace(exp)
            new_exp.match_style(exp)
            self.play(LaggedStart(
                FadeIn(new_bits[n], 0.5 * UP),
                ReplacementTransform(exp, new_exp, time_span=(0, 0.5)),
                run_time=1,
                lag_ratio=0.2,
            ))
            exp = new_exp
            last_new_bit = new_bit
            self.wait(0.5)

        # Center
        fader = VGroup(prob, p_wrapper, encoding, new_bits[:5], exp)
        prob[5].set_opacity(0)
        self.play(
            FadeOut(fader, DOWN),
            self.frame.animate.scale(0.8).move_to(2 * UP + RIGHT),
            run_time=2
        )
        self.wait()

    def old_parts(self):
        # Rearrange (old)
        kw = dict(t2c={"I": BLUE, "p": TEAL})
        eq_lines = VGroup(
            Tex(R"\left(\frac{1}{2}\right)^{I} = p", **kw),
            Tex(R"2^{-I} = p", **kw),
            Tex(R"-I = \log_2(p)", **kw),
            Tex(R"I = -\log_2(p)", **kw),
        )
        eq_lines.scale(1.5)
        eq_lines.arrange(DOWN, buff=MED_LARGE_BUFF)
        eq_lines.move_to(axes, RIGHT)
        x_label.suspend_updating()
        def_rect = SurroundingRectangle(eq_lines[-1])
        def_rect.set_stroke(TEAL, 3)

        self.play(
            TransformFromCopy(x_label[-3:], eq_lines[0][R"\frac{1}{2}"][0]),
            TransformFromCopy(bit_labels[5][0], eq_lines[0]["I"]),
            FadeIn(eq_lines[0][R"\left("]),
            FadeIn(eq_lines[0][R"\right)"]),
            TransformFromCopy(x_label[0], eq_lines[0]["p"]),
            TransformFromCopy(x_label[1], eq_lines[0]["="]),
        )
        self.wait()
        kw = dict(run_time=1, path_arc=20 * DEG)
        for n in range(3):
            self.play(TransformMatchingTex(eq_lines[n].copy(), eq_lines[n + 1], **kw))
            self.wait(0.5)
        self.wait()
        self.play(ShowCreation(def_rect))

        # More and less likely
        brace.add_updater(lambda m: m.become(Brace(bits, UP)))
        brace_label.add_updater(lambda m: m.become(
            brace.get_text(f"{get_len()} bits", buff=MED_SMALL_BUFF).set_color(YELLOW)
        ))
        likely_words = VGroup(
            Text("More likely", font_size=96),
            Text("Less likely", font_size=96),
        )
        likely_words.next_to(new_x_axis, DOWN, buff=0.75)
        likely_words[1].align_to(new_x_axis, LEFT)

        self.play(
            len_tracker.animate.set_value(8),
            UpdateFromFunc(bits, update_bits),
            FadeIn(likely_words[0], 3 * RIGHT),
            x_tracker.animate.set_value(0.5),
            run_time=2
        )
        self.wait()
        self.play(
            len_tracker.animate.set_value(36),
            UpdateFromFunc(bits, update_bits),
            FadeTransform(likely_words[0], likely_words[1]),
            x_tracker.animate.set_value(0.01),
            run_time=2
        )
        self.wait()


class AddTwoSizes(InteractiveScene):
    def construct(self):
        # Terms
        rects = VGroup(
            Rectangle(1.7, 1).move_to((0.05, 0.7, 0)).set_stroke(YELLOW, 3),
            Rectangle(3.2, 3).move_to((2.65, -0.2, 0)).set_stroke(TEAL, 3),
        )
        rects[1].apply_matrix([[1, 0.1], [0, 1]])
        sum_terms = VGroup(
            Text("|compressed message|").set_color(YELLOW),
            Text("+"),
            Text("|decoder program|").set_color(TEAL),
        )
        sum_terms.set_fill(border_width=1)
        sum_terms.arrange(RIGHT).next_to(rects, UP, MED_LARGE_BUFF)

        sum_terms[0].save_state()
        sum_terms[0].next_to(rects[0], UP, MED_LARGE_BUFF)

        self.play(
            ShowCreation(rects[0]),
            Write(sum_terms[0]),
            run_time=1
        )
        self.wait()
        self.play(
            Restore(sum_terms[0]),
            Write(sum_terms[1:]),
            ShowCreation(rects[1])
        )
        self.wait()


class RandyLookingAtMachine(InteractiveScene):
    def construct(self):
        # Randy
        randy = Randolph().set_height(4).to_edge(LEFT, buff=2.0)
        self.play(randy.change("pondering", look_at=DOWN))
        self.play(Blink(randy))
        self.wait()
        self.play(randy.change("confused", look_at=DOWN))
        self.play(Blink(randy))
        self.wait()


class TextInPredOutOverlay(NextTokenPredictions):
    def construct(self):
        # Test
        phrase_text = "Mathematics is\nthe study of"
        phrase = Text(phrase_text)
        phrase.to_edge(LEFT)
        next_tokens, probs = qwen_predict_next_token(phrase_text.replace("\n", " "), n_shown=10)
        pred_mob = self.get_prediction_distribution(next_tokens, probs, font_size=30)
        pred_mob.to_edge(RIGHT)

        phrase.target = phrase.generate_target()
        for piece in phrase.target:
            piece.move_to(phrase.get_right() + RIGHT)
            piece.set_opacity(0)
        pre_pred = pred_mob.copy()
        for part in pre_pred:
            part.scale(0).move_to(pred_mob.get_left() + 0.2 * LEFT)

        phrase_ghost = phrase.copy()
        phrase_ghost.set_opacity(0.5)
        self.play(Write(phrase))
        self.add(phrase_ghost)
        self.play(MoveToTarget(phrase, lag_ratio=0.1))
        self.wait()
        self.play(ReplacementTransform(pre_pred, pred_mob, lag_ratio=0.002))
        self.wait()


class SimpleSquareIndicator(InteractiveScene):
    def construct(self):
        # Test
        square = Square(side_length=0.75).set_stroke(YELLOW, 4)
        arrow = Arrow(square.get_top() + UP + 2 * RIGHT, square.get_top(), thickness=6, fill_color=YELLOW, path_arc=90 * DEG, buff=0.1)
        self.play(
            ShowCreation(square),
            Write(arrow),
        )
        self.wait()


class SimpleTextExample(InteractiveScene):
    def construct(self):
        # Test
        text = Text("....[text]....", font_size=120, t2s={"[text]": ITALIC})
        text.set_fill(GREY_B)
        self.play(Write(text))
        self.wait()


class TimelineSinceShannon(InteractiveScene):
    def construct(self):
        # Add number line
        frame = self.frame
        timeline = NumberLine(
            (1920, 2030),
            width=30,
            tick_size=0.05,
            longer_tick_multiple=2,
            big_tick_spacing=10,
        )
        timeline.add_numbers(
            range(1920, 2030, 10),
            buff=MED_SMALL_BUFF,
            font_size=36,
            group_with_commas=False
        )
        timeline.set_y(-2)

        # Zoom in to 40's
        frame.set_height(15, about_point=timeline.get_center())
        self.add(timeline)
        self.play(
            frame.animate.center().set_height(8).match_x(timeline.n2p(1960)),
            run_time=2
        )
        self.wait()

        # Show characters
        frame.set_y(1.0)
        root = self.file_writer.get_output_file_rootname().parent.parent
        shannon = VideoMobject(Path(
            root.parent,
            'cross_entropy/Mitchell Animations/Renders/Misc Assets/ShannonLoopv01-MZ.mp4'
        ))
        elias = VideoMobject(Path(
            root, "Mitchell Animations/CollagePuppets/ArithmeticCodingPuppet-PeterElias.mp4",
        ))
        riss_pasc = VideoMobject(Path(
            root, "Mitchell Animations/CollagePuppets/RissanenPasco-Color.mp4",
        ))
        duda = VideoMobject(Path(
            root, "Mitchell Animations/CollagePuppets/JarekDuda-Color.mp4",
        ))
        for video, year in [(shannon, 1948), (elias, 1960), (riss_pasc, 1976), (duda, 2013)]:
            video.set_height(4)
            video.set_z_index(-1)
            video.next_to(timeline.n2p(year), UP, buff=0)
            video.play_from(0)
        riss_pasc.shift(0.25 * DOWN)
        elias.shift(0.25 * DOWN)
        duda.shift(0.25 * DOWN)
        elias.set_clip_plane(RIGHT, -elias.get_x() + 2)

        names = VGroup(
            Text("Peter Elias"),
            Text("Jorma\nRissanen"),
            Text("Richard\nPasco"),
            Text("Jarek\nDuda"),
        )
        point = riss_pasc.get_top() + DOWN
        names[0].next_to(elias.get_top(), UP, SMALL_BUFF)
        names[1].next_to(point, LEFT, buff=1.25)
        names[2].next_to(point, RIGHT, buff=1.25)
        names[3].next_to(duda.get_center(), LEFT, buff=1.25)

        self.add(shannon, elias)
        frame.match_x(timeline.n2p(2000))
        frame.set_height(10).set_y(2)
        self.play(
            frame.animate(run_time=2).match_x(elias),
            FadeIn(elias, scale=2, shift=UP, time_span=(2, 3)),
        )
        self.play(Write(names[0]), run_time=1)
        self.wait(3)
        self.add(riss_pasc)
        riss_pasc.play_from(0)
        self.play(LaggedStart(
            frame.animate.match_x(riss_pasc),
            FadeOut(names[0]),
            Write(names[1]),
            Write(names[2]),
            lag_ratio=0.5
        ))
        self.wait(3)
        self.play(
            frame.animate.set_height(15, about_edge=DOWN),
            run_time=2
        )
        self.wait(7)
        self.play(FadeOut(names[1:3]))

        # Show Jarek
        duda.play_from(0)
        self.play(
            frame.animate.shift(RIGHT),
            FadeIn(duda, UP),
            Write(names[3]),
        )
        self.wait(8)


class LargeBrace(InteractiveScene):
    def construct(self):
        brace = Brace(Line(4 * LEFT, 4 * RIGHT), UP)
        self.play(GrowFromCenter(brace))
        self.wait()


class SameWordDifferentContext(HuffmanEncoding):
    text = "snippet"
    text_font_size = 72
    bit_font_size = 48

    def construct(self):
        super().construct()

        # Put in place
        text = self.text_display
        bits = self.bits_display
        arrow = self.text_to_bits_arrow

        context = Text(
            f"“...[context]...{self.text}”",
            t2s={"[context]": ITALIC},
            t2c={"...[context]...": GREY_B},
            font_size=self.text_font_size
        )

        encoded_group = VGroup(text, bits)
        encoded_group.generate_target()
        encoded_group.target[1].match_width(text)
        encoded_group.target.arrange(DOWN, SMALL_BUFF)
        encoded_group.target.shift(context[self.text].get_center() - encoded_group.target[0].get_center())

        self.play(
            MoveToTarget(encoded_group),
            FadeOut(self.codeword_group, LEFT, lag_ratio=1e-3),
            FadeOut(self.count_group, LEFT),
            arrow.animate.set_opacity(0).center(),
        )
        self.play(FadeIn(context))
        self.remove(text)
        self.wait()

        # Show two loops
        pred, comp = words = VGroup(
            Text("Predictability").set_color("#A201FF"),
            Text("Compressibility").set_color("#0FFDB7"),
        )
        pred_loop, comp_loop = loops = get_pred_comp_loops(self)
        words.scale(1.25)
        for word, loop, edge in zip(words, loops, [LEFT, RIGHT]):
            loop.set_height(3.5)
            loop.move_to(edge * FRAME_WIDTH / 4)
            loop.to_edge(UP, buff=0.25)
            loop.set_z_index(-1)
            loop.add_updater(lambda m, dt: m.set_time((m.get_time() + dt) % m.get_duration()))
            word.move_to(loop).to_edge(UP, buff=MED_SMALL_BUFF)
        top_bar = FullScreenFadeRectangle()
        top_bar.set_fill(BLACK, 1)
        top_bar.set_height(1.0, about_edge=UP, stretch=True)

        arrow = Arrow(pred, comp, buff=0, thickness=8).shift(1.75 * DOWN)

        self.add(top_bar)
        self.play(
            FadeIn(comp_loop),
            FadeIn(comp),
            VGroup(context, bits).animate.shift(1.5 * DOWN),
        )
        self.wait()
        self.play(
            FadeIn(pred_loop),
            FadeIn(pred),
            FadeIn(arrow),
        )
        self.wait(5)

        # Two phrases
        phrases = VGroup(
            Text("“Have a holly jolly Christmas”", font_size=60),
            Text("“3.14159265358Christmas”", font_size=60),
        )
        phrases.arrange(DOWN, buff=1)
        phrases.move_to(1.5 * DOWN)
        bits.clear_updaters()

        xmas = VGroup(phrase["Christmas"][0] for phrase in phrases)
        xmas[0].set_color(GREEN)
        xmas[1].set_color(RED)
        symbols = VGroup(
            Checkmark().scale(1.5).next_to(xmas[0], UP, SMALL_BUFF).set_color(GREEN),
            Text("???").scale(1.5).next_to(xmas[1], DOWN).set_color(RED),
        )

        self.remove(context)
        self.play(
            LaggedStart(*(
                TransformMatchingStrings(
                    context.copy(), phrase,
                    key_map={
                        self.text: "Christmas",
                        "...[context]...": phrase.get_text()[:-len("Christmas")]
                    },
                    run_time=1
                )
                for phrase in phrases
            )),
            FadeOut(bits),
            Group(pred_loop, pred).animate.set_x(0),
            FadeOut(Group(comp_loop, comp), RIGHT),
            FadeOut(arrow),
        )
        self.add(phrases)
        self.play(FadeIn(symbols))
        self.wait(2)

        # Context animations
        line_groups = VGroup(
            VGroup(
                Line(
                    letter.get_center(), phrase["C"].get_center(),
                    path_arc=((-1)**n) * 45 * DEG,
                ).set_stroke(random_bright_color(hue_range=(0.2, 0.4)), width=3).insert_n_curves(100)
                for n, letter in enumerate(phrase[prefix][0])
            )
            for phrase, xm, prefix in zip(phrases, xmas, ["Have a holly jolly", "3.14159265358"])
        )

        self.play(LaggedStart(
            LaggedStartMap(VShowPassingFlash, lines, time_width=1.5, lag_ratio=0.07, run_time=5)
            for lines in line_groups
        ), lag_ratio=0.5)
        self.wait(3)


class TitleCard(InteractiveScene):
    title = "Compressing with Arithmetic"

    def construct(self):
        # Bring in text, turn each character to a bit
        text = Text(self.title, font_size=90)
        bits = int_to_bit_string(len(text))
        bits.replace(text, dim_to_match=0)
        perm = list(range(len(bits)))
        random.shuffle(perm)
        text = VGroup(text[i] for i in perm)
        bits = VGroup(bits[i] for i in perm)

        self.play(FadeIn(text, shift=0.2 * UP, lag_ratio=0.02, run_time=2))
        self.play(LaggedStart(
            (FadeTransform(bit, char)
            for char, bit in zip(bits, text)),
            lag_ratio=0.05,
            group_type=Group
        ))
        self.wait(2)


class TitleCard2(TitleCard):
    title = "Analyzing the algorithm"


class TitleCard3(TitleCard):
    title = "Final Reflections"


class SpecialSymbols(InteractiveScene):
    def construct(self):
        # Test
        frame = self.frame
        squares = Square(0.5).replicate(27)
        squares.arrange(RIGHT, buff=0.1)
        squares.set_width(FRAME_WIDTH - 0.5)
        squares.set_stroke(GREEN, 2)
        squares[-1].set_stroke(YELLOW, 2)
        chars = Text("".join((chr(n) for n in range(ord('a'), ord('z') + 1))), font_size=36)
        chars.add(Text("EOM", font_size=24, font="Consolas"))
        chars.move_to(squares)
        for char, square in zip(chars, squares):
            char.match_x(square)

        eom_label = Text("End of Message")
        eom_label.set_color(YELLOW)
        eom_label.next_to(squares, UP, LARGE_BUFF)
        eom_arrow = Arrow(eom_label.get_right(), squares[-1].get_top(), path_arc=-60 * DEG, thickness=6, fill_color=YELLOW)

        frame.match_x(chars[:-1]).scale(0.95)
        self.add(chars[:-1])
        self.add(squares[:-1])
        self.wait()
        self.play(
            frame.animate.to_default_state(),
            FadeIn(squares[-1], UP),
            FadeIn(chars[-1], UP),
            FadeIn(eom_label, lag_ratio=0.1),
            GrowArrow(eom_arrow),
        )
        self.wait()


class MessageLengthHeader(ShowEncodingScene):
    text = """
        What we're looking at here feels, at
        least at first glance, like it realizes
        Shannon's dream
    """
    model_name = "nanogpt"
    two_pass = True
    max_bit_font_size = 32

    def construct(self):
        super().construct()

        # Note size of compressed message
        frame = self.frame
        text, dot, bits = self.encoding_group
        message_length = self.message_length
        bits_rect = SurroundingRectangle(VGroup(dot, bits))
        bits_rect.set_stroke(YELLOW, 2)
        len_label = Tex(R"\text{Size} \le \left\lceil -\log_2\big(P(\text{message}\big) \right\rceil")
        len_label["Size"].set_color(YELLOW)
        len_label.next_to(bits_rect, DOWN)
        to_fade = Group(*self.mobjects)
        to_fade.clear_updaters()
        to_fade.remove(bits, dot, message_length, frame)
        self.add(text, dot, bits, message_length)

        bits_copy = bits.copy()
        bits_copy.set_color(YELLOW)

        self.play(
            FadeIn(len_label, 0.5 * DOWN),
            ShowIncreasingSubsets(bits_copy, run_time=2)
        )
        self.play(
            FadeOut(bits_copy),
            ShowCreation(bits_rect),
        )
        self.wait()

        # Pull up message length
        len_bits = VGroup(*message_length[-2:].family_members_with_points())
        message_length.generate_target()
        message_length.target.scale(bits[:8].get_width() / len_bits.get_width())
        message_length.target.shift(bits[0].get_left() - message_length.target[-1].get_left() + 0.75 * UP)

        self.play(
            frame.animate.match_x(bits),
            FadeOut(to_fade, shift=0.25 * DL, lag_ratio=0.01)
        )
        self.wait()
        self.play(
            MoveToTarget(message_length),
            frame.animate.match_y(bits),
        )
        self.wait()

        # Make it a 32 bit header
        len_bits.refresh_bounding_box()
        len_bits.generate_target()
        top_bytes = VGroup(
            Text("0" * 8, font="Consolas").match_height(len_bits)
            for n in range(3)
        )
        top_bytes.add(len_bits.target)
        byte_buff = get_norm(top_bytes[0][0].get_right() - top_bytes[0][1].get_left())
        top_bytes.arrange(RIGHT, buff=byte_buff)
        top_bytes.move_to(len_bits, LEFT)
        byte_rects = VGroup(
            SurroundingRectangle(byte, buff=byte_buff / 2)
            for byte in top_bytes
        )
        byte_rects.set_stroke(PINK, 2)
        byte_rects.stretch(1.5, 1)
        header_label = Text("32 bit header")
        header_label.set_color(PINK)
        header_label.next_to(byte_rects, RIGHT)

        self.play(LaggedStart(
            MoveToTarget(len_bits),
            FadeIn(top_bytes[:3], shift=0.1 * UP, lag_ratio=0.01),
            FadeIn(header_label),
            ShowCreation(byte_rects, lag_ratio=0.5),
            lag_ratio=0.2,
        ))
        self.wait()

        # Up to 4B
        max_len = TexText(R"$\le$ 4 Billion")
        max_len.next_to(byte_rects, UP, MED_LARGE_BUFF)
        arrow = Arrow(message_length[0].get_top(), max_len.get_left(), path_arc=-60 * DEG)
        self.play(
            GrowArrow(arrow),
            FadeInFromPoint(max_len, arrow.get_start(), path_arc=-60 * DEG)
        )
        self.wait()

        # More bits
        n_chopped = 2
        rows = VGroup(
            int_to_bit_string(32).replace(bits[:32])
            for n in range(50)
        )
        rows.set_color(WHITE)
        v_buff = bits[0].get_y(DOWN) - bits[32].get_y(UP)
        rows.arrange(DOWN, buff=v_buff)
        rows.move_to(bits[-n_chopped], UL)
        new_bits = VGroup(*rows.family_members_with_points())[n_chopped:]
        self.play(
            FadeOut(arrow), FadeOut(max_len),
            len_label.animate.next_to(bits_rect.get_right(), RIGHT, LARGE_BUFF),
            bits_rect.animate(run_time=5).surround(VGroup(bits, rows)),
            ShowIncreasingSubsets(new_bits, time_span=(1, 5)),
            frame.animate(run_time=5).reorient(0, 0, 0, (5.63, -5.86, 0.00), 21.49)
        )
        self.wait()
        self.play(len_label.animate.scale(2.5, about_edge=UL))
        self.wait()


class EntropyExpression(InteractiveScene):
    def construct(self):
        expr = Tex(R"H(P) = \sum_i -p_i \log_2(p_i)")
        expr["p_i"].set_color(YELLOW)
        expr["P"].set_color(YELLOW)
        self.play(Write(expr))
        self.wait()


class ConfusedPi(InteractiveScene):
    def construct(self):
        # Test
        randy = Randolph(mode="confused", height=1.5)
        randy.to_edge(UP).shift(3 * LEFT)
        randy.look(DR)
        self.play(Blink(randy))
        self.play(randy.change("maybe"))
        self.play(Blink(randy))
        self.wait()


class CommentOnWhichP(InteractiveScene):
    def construct(self):
        expr = Tex(R"-\log_2(p)")
        # self.add(expr)

        # Highlights
        rect = SurroundingRectangle(expr, buff=SMALL_BUFF)
        rect.set_stroke(RED)
        not_words = Text("Not Shannon information!")
        not_words.set_color(RED)
        not_words.next_to(rect, UP)

        p = expr["p"]
        arrow = Arrow(
            p.get_top() + 3 * RIGHT + 0.5 * UP,
            p.get_top(),
            path_arc=90 * DEG,
            thickness=5,
            fill_color=YELLOW,
        )

        self.play(ShowCreation(rect))
        self.wait()
        self.play(FadeIn(not_words, 0.25 * UP))
        self.wait()
        self.play(
            FadeTransformPieces(not_words, p),
            rect.animate.surround(p, buff=0.1).set_color(YELLOW),
        )
        self.play(FadeIn(arrow))
        self.wait()


class TwoFramingsTimed(InteractiveScene):
    def construct(self):
        # Title
        title = Text("Two ways to frame pretraining", font_size=72)
        title.to_edge(UP, buff=MED_SMALL_BUFF)
        self.add(title)

        # Loops
        h_line = Line(LEFT, RIGHT).set_width(FRAME_WIDTH)
        h_line.next_to(title, DOWN)
        v_line = Line(UP, DOWN).set_height(FRAME_HEIGHT)
        v_line.move_to(h_line, UP)

        pred_loop, comp_loop = loops = get_pred_comp_loops(self)
        loops.set_height(2.5)
        pred_loop.set_x(-FRAME_WIDTH / 4)
        comp_loop.set_x(FRAME_WIDTH / 4)
        loops.move_to(h_line, UP).shift(0.4 * UP)
        bar = FullScreenFadeRectangle().set_fill(BLACK, 1)
        bar.next_to(h_line, UP, buff=-0.2)
        for loop in loops:
            loop.add_updater(lambda m, dt: m.set_time((m.get_time() + dt) % m.get_duration()))

        loops.set_z_index(-2)
        bar.set_z_index(-1)

        kw = dict(path_arc=40 * DEG, thickness=5, buff=1.3)
        double_arrow = VGroup(
            Arrow(pred_loop.get_center(), comp_loop.get_center(), **kw),
            Arrow(comp_loop.get_center(), pred_loop.get_center(), **kw),
        )
        double_arrow.set_fill((PURPLE, TEAL), gradient_direction=RIGHT)
        double_arrow.set_y(1.8)

        self.play(LaggedStart(
            Write(title),
            Write(VGroup(v_line, h_line)),
            lag_ratio=0.25,
            run_time=3
        ))
        self.wait()
        self.add(title, bar)

        # Goals and measures
        goals = VGroup(
            Text("Goal: Next token prediction"),
            Text("Goal: Optimal text compression"),
        )
        measures = VGroup(
            Text("Measure: Cross-entropy loss"),
            Text("Measure: Compression size"),
        )
        for goal, measure, loop in zip(goals, measures, loops):
            goal["Goal:"].set_color(YELLOW)
            measure["Measure:"].set_color(YELLOW)
            goal.next_to(loop, DOWN, buff=LARGE_BUFF)
            measure.next_to(goal, DOWN, aligned_edge=LEFT, buff=LARGE_BUFF)

        # Animate
        ce_underline = Underline(measures[0]["Cross-entropy"], buff=-0.025)
        ce_underline.insert_n_curves(20)
        ce_underline.set_stroke(YELLOW, (0, 5, 0))
        ce_underline.set_z_index(-1)

        randy = Randolph(height=1.5)
        randy.next_to(ce_underline, DOWN, MED_SMALL_BUFF)

        self.play(
            FadeIn(pred_loop),
            Write(goals[0]),
        )
        self.wait(2.5)
        self.play(FadeIn(measures[0], DOWN))
        self.wait(7)
        self.play(
            Write(double_arrow),
            FadeIn(comp_loop, scale=2, shift=0.5 * DOWN),
        )
        self.wait(6)
        self.play(LaggedStart(
            TransformFromCopy(goals[0]["Goal:"], goals[1]["Goal:"], path_arc=20 * DEG),
            Write(goals[1][5:]),
            lag_ratio=0.5
        ))
        self.wait(5)
        self.play(ShowCreation(ce_underline))
        self.play(
            VFadeIn(randy),
            randy.change("confused", ce_underline),
        )
        for _ in range(2):
            self.play(Blink(randy))
            self.wait()
        self.play(LaggedStart(
            TransformFromCopy(measures[0]["Measure:"], measures[1]["Measure:"], path_arc=20 * DEG),
            randy.change("tease", measures[1]).next_to(measures[1], DOWN),
            Write(measures[1][8:]),
            FadeOut(ce_underline),
            lag_ratio=0.25
        ))
        self.play(randy.animate.look_at(measures[1]))
        for n in range(4):
            self.play(Blink(randy))
            self.wait(2)


class WriteArithmeticCoding(InteractiveScene):
    def construct(self):
        title = Text("Arithmetic Coding")
        title.set_width(FRAME_WIDTH - 1)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait()


class LinkArrows(InteractiveScene):
    def construct(self):
        # Test
        arrows = Vector(DOWN, thickness=6).replicate(3).arrange(RIGHT, buff=2)
        arrows.set_color(BLUE)
        arrows.to_edge(DOWN)
        self.play(LaggedStartMap(GrowArrow, arrows, lag_ratio=0.25, run_time=1))
        self.wait()


class PredictorToCompressor(InteractiveScene):
    def construct(self):
        # Transform
        pred, comp = words = VGroup(
            Text("Predictor").set_color("#A201FF"),
            Text("Compressor").set_color("#0FFDB7"),
        )
        pred_loop, comp_loop = loops = get_pred_comp_loops(self)
        words.scale(1.5)
        for word, loop, edge in zip(words, loops, [LEFT, RIGHT]):
            loop.set_height(3)
            loop.move_to(edge * FRAME_WIDTH / 4)
            loop.to_edge(UP, buff=0.25)
            loop.set_z_index(-1)
            loop.add_updater(lambda m, dt: m.set_time((m.get_time() + dt) % m.get_duration()))
            word.move_to(loop).to_edge(UP, buff=MED_SMALL_BUFF)

        top_bar = FullScreenFadeRectangle()
        top_bar.set_fill(BLACK, 1)
        top_bar.set_height(1, about_edge=UP, stretch=True)

        arrow = Arrow(2 * LEFT, 2 * RIGHT, thickness=7).move_to(loops).shift(0.25 * DOWN)

        self.add(top_bar)
        self.play(
            FadeIn(pred, lag_ratio=0.1),
            FadeIn(pred_loop, lag_ratio=0.1),
        )
        self.wait()
        self.play(
            TransformFromCopy(pred, comp, path_arc=30 * DEG),
            GrowArrow(arrow),
            FadeIn(comp_loop),
        )
        self.wait(12)


class CompressionIsIntelligenceTitle(InteractiveScene):
    def construct(self):
        # Show title
        font_size = 90
        full_phrase = Text(
            "Compression is Intelligence",
            t2c={"Compression": TEAL, "Intelligence": YELLOW},
            font_size=font_size,
        )
        words = VGroup(full_phrase[s][0] for s in full_phrase.get_text().split(" "))
        words.space_out_submobjects(1.2)
        words.to_edge(UP)
        self.play(LaggedStart(
            (FadeIn(word, shift=0.5 * UP, scale=1.5)
            for word in words),
            lag_ratio=0.5
        ))
        self.wait()

        # Proposed definition
        comp, _is, _int = words
        quote_int = Text("Intelligence", font_size=font_size)
        quote_int.set_color(YELLOW)
        eq = Tex(R":=", font_size=font_size)
        trg_group = VGroup(quote_int, eq, comp.generate_target())
        trg_group.arrange(RIGHT, buff=MED_LARGE_BUFF)

        self.play(LaggedStart(
            MoveToTarget(comp, path_arc=45 * DEG),
            AnimationGroup(
                Transform(_int, quote_int["Intelligence"][0], path_arc=45 * DEG),
            ),
            FadeOut(_is, 0.5 * UP),
            run_time=2,
            lag_ratio=0.15
        ))
        self.play(Write(eq))
        self.wait()
        self.play(comp.animate.set_y(3))


class ThreeAspectsOfIntelligenceCircles(InteractiveScene):
    def construct(self):
        # Titles
        title = Text("Aspects of Intelligence", font_size=72)
        title.set_color(YELLOW)
        subtitle = Text("(or at least, what I think I mean when I use the word)", font_size=36)
        subtitle.set_fill(GREY_A)
        title.to_edge(UP, MED_SMALL_BUFF)
        subtitle.next_to(title, DOWN)

        # Circles
        circles = Circle(radius=1.25).set_fill(GREY_D, 1).set_stroke(WHITE, 2).replicate(3)
        circles.arrange(DOWN, buff=0.75).set_height(5)
        circles.next_to(title, DOWN, LARGE_BUFF)
        labels = VGroup(Text(f"{n}.") for n in range(1, 4))
        for label, circle in zip(labels, circles):
            label.move_to(circle)
            circle.add(label)

        self.play(
            Write(title),
            LaggedStartMap(FadeIn, circles, shift=0.5 * UP, lag_ratio=0.5, run_time=3)
        )
        self.wait()
        self.play(
            FadeIn(subtitle, lag_ratio=0.05),
            circles.animate.next_to(subtitle, DOWN, LARGE_BUFF),
        )
        self.wait()
        self.play(circles.animate(lag_ratio=0.01).to_edge(LEFT, buff=1.0))
        self.wait()

        # Highlight parts
        focal_point = 0.5 * DOWN
        root = self.file_writer.output_directory.parent / "Paul Assets"
        images = Group(
            ImageMobject(str(root / "Prediction.png")),
            ImageMobject(str(root / "FewerAssumptions.png")),
            ImageMobject(str(root / "FasterLearning.png")),
        )
        for n in range(3):
            circles[n].save_state()
            circles[n].saved_state.set_opacity(0)
            self.play(
                circles[n].animate.scale(3).move_to(focal_point).set_opacity(1),
                circles[n + 1:].animate.set_opacity(0.5),
            )

            images[n].always.match_height(circles[n]).move_to(circles[n])
            self.wait()
            self.play(
                circles[n].animate.set_opacity(0),
                FadeIn(images[n]),
            )
            self.wait()
            self.play(Restore(circles[n]))

        # Re-center
        images.clear_updaters()
        images.generate_target()
        for im in images.target:
            im.set_height(3)
        images.target.arrange(RIGHT, buff=LARGE_BUFF).move_to(0.5 * DOWN)
        self.play(MoveToTarget(images, lag_ratio=0.1))
        self.wait()


    def old(self):
        pass
        # Items
        items = VGroup(
            Text("1. Predictive ability"),
            Text("2. Fewer assumptions"),
            Text("3. Learning rate"),
        )
        items.scale(1.25)
        items.arrange(DOWN, buff=1.0, aligned_edge=LEFT)
        items.next_to(subtitle, DOWN, LARGE_BUFF).to_edge(LEFT)
        pre_items = VGroup()
        for item in items:
            rect = BackgroundRectangle(item[2:], buff=SMALL_BUFF)
            rect.set_fill(GREY_D, 1)
            item.add(rect)
            pre_items.add(VGroup(item[:2], rect))

        # Introduce items
        self.play(
            Write(title),
            LaggedStartMap(FadeIn, pre_items, shift=0.5 * DOWN, lag_ratio=0.5, run_time=3)
        )
        self.remove(pre_items)
        self.add(items)
        self.wait()
        self.play(FadeIn(subtitle, lag_ratio=0.05))
        self.wait()

        # One
        height = items[0].get_height()
        for n in range(3):
            shrinkers = [item for k, item in enumerate(items) if k != n]
            for shrinker in shrinkers:
                shrinker.generate_target()
                shrinker.target.set_height(0.6 * height, about_edge=LEFT)
                shrinker.target[:-1].set_opacity(0.25)
            self.play(
                items[n].animate.set_height(height, about_edge=LEFT).set_opacity(1),
                *map(MoveToTarget, shrinkers)
            )
            self.play(items[n][-1].animate.stretch(0, 0, about_edge=LEFT))
            items[n][-1].set_opacity(0)
            self.wait()

        self.play(LaggedStart(*(
            item.animate.set_height(height, about_edge=LEFT).set_opacity(1)
            for item in items
        )))
        self.wait()


class PredictorFromCompressor(InteractiveScene):
    def construct(self):
        # Use compared predictions sizes to estimate a probability
        pass


class CompareTwoModels(InteractiveScene):
    def construct(self):
        # Set up a basic network
        frame = self.frame

        lil_nn = self.get_neural_network([2, 4, 4, 2])
        mid_nn = self.get_neural_network([4, 6, 6, 4])
        big_nn = self.get_neural_network(
            [8, 12, 12, 12, 12, 12, 12, 12, 8],
            node_radius=0.05,
            node_buff=0.1,
            connections_exp=12,
            connections_stroke_width=3,
        )
        big_nn.layers.set_stroke(WHITE, 2)
        networks = VGroup(lil_nn, big_nn)
        networks.arrange(DOWN, buff=1.5)

        thick_big_nn = VGroup(
            big_nn.copy().fade(a).shift(3 * a * IN)
            for a in np.linspace(0, 1, 10)
        )
        thick_big_nn.rotate(10 * DEG, RIGHT).rotate(5 * DEG, LEFT)

        mid_nn_pair = mid_nn.replicate(2)
        mid_nn_pair.arrange(DOWN, buff=LARGE_BUFF)
        mid_nn.scale(2)

        self.play(Write(mid_nn))
        self.wait()
        self.play(LaggedStart(
            ReplacementTransform(mid_nn, mid_nn_pair[0]),
            TransformFromCopy(mid_nn, mid_nn_pair[1]),
        ))
        self.wait()
        self.play(ReplacementTransform(mid_nn_pair[1], big_nn))
        self.play(
            Transform(big_nn, thick_big_nn[0]),
            LaggedStartMap(FadeIn, thick_big_nn[1:]),
        )
        self.wait()
        self.play(ReplacementTransform(mid_nn_pair[0], lil_nn))

        # Plug in next to arithmetic coding animation
        screens = ScreenRectangle(height=3).round_corners(0.1).replicate(2)
        screens.set_stroke(opacity=0)
        screens.arrange(DOWN, buff=1.0)
        screens.to_edge(RIGHT, buff=2.0)

        for network, screen in zip(networks, screens):
            network.target = network.generate_target()
            network.target.rotate(-90 * DEG)
            network.target.set_max_height(screen.get_height())
            network.target.next_to(screen, LEFT, LARGE_BUFF)

        self.play(
            LaggedStartMap(MoveToTarget, networks),
            thick_big_nn[1:].animate.rotate(-90 * DEG).move_to(big_nn.target).fade(1),
            FadeIn(screens),
            run_time=2
        )
        self.remove(thick_big_nn)
        self.wait()
        self.play(*(
            VShowPassingFlash(
                network.connections.copy().set_stroke(YELLOW, 5).insert_n_curves(100),
                lag_ratio=0.5 / len(network.connections.family_members_with_points()),
            )
            for network in networks
        ), run_time=1.5)
        self.wait()

        # Show programs and payload
        frame = self.frame
        low_screen = screens[1]
        payload = VGroup(
            int_to_bit_string(32)
            for n in range(8)
        ).arrange(DOWN, SMALL_BUFF)
        payload.set_width(low_screen.get_width() - 1)
        payload.move_to(low_screen)
        top_payload = payload.copy().move_to(screens[0])

        rects = Square().match_height(low_screen).round_corners(radius=0.1).replicate(2)
        rects.set_stroke(BLUE, 3)
        encoder_rect, decoder_rect = rects
        encoder_rect.next_to(low_screen, LEFT, LARGE_BUFF)
        decoder_rect.next_to(low_screen, RIGHT, LARGE_BUFF)
        encoder_name = Text("Encoding\nprogram").next_to(encoder_rect, UP, SMALL_BUFF)
        decoder_name = Text("Decoding\nprogram").next_to(decoder_rect, UP, SMALL_BUFF)

        big_nn.target1 = big_nn.copy()
        big_nn.target1.rotate(90 * DEG)
        big_nn.target1.replace(encoder_rect).scale(0.8)
        big_nn.target2 = big_nn.target1.copy()
        big_nn.target2.move_to(decoder_rect)

        self.play(
            FadeIn(payload),
            FadeIn(top_payload),
            screens.animate.set_stroke(opacity=1)
        )
        self.play(LaggedStart(
            FadeOut(lil_nn, UP),
            FadeOut(screens[0], UP),
            FadeOut(top_payload, UP),
            frame.animate.move_to(low_screen).set_height(9),
            Transform(big_nn, big_nn.target1),
            TransformFromCopy(big_nn.copy().fade(1), big_nn.target2),
            FadeIn(encoder_rect),
            FadeIn(encoder_name),
            FadeIn(decoder_rect),
            FadeIn(decoder_name),
            lag_ratio=0.1
        ))
        self.wait()
        big_nns = VGroup(big_nn, big_nn.target2)

        # Circle second two
        package_rect = SurroundingRectangle(VGroup(low_screen, decoder_rect, decoder_name), buff=0.25)
        package_rect.stretch(1.2, 1, about_edge=UP)
        package_rect.round_corners(radius=0.5)
        package_rect.insert_n_curves(100)

        self.play(ShowCreation(package_rect))
        self.wait()

        # Emphasize payload
        self.play(LaggedStart(
            (bit.animate(rate_func=there_and_back).set_color(YELLOW)
            for row in payload for bit in row),
            lag_ratio=0.04,
            run_time=2
        ))
        self.wait()

        # Replace with a seed (For an insertion)
        seed_words = VGroup(
            Text("Seed").move_to(net, vect)
            for net, vect in zip(big_nns, [RIGHT, LEFT])
        )
        new_big_nn = big_nn.copy().next_to(payload, DOWN, buff=3.0)
        arrows = VGroup(
            Arrow(seed_words[0].get_bottom(), new_big_nn.get_left(), path_arc=90 * DEG),
            Arrow(seed_words[1].get_bottom(), new_big_nn.get_right(), path_arc=-90 * DEG),
        )
        self.play(
            Transform(big_nns[0], new_big_nn, path_arc=90 * DEG),
            Transform(big_nns[1], new_big_nn, path_arc=-90 * DEG),
            FadeIn(arrows),
            FadeIn(seed_words),
            package_rect.animate.scale(0.9, about_edge=LEFT),
            encoder_rect.animate.surround(seed_words[0], buff=0.25),
            decoder_rect.animate.surround(seed_words[1], buff=0.25),
            UpdateFromFunc(encoder_name, lambda m: m.next_to(encoder_rect, UP)),
            UpdateFromFunc(decoder_name, lambda m: m.next_to(decoder_rect, UP)),
            frame.animate.reorient(0, 0, 0, (2.12, -2, 0.00), 11),
            run_time=3
        )
        self.wait()

        # Replace with smaller model
        lil_nn.rotate(90 * DEG)
        lil_nns = lil_nn.replicate(2)
        for small, big in zip(lil_nns, big_nns):
            small.move_to(big)

        self.play(
            ReplacementTransform(big_nns, lil_nns, lag_ratio=1e-4),
            encoder_rect.animate.surround(lil_nns[0], buff=0.25),
            decoder_rect.animate.surround(lil_nns[1], buff=0.25),
            encoder_name.animate.next_to(lil_nns[0], UP, MED_LARGE_BUFF),
            decoder_name.animate.next_to(lil_nns[1], UP, MED_LARGE_BUFF),
        )
        self.wait(3)

    def get_neural_network(
        self,
        layer_sizes,
        layer_spacing=0.5,
        node_radius=0.1,
        node_buff=0.25,
        connections_exp=1.0,
        connections_stroke_width=4.0,
    ):
        layers = VGroup(
            self.get_layer(size, radius=node_radius, buff=node_buff)
            for size in layer_sizes
        )
        layers.arrange(RIGHT, buff=layer_spacing)

        connections = VGroup()
        for l1, l2 in zip(layers, layers[1:]):
            lines = VGroup()
            for n2 in l2:
                n2.connections = self.get_connections(
                    n2, l1,
                    exp=connections_exp,
                    stroke_width=connections_stroke_width
                )
                lines.add(n2.connections)
            connections.add(lines)

        result = VGroup(connections, layers)
        result.connections = connections
        result.layers = layers
        return result

    def get_layer(self, layer_size, radius=0.1, fill_opacity=0.5, stroke_width=3, buff=0.25):
        layer = VGroup(
            Circle(radius=radius)
            for n in range(layer_size)
        )
        layer.set_fill(GREY, fill_opacity)
        layer.set_stroke(WHITE, stroke_width)
        layer.arrange(DOWN, buff=buff)

        return layer

    def get_connections(self, target, sources, stroke_width=4, colors=[BLUE, RED], exp=1.0):
        target.connections = VGroup()
        for neuron in sources:
            line = Line(
                neuron.get_center(),
                target.get_center(),
                buff=neuron.get_radius(),
                stroke_width=stroke_width,
                stroke_opacity=random.random()**exp,
                stroke_color=random.choice(colors)
            )
            target.connections.add(line)
        return target.connections


class ANSPreview(InteractiveScene):
    def construct(self):
        # Test
        frame = self.frame
        font_size = 90
        word = Text("mathematics", font_size=120)
        word.move_to(2.5 * UP + 2 * LEFT)
        integers = [491, 1_136, 10_065, 343_804, 356_300, 365_212, 389_912, 400_072, 468_742, 485_808, 1_816_296]
        number_mob = Integer(0, font_size=font_size)
        number_mob.next_to(word, DOWN, aligned_edge=LEFT, buff=2.5)
        arrow = Arrow(word[0], number_mob, thickness=6)

        def get_bits():
            value = int(number_mob.get_value())
            bits = bit_string_mobject(bin(value)[2:], font_size=font_size)
            bits.next_to(number_mob, DOWN, LARGE_BUFF, aligned_edge=LEFT)
            return bits

        bits = always_redraw(get_bits)
        self.add(bits, arrow, number_mob)

        for char, integer in zip(word, integers):
            self.play(
                FadeIn(char, 0.25 * UP),
                ChangeDecimalToValue(number_mob, integer),
                arrow.animate.become(
                    Arrow(VGroup(word[0], char), number_mob, thickness=6)
                ),
                run_time=0.5
            )
            self.wait()


class DoubleArrow(InteractiveScene):
    def construct(self):
        # Test
        x = 2
        arrows = VGroup(
            Arrow(x * LEFT, x * RIGHT, path_arc=-45 * DEG, thickness=6),
            Arrow(x * RIGHT, x * LEFT, path_arc=-45 * DEG, thickness=6),
        )
        arrows.arrange(DOWN, buff=LARGE_BUFF)
        self.play(Write(arrows))
        self.wait()


class HardCodedWiki(InteractiveScene):
    def construct(self):
        # Test
        code = Code("""
            # Hardcoded content
            WIKI = \"...\"

            def decode(bitstream):
                # Pssht, who needs
                # the bitstream
                return WIKI
        """, alignment="LEFT")
        self.play(Write(code))
        self.wait()


class TrainingOnTheFly(CompareTwoModels):
    def construct(self):
        # Model making predictions next to arithmetic coder
        screen = ScreenRectangle(height=4)
        screen.move_to(RIGHT)
        screen.set_stroke(opacity=0)
        networks = VGroup(
            self.get_neural_network([4, 6, 6, 6, 4])
            for _ in range(10)
        )
        network = networks[0]
        network.rotate(-90 * DEG)
        network.next_to(screen, LEFT)

        bright_edges = network.connections.copy()
        bright_edges.set_stroke(YELLOW, 5)
        bright_edges.insert_n_curves(100)

        self.add(screen, network)
        self.play(
            VShowPassingFlash(
                bright_edges,
                time_width=2.0,
                lag_ratio=1 / len(bright_edges.family_members_with_points()),
            )
        )
        self.wait()

        # Reference learning rate
        frame = self.frame
        clock = Clock()
        clock.next_to(network, UP, buff=2.5)
        cycle_animation(ClockPassesTime(clock, hours_passed=12, run_time=6))
        arrow = Vector(2 * RIGHT, thickness=6)
        arrow.next_to(clock, RIGHT)
        networks[1:].next_to(arrow, RIGHT)
        network.save_state()

        self.play(
            VFadeIn(clock),
            network.animate.rotate(90 * DEG).move_to(networks[1]),
            frame.animate.set_height(10).move_to(2 * UP),
            GrowArrow(arrow),
        )
        for alt_net in networks[1:]:
            self.play(Transform(network, alt_net))
        self.wait()

        # Wiki logo
        wiki_logo = Group(
            ImageMobject("Wikipedia_logo").set_height(2),
            SVGMobject("WikipediaTitle.svg").set_fill(WHITE).set_height(0.5),
        )
        wiki_logo.arrange(DOWN, buff=0)
        wiki_logo.move_to(clock, UP)
        shakespeare = ImageMobject("Shakespeare", height=2)
        shakespeare.next_to(screen, RIGHT, buff=0.1, aligned_edge=UP)

        top_network_ghost = network.copy().fade(0.8)

        self.play(
            FadeOut(clock, 0.5 * UP),
            FadeIn(wiki_logo, 0.5 * UP)
        )
        self.wait()
        self.add(top_network_ghost)
        self.play(
            Restore(network),
            FadeIn(shakespeare, LEFT)
        )
        self.wait()

        # Recenter
        self.play(
            FadeOut(Group(wiki_logo, arrow, top_network_ghost), UP),
            frame.animate.center().set_height(8)
        )

        # Prediction and updates
        reversed_edges = bright_edges.copy()
        reversed_edges.reverse_submobjects()
        for edge in reversed_edges:
            edge.reverse_points()

        pred_word = Text("Predict").set_color(YELLOW)
        update_word = Text("Update").set_color(YELLOW)
        box = Square().set_height(1.5).move_to(network, LEFT)

        def udpate_word_opacity(word):
            alpha = inverse_interpolate(box.get_y(UP), box.get_y(DOWN), word.get_y())
            word.set_fill(opacity=there_and_back(alpha))

        pred_word.add_updater(udpate_word_opacity)
        pred_word.next_to(box, UL)
        update_word.add_updater(udpate_word_opacity)
        update_word.next_to(box, DL)

        self.play(
            pred_word.animate.next_to(box, DL),
            VShowPassingFlash(
                bright_edges,
                time_width=2.0,
                lag_ratio=1 / len(bright_edges.family_members_with_points()),
            ),
            run_time=3
        )
        self.play(
            update_word.animate.next_to(box, UL),
            VShowPassingFlash(
                reversed_edges,
                time_width=2.0,
                lag_ratio=1 / len(bright_edges.family_members_with_points()),
            ),
            run_time=3
        )
        self.wait()


class ThreeURLs(InteractiveScene):
    def construct(self):
        # Add urls
        kw = dict(font_size=48)
        base = Text("3b1b.com", **kw)
        triplet = VGroup(
            Text("3b1b.com/talent", **kw),
            Text("3b1b.com/support", **kw),
            Text("3b1b.com/store", **kw),
        )
        triplet.arrange(DOWN, buff=1.5, aligned_edge=LEFT)
        triplet.to_edge(LEFT)
        base.move_to(triplet, LEFT)

        self.play(Write(base))
        self.wait()
        self.remove(base)
        self.play(LaggedStart(
            (TransformMatchingStrings(base.copy(), url)
            for url in triplet),
            lag_ratio=0.1,
        ))
        self.wait()

        # Go through
        for url in triplet:
            url.save_state()

        for n in range(2):
            others = [triplet[k] for k in range(3) if k != n]
            self.play(
                triplet[n].animate.set_height(0.6, about_edge=LEFT).set_opacity(1),
                *(url.animate.restore().scale(0.8, about_edge=LEFT).set_opacity(0.5) for url in others)
            )
            self.wait()

        # Final pose
        self.play(LaggedStart(
            FadeOut(triplet[0], LEFT),
            triplet[1].animate.set_height(0.5).move_to(4 * RIGHT).to_edge(UP),
            triplet[2].animate.restore().set_height(0.5).move_to(4 * LEFT).to_edge(UP),
            run_time=1.5
        ))
        self.wait()


class WordsToBitsTN(InteractiveScene):
    def construct(self):
        words = Text(
            "Is Compression Intelligence?",
            t2c={"Intelligence": YELLOW, "Compression": TEAL},
            font_size=72
        )
        words.move_to(UP)
        words.set_backstroke(BLACK, 3)
        bits = int_to_bit_string(len(words))
        bits.match_width(words)
        bits.set_backstroke(BLACK, 3)
        bits.move_to(DOWN)
        group = VGroup(words, bits)
        group.set_width(FRAME_WIDTH - 1)
        group.arrange(DOWN, buff=5.5)

        self.add(group)

        # Add lines
        box = Square(side_length=1.5)
        top_lines = VGroup(
            CubicBezier(c.get_bottom(), c.get_bottom() + DOWN, box.get_top() + UP, box.get_top())
            for c in words
        ).stretch(0.9, 1)
        low_lines = VGroup(
            CubicBezier(b.get_top(), b.get_top() + UP, box.get_bottom() + DOWN, box.get_bottom())
            for b in bits
        ).stretch(0.9, 1)
        lines = VGroup(top_lines, low_lines)
        for line_group in lines:
            for line in line_group:
                line.set_stroke(width=(3, 0), opacity=(1, 0))

        self.add(lines)


class EndScreen3(SideScrollEndScreen):
    scroll_time = 35


class Thumbnail(InteractiveScene):
    def construct(self):
        # Test
        text = "Aaron"
        labels = Text(CHAR_ALPHABET)
        layers = VGroup(
            StackedProbDistribution(
                get_next_char_distribution(" " + text[:n]),
                width=10,
                labels=labels.copy(),
                label_height_ratio=0.5,
                height=0.7
            )
            for n in range(len(text))
        )
        layers.arrange(DOWN, buff=1.25)
        layers.to_edge(RIGHT)

        for layer, char in zip(layers, text):
            idx = CHAR_ALPHABET.index(char)
            layer.highlight(idx, other_bar_opacity=0.5)
            layer.highlighted_bar = layer.bars[idx]

        lines = VGroup(
            CubicBezier(
                l1.highlighted_bar.get_bottom(),
                l1.highlighted_bar.get_bottom() + 1.25 * DOWN,
                l2.highlighted_bar.get_top() + 1.25 * UP,
                l2.highlighted_bar.get_top(),
            )
            for l1, l2 in zip(layers, layers[1:])
        )
        lines.set_stroke(WHITE, 5)

        self.add(layers)
        self.add(lines)
