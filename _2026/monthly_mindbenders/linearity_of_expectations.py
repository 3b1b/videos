from manim_imports_ext import *


class ClippedUpdate(UpdateFromAlphaFunc):
    def interpolate(self, alpha):
        self.update_function(self.mobject, self.rate_func(clip(alpha, 0, 1)))


V_SHAPED_DICE_JOINT = (
    (14.9, 6.2, 3.4, 0.0, 0.0, 0.0),
    (6.2, 2.9, 3.6, 0.0, 0.0, 0.0),
    (3.4, 3.6, 4.6, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 4.6, 3.6, 3.4),
    (0.0, 0.0, 0.0, 3.6, 2.9, 6.2),
    (0.0, 0.0, 0.0, 3.4, 6.2, 14.9),
)


def get_correlated_dice_joint(weights=V_SHAPED_DICE_JOINT):
    joint = np.array(weights, dtype=float)
    return joint / joint.sum()


class RollingDie(VGroup):
    def __init__(self, value=1, fill_color=BLUE_E, height=1.5, center=ORIGIN, opacity=1.0):
        self.die_color = fill_color
        self.face_height = height
        self.anchor = Point(center)
        self.jitter_shift = np.zeros(3)
        self.die_opacity = opacity
        self.fixed = False
        self.value = value
        super().__init__(self.get_face(value))
        self.add_updater(lambda m: m.refresh())

    def get_face(self, value, jitter=False):
        face = DieFace(value, fill_color=self.die_color, dot_color=WHITE)
        face.set_height(self.face_height)
        self.jitter_shift = np.zeros(3)
        if jitter:
            face.rotate(random.uniform(-15, 15) * DEGREES)
            self.jitter_shift = 0.08 * self.face_height * np.array([random.uniform(-1, 1), random.uniform(-1, 1), 0])
        face.move_to(self.anchor.get_center() + self.jitter_shift)
        face.set_opacity(self.die_opacity)
        if self.fixed:
            face.fix_in_frame()
        return face

    def fix(self):
        self.fixed = True
        self.fix_in_frame()
        return self

    def refresh(self):
        self[0].move_to(self.anchor.get_center() + self.jitter_shift)
        return self

    def set_face(self, value, jitter=False):
        self.value = value
        self.set_submobjects([self.get_face(value, jitter)])
        return self

    def set_die_opacity(self, opacity):
        self.die_opacity = opacity
        self[0].set_opacity(opacity)
        return self

    def roll(self, final_value=None, run_time=1.0, changes_per_second=14, opacity_range=None, opacity_run_time=None):
        if final_value is None:
            final_value = random.randint(1, 6)
        n_changes = max(int(run_time * changes_per_second), 2)
        values = [random.randint(1, 6) for _ in range(n_changes - 1)] + [final_value]
        state = {"index": -1}
        opacity_time = run_time if opacity_run_time is None else opacity_run_time

        def update(die, alpha):
            if opacity_range is not None:
                die.die_opacity = interpolate(*opacity_range, min(alpha * run_time / opacity_time, 1))
            index = min(int(alpha * n_changes), n_changes - 1)
            is_final = alpha >= 1
            if index != state["index"] or is_final:
                die.set_face(values[index], jitter=not is_final)
                state["index"] = index
            else:
                die.set_die_opacity(die.die_opacity)

        return ClippedUpdate(self, update, run_time=run_time, rate_func=linear)

    def move_and_resize(self, center, height, opacity=None, **kwargs):
        start_center = self.anchor.get_center().copy()
        start_height = self.face_height
        start_opacity = self.die_opacity

        def update(die, alpha):
            die.anchor.move_to(interpolate(start_center, np.array(center), alpha))
            die.face_height = interpolate(start_height, height, alpha)
            die[0].set_height(die.face_height)
            if opacity is not None:
                die.set_die_opacity(interpolate(start_opacity, opacity, alpha))
            die.refresh()

        return ClippedUpdate(self, update, **kwargs)


class Coin(Group):
    def __init__(
        self,
        disk_resolution=(150, 50),
        height=1,
        depth=0.1,
        color=GOLD_D,
        tails_color=RED,
        include_labels=True,
        numeric_labels=False,
        **kwargs
    ):
        super().__init__(**kwargs)
        res = disk_resolution
        self.top = Disk3D(resolution=res)
        self.bottom = self.top.copy()
        self.top.shift(OUT)
        self.bottom.shift(IN)
        self.edge = Cylinder(height=2, resolution=(res[1], 2))
        self.add(self.top, self.bottom, self.edge)
        self.rotate(90 * DEGREES, OUT)
        self.set_color(color)
        self.bottom.set_color(tails_color)
        self.coin_opacity = 1.0

        if include_labels:
            chars = "10" if numeric_labels else "HT"
            labels = VGroup(*[TexText(c, depth_test=True) for c in chars])
            for label, vect in zip(labels, [OUT, IN]):
                label.shift(1.02 * vect)
                label.set_height(1.2)
            labels[1].rotate(PI, RIGHT)
            labels.set_stroke(width=0)
            self.add(*labels)
            self.labels = labels

        self.set_height(height)
        self.set_depth(depth, stretch=True)

        def update_label_opacities(m):
            if m.is_heads():
                m.labels[0].set_opacity(m.coin_opacity)
                m.labels[1].set_opacity(0)
            else:
                m.labels[0].set_opacity(0)
                m.labels[1].set_opacity(m.coin_opacity)
        self.add_updater(update_label_opacities)

    def is_heads(self):
        return self.top.get_center()[2] > self.bottom.get_center()[2]

    def get_value(self):
        return 1 if self.is_heads() else 0

    def set_coin_opacity(self, opacity):
        self.coin_opacity = opacity
        for part in (self.top, self.bottom, self.edge):
            part.set_opacity(opacity)
        return self

    def flip(self, axis=RIGHT):
        super().flip(axis)
        return self


def flip_coin(coin, n_half_turns=None, run_time=1.5, toss_height=1.2, opacity_range=None, opacity_run_time=None):
    if n_half_turns is None:
        n_half_turns = random.randint(6, 9)
    state = {"angle": 0.0, "height": 0.0}
    opacity_time = run_time if opacity_run_time is None else opacity_run_time

    def update(c, alpha):
        angle = n_half_turns * PI * alpha
        height = toss_height * 4 * alpha * (1 - alpha)
        c.rotate(angle - state["angle"], axis=RIGHT, about_point=c.get_center())
        c.shift((height - state["height"]) * OUT)
        state["angle"] = angle
        state["height"] = height
        if opacity_range is not None:
            c.set_coin_opacity(interpolate(*opacity_range, min(alpha * run_time / opacity_time, 1)))

    return ClippedUpdate(coin, update, run_time=run_time, rate_func=linear)


def get_distribution_chart(values, y_max, y_step, width, height, font_size=30):
    axes = Axes(
        x_range=(0, len(values), 1),
        y_range=(0, y_max, y_step),
        width=width,
        height=height,
        axis_config=dict(stroke_color=WHITE, stroke_width=2),
        x_axis_config=dict(include_ticks=False),
    )
    unit = axes.x_axis.get_unit_size()
    bars = VGroup(*(
        Rectangle(width=0.8 * unit, height=1e-3)
        .set_fill(TEAL, 1)
        .set_stroke(width=0)
        .move_to(axes.c2p(i + 0.5, 0), DOWN)
        for i in range(len(values))
    ))
    x_labels = VGroup(*(
        Integer(value, font_size=font_size).set_color(WHITE).next_to(axes.c2p(i + 0.5, 0), DOWN, SMALL_BUFF)
        for i, value in enumerate(values)
    ))
    axes.y_axis.set_stroke(opacity=0)
    y_labels = VGroup()
    chart = VGroup(axes, bars, x_labels, y_labels)
    chart.axes = axes
    chart.bars = bars
    chart.x_labels = x_labels
    chart.y_labels = y_labels
    chart.values = list(values)
    chart.y_max = y_max
    return chart


def set_chart_probabilities(chart, probabilities):
    y_unit = chart.axes.y_axis.get_unit_size()
    for bar, p in zip(chart.bars, probabilities):
        bar.set_height(max(min(p, chart.y_max) * y_unit, 1e-3), stretch=True, about_edge=DOWN)
    return chart


def get_chart_probabilities(chart):
    y_unit = chart.axes.y_axis.get_unit_size()
    return np.array([bar.get_height() / y_unit for bar in chart.bars])


def chart_value_to_point(chart, value, y=0):
    return chart.axes.c2p(value - chart.values[0] + 0.5, y)


def get_chart_value_line(chart, value, extra_height=0, color=WHITE):
    bottom = chart_value_to_point(chart, value, 0)
    top = chart_value_to_point(chart, value, chart.y_max) + extra_height * UP
    return DashedLine(bottom, top).set_stroke(color, 2)


def animate_chart_to(chart, target_probabilities, **kwargs):
    start = get_chart_probabilities(chart)
    target = np.array(target_probabilities, dtype=float)
    return ClippedUpdate(
        chart, lambda c, alpha: set_chart_probabilities(c, interpolate(start, target, alpha)), **kwargs
    )


def get_expectation_terms(prob_texs, value="3.5", font_size=32):
    terms = " + ".join(f"{k} \\cdot {prob_tex}" for k, prob_tex in enumerate(prob_texs, start=1))
    equation = Tex(f"E(X) = {terms} + \\cdots = {value}", font_size=font_size)
    equation.number = equation.make_number_changeable(value)
    equation.lhs = equation["E(X)"][0]
    equation.equals = equation["="][0]
    equation.final_equals = equation["="][1]
    equation.coefficients = VGroup(*(equation[f"{k} \\cdot"][0] for k in range(1, len(prob_texs) + 1)))
    equation.probabilities = VGroup(*(
        equation[prob_tex][list(prob_texs[:i]).count(prob_tex)]
        for i, prob_tex in enumerate(prob_texs)
    ))
    equation.pluses = equation["+"]
    equation.cdots = equation[R"\cdots"][0]
    equation.parts = [equation.lhs, equation.equals]
    for coefficient, probability, plus in zip(equation.coefficients, equation.probabilities, equation.pluses):
        equation.parts.extend([coefficient, probability, plus])
    equation.parts.extend([equation.cdots, equation.final_equals, equation.number])
    return equation


def get_sorted_glyphs(mobject, expected_count):
    glyphs = sorted(mobject.family_members_with_points(), key=lambda m: m.get_x())
    if len(glyphs) != expected_count:
        raise ValueError(f"Expected {expected_count} glyphs, found {len(glyphs)}")
    return glyphs


class ExpectedValueDefinition(InteractiveScene):
    n = 1000

    def construct(self):
        # Add a die, a coin, and an extra space for the lattice
        third = FRAME_WIDTH / 3
        dividers = VGroup(*(
            Line(UP, DOWN).set_height(FRAME_HEIGHT).set_x(x).set_stroke(GREY_D, 8)
            for x in (-third / 2, third / 2)
        )).fix_in_frame()

        initial_opacity = 0.2
        die = RollingDie(value=1, fill_color=BLUE_E, height=1.6, center=[-third, 0, 0], opacity=initial_opacity).fix()
        coin = Coin(height=1.6, depth=0.12)
        coin.set_coin_opacity(initial_opacity)
        self.add(dividers, die, coin)
        self.wait(1)

        self.play(die.roll(run_time=1.5, opacity_range=(initial_opacity, 1), opacity_run_time=0.8))
        self.play(flip_coin(coin, run_time=1.5, opacity_range=(initial_opacity, 1), opacity_run_time=0.8))

        # Roll and flip together, showing the random variables
        x_opacity = ValueTracker(0)
        y_opacity = ValueTracker(0)
        x_tex = Tex("X =", font_size=48)
        x_number = Integer(die.value, font_size=48)
        x_label = VGroup(x_tex, x_number).fix_in_frame()
        x_anchor = Point([-third, -1.8, 0])
        y_tex = Tex("Y =", font_size=48)
        y_number = Integer(coin.get_value(), font_size=48)
        y_label = VGroup(y_tex, y_number).fix_in_frame()
        y_anchor = Point([0, -1.8, 0])

        number_height_ratio = x_number.get_height() / x_tex.get_height()
        x_reference = Tex("X = 0", font_size=48)
        y_reference = Tex("Y = 0", font_size=48)
        x_gap_ratio = (x_reference["0"][0].get_left()[0] - x_reference["="][0].get_right()[0]) / x_tex.get_height()
        y_gap = y_reference["0"][0].get_left()[0] - y_reference["="][0].get_right()[0]

        def update_x_label(label):
            x_number.set_value(die.value)
            x_number.set_height(number_height_ratio * x_tex.get_height())
            x_number.next_to(x_tex, RIGHT, buff=x_gap_ratio * x_tex.get_height())
            label.shift([x_anchor.get_x() - label.get_x(), x_anchor.get_y() - x_tex.get_y(), 0])
            label.set_opacity(x_opacity.get_value())
            label.fix_in_frame()

        def update_y_label(label):
            y_number.set_value(coin.get_value())
            y_number.next_to(y_tex, RIGHT, buff=y_gap)
            label.shift([y_anchor.get_x() - label.get_x(), y_anchor.get_y() - y_tex.get_y(), 0])
            label.set_opacity(y_opacity.get_value())
            label.fix_in_frame()

        x_label.add_updater(update_x_label)
        y_label.add_updater(update_y_label)
        self.add(x_label, y_label)
        self.play(
            die.roll(run_time=1.5),
            flip_coin(coin, run_time=1.5),
            x_opacity.animate(run_time=0.6).set_value(1),
            y_opacity.animate(run_time=0.6).set_value(1)
        )
        self.wait(0.5)

        # Focus on the die
        chart = get_distribution_chart(range(1, 7), y_max=1, y_step=0.25, width=5.6, height=4)
        chart.move_to([FRAME_WIDTH / 4 - 0.6, -0.4, 0])
        x_label_bottom = -1.7 - 1.4 * x_tex.get_height() / 2
        chart.shift((x_label_bottom - chart.axes.c2p(0, 0)[1]) * UP)
        chart.fix_in_frame()
        die_target_center = [-FRAME_WIDTH / 4, 0.6, 0]
        self.play(
            ClippedUpdate(coin, lambda c, a: c.set_coin_opacity(1 - a), run_time=0.8),
            FadeOut(dividers, run_time=0.8),
            y_opacity.animate(run_time=0.8).set_value(0),
            die.move_and_resize(die_target_center, 2.6, run_time=1),
            x_tex.animate(run_time=1).scale(1.4),
            x_anchor.animate(run_time=1).move_to([-FRAME_WIDTH / 4, -1.7, 0]),
        )
        self.remove(coin, y_label, dividers)

        # Run the experiment
        samples = [random.randint(1, 6) for _ in range(self.n)]
        counts = np.zeros(6)

        e_line = get_chart_value_line(chart, 3.5).set_z_index(2)
        e_label = Tex("E(X)", font_size=32).next_to(e_line, UP, SMALL_BUFF).set_z_index(2)
        avg_line = get_chart_value_line(chart, 3.5, extra_height=0.9, color=YELLOW).set_z_index(1)
        avg_label = Text("Avg.", font_size=30, color=YELLOW).next_to(avg_line, UP, SMALL_BUFF).set_z_index(1)

        for index in range(2):
            self.play(die.roll(samples[index], run_time=0.6))
            counts[samples[index] - 1] += 1
            chart_anims = [animate_chart_to(chart, counts / counts.sum(), run_time=0.4)]
            if index == 0:
                chart_anims.append(FadeIn(VGroup(chart.axes, chart.x_labels, chart.y_labels), run_time=0.4))
                chart_anims.extend([FadeIn(e_line, run_time=0.4), FadeIn(e_label, run_time=0.4)])
            self.play(*chart_anims)
        self.wait(0.5)

        rapid_count = self.n - 2
        rapid_run_time = 5
        avg_fade_start = rapid_run_time * (5 - 2) / rapid_count
        avg_fade_time = 2
        avg_line.set_stroke(opacity=0)
        avg_label.set_opacity(0)
        self.add(avg_line, avg_label)

        def update_experiment(c, alpha):
            k = 2 + int(round(alpha * rapid_count))
            current = np.bincount(samples[:k], minlength=7)[1:]
            set_chart_probabilities(c, current / k)
            if die.value != samples[k - 1]:
                die.set_face(samples[k - 1])
            average = np.mean(samples[:k])
            x = chart_value_to_point(chart, average)[0]
            avg_line.set_x(x)
            avg_label.set_x(x)
            avg_opacity = clip((alpha * rapid_run_time - avg_fade_start) / avg_fade_time, 0, 1)
            avg_line.set_stroke(opacity=avg_opacity)
            avg_label.set_opacity(avg_opacity)

        self.play(ClippedUpdate(chart, update_experiment, rate_func=linear, run_time=rapid_run_time))

        # Expand the expected value
        equation = get_expectation_terms([R"\frac{1}{6}"] * 2)
        equation.set_x(e_line.get_x())
        equation.shift((e_line.get_top()[1] + SMALL_BUFF - equation.get_bottom()[1]) * UP)
        uniform_bars = chart.bars.copy()
        y_unit = chart.axes.y_axis.get_unit_size()
        for bar in uniform_bars:
            bar.set_height(y_unit / 6, stretch=True, about_edge=DOWN)
        bar_labels = VGroup(*(
            Tex(R"\frac{1}{6}", font_size=24).next_to(bar, UP, SMALL_BUFF)
            for bar in uniform_bars
        )).fix_in_frame()
        self.play(
            FadeIn(bar_labels, run_time=2),
            ReplacementTransform(e_label, equation.lhs, run_time=1),
            Write(VGroup(*equation.parts[1:]), time_span=(0.85, 2.35)),
            FadeOut(avg_line, run_time=2),
            FadeOut(avg_label, run_time=2),
            FadeOut(chart.bars, run_time=2),
            FadeIn(uniform_bars, run_time=2),
        )
        self.remove(uniform_bars)
        set_chart_probabilities(chart, np.ones(6) / 6)
        chart.bars.set_fill(TEAL, 1)
        self.add(chart.bars)
        self.wait()

        # Step through each term of the sum
        term_box = VMobject()
        box_targets = [
            VGroup(equation.coefficients[0], equation.probabilities[0]),
            VGroup(equation.coefficients[1], equation.probabilities[1]),
            equation.cdots, equation.cdots, equation.cdots, equation.cdots,
        ]
        for index, box_target in enumerate(box_targets):
            chart.bars.set_fill(TEAL, 1)
            chart.x_labels.set_color(WHITE)
            bar_labels.set_color(WHITE)
            chart.bars[index].set_fill(YELLOW, 1)
            chart.x_labels[index].set_color(YELLOW)
            bar_labels[index].set_color(YELLOW)
            self.remove(term_box)
            term_box = SurroundingRectangle(box_target, buff=0.08, stroke_color=YELLOW, stroke_width=2)
            self.add(term_box)
            self.wait(0.5)
        self.play(
            chart.bars.animate.set_fill(TEAL, 1),
            chart.x_labels.animate.set_color(WHITE),
            bar_labels.animate.set_color(WHITE),
            FadeOut(term_box),
        )
        self.play(Flash(equation.number, flash_radius=0.5))
        self.wait()

        # Generalize to arbitrary probabilities
        prob_equation = get_expectation_terms(["P(1)", "P(2)"])
        prob_equation.move_to([e_line.get_x(), equation.get_y(), 0])
        prob_bar_labels = VGroup(*(
            Tex(f"P({k})", font_size=24).next_to(bar, UP, SMALL_BUFF)
            for k, bar in enumerate(chart.bars, start=1)
        )).fix_in_frame()
        probability_ids = {id(mob) for mob in equation.probabilities}
        self.play(
            *(
                FadeTransform(source, target) if id(source) in probability_ids else ReplacementTransform(source, target)
                for source, target in zip(equation.parts, prob_equation.parts)
            ),
            *(FadeTransform(source, target) for source, target in zip(bar_labels, prob_bar_labels)),
        )
        self.wait()

        # Smush the distribution to the left
        uniform = np.ones(6) / 6
        skewed = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
        values = np.arange(1, 7)

        start_width = prob_equation.get_width()
        prob_equation.number.num_decimal_places = 2
        prob_equation.number.set_value(3.5)
        end_width = prob_equation.get_width()

        def center_equation(alpha):
            left = e_line.get_x() - interpolate(start_width, end_width, alpha) / 2
            prob_equation.shift((left - prob_equation.get_left()[0]) * RIGHT)

        center_equation(0)

        def update_skew(c, alpha):
            probabilities = interpolate(uniform, skewed, alpha)
            set_chart_probabilities(c, probabilities)
            expected = np.dot(values, probabilities)
            e_line.set_x(chart_value_to_point(chart, expected)[0])
            prob_equation.number.set_value(expected)
            center_equation(alpha)
            for label, bar in zip(prob_bar_labels, c.bars):
                label.next_to(bar, UP, SMALL_BUFF)

        self.play(ClippedUpdate(chart, update_skew), run_time=3)
        self.wait()

        # Focus on the formula
        equation_scale = 1.8
        tracked_value = VGroup(prob_equation.final_equals, prob_equation.number)
        tracked_ids = {id(mob) for mob in tracked_value}
        general_parts = VGroup(*(part for part in prob_equation.parts if id(part) not in tracked_ids))
        self.play(
            FadeOut(VGroup(die, chart, e_line, prob_bar_labels)),
            FadeOut(tracked_value),
            x_opacity.animate.set_value(0),
            general_parts.animate.scale(equation_scale).move_to(ORIGIN),
            run_time=1.5
        )
        self.remove(x_label)

        # Generalize the sum
        sum_tex = Tex(R"E(X) = \sum_x x \cdot P(x)", font_size=32).scale(equation_scale)
        sum_tex.move_to(ORIGIN)
        source = get_sorted_glyphs(general_parts, 22)
        target = get_sorted_glyphs(sum_tex, 13)
        sum_symbol = VGroup(*target[5:7])
        self.play(
            ReplacementTransform(VGroup(*source[0:5]), VGroup(*target[0:5])),
            ReplacementTransform(source[5], target[7]),
            ReplacementTransform(source[12], target[7].copy(), remover=True),
            ReplacementTransform(source[6], target[8]),
            ReplacementTransform(source[13], target[8].copy(), remover=True),
            ReplacementTransform(VGroup(*source[7:11]), VGroup(*target[9:13])),
            ReplacementTransform(VGroup(*source[14:18]), VGroup(*target[9:13]).copy(), remover=True),
            FadeOut(VGroup(source[11], source[18], *source[19:22])),
            Write(sum_symbol),
        )
        self.wait()

        # Show the integral version
        integral_tex = Tex(R"E(X) = \int x \cdot p(x) \, dx", font_size=32).scale(equation_scale)
        integral_tex.next_to(sum_tex, DOWN, buff=0.8)
        integral = get_sorted_glyphs(integral_tex, 14)
        self.play(
            TransformFromCopy(VGroup(*target[0:5]), VGroup(*integral[0:5])),
            FadeTransform(sum_symbol.copy(), integral[5]),
            TransformFromCopy(VGroup(*target[7:13]), VGroup(*integral[6:12])),
            FadeIn(VGroup(*integral[12:14]), time_span=(0.7, 1.6)),
            self.frame.animate.set_y(VGroup(sum_tex, integral_tex).get_y()),
        )
        self.wait()


class LinearityOfExpectations(InteractiveScene):
    n = 1000

    def construct(self):
        # Add the two dice
        die_y = -0.8
        label_y = 1.0
        label_size = 80
        die_x = RollingDie(value=random.randint(1, 6), fill_color=RED_E, height=1.4, center=[-2, die_y, 0])
        die_y_mob = RollingDie(value=random.randint(1, 6), fill_color=BLUE_E, height=1.4, center=[2, die_y, 0])
        dice = VGroup(die_x, die_y_mob)
        top_tex = Tex(R"E(X) + E(Y) = E(X + Y)", font_size=label_size)
        top_tex["X"].set_color(RED)
        top_tex["Y"].set_color(BLUE)
        top_tex.move_to([0, label_y, 0])
        x_label = top_tex["X"][0]
        y_label = top_tex["Y"][0]
        sum_label = top_tex["X + Y"][0]
        top_plus = top_tex["+"][0]
        top_equals = top_tex["="][0]
        expectation_wrappers = VGroup(*(
            VGroup(top_tex["E("][i], top_tex[")"][i]) for i in range(3)
        ))
        sum_x = sum_label.get_x()
        die_half_width = die_x.get_width() / 2
        new_positions = {
            "x": x_label.get_x(),
            "plus": (x_label.get_x() + y_label.get_x()) / 2,
            "y": y_label.get_x(),
            "equals": (y_label.get_x() + die_half_width + sum_x - 0.35) / 2,
        }
        x_label.set_x(-2)
        y_label.set_x(2)
        self.add(dice, x_label, y_label)
        self.wait(1)

        def roll_both(run_time=1, values=(None, None)):
            return [die_x.roll(values[0], run_time=run_time), die_y_mob.roll(values[1], run_time=run_time)]

        self.play(*roll_both())
        self.wait(0.3)
        self.play(*roll_both())
        self.wait(0.3)

        # Add up the dice
        plus = Tex("+", font_size=72)
        equals = Tex("=", font_size=72)
        sum_number = Integer(die_x.value + die_y_mob.value, font_size=90)
        sum_opacity = ValueTracker(0)

        plus.move_to([new_positions["plus"], die_y, 0])
        equals.move_to([new_positions["equals"], die_y, 0])

        def update_sum(number):
            number.set_value(die_x.value + die_y_mob.value)
            number.move_to([sum_x, die_y, 0])
            number.set_opacity(sum_opacity.get_value())

        sum_number.add_updater(update_sum)
        self.add(sum_number)
        self.play(
            *roll_both(),
            die_x.anchor.animate.set_x(new_positions["x"]),
            die_y_mob.anchor.animate.set_x(new_positions["y"]),
            x_label.animate.set_x(new_positions["x"]),
            y_label.animate.set_x(new_positions["y"]),
            FadeIn(plus, time_span=(0.5, 1.5)),
            FadeIn(equals, time_span=(0.5, 1.5)),
            FadeIn(sum_label, time_span=(0.5, 1.5)),
            sum_opacity.animate(time_span=(0.5, 1.5)).set_value(1),
            run_time=1
        )
        self.wait(0.3)

        # Wrap the labels in expectations
        for i in range(3):
            anims = [AnimationGroup(*roll_both())]
            if i == 0:
                anims.append(
                    AnimationGroup(
                        FadeIn(expectation_wrappers),
                        FadeIn(top_plus),
                        FadeIn(top_equals)
                    )
                )
            self.play(*anims)
            self.wait(0.3)

        # Move the equation to the top
        equation = Tex(R"E(X) + E(Y) = E(X + Y)", font_size=60)
        equation["X"].set_color(RED)
        equation["Y"].set_color(BLUE)
        equation.to_edge(UP)
        top_line = Line(LEFT, RIGHT).set_width(FRAME_WIDTH).set_stroke(GREY_D, 5)
        top_line.set_y(equation.get_bottom()[1] - 0.25)
        middle_line = top_line.copy().set_y((top_line.get_y() - FRAME_HEIGHT / 2) / 2)
        upper_center = (top_line.get_y() + middle_line.get_y()) / 2
        lower_center = (middle_line.get_y() - FRAME_HEIGHT / 2) / 2
        pair_die_height = 1.0
        pair_spacing = 1.3
        label_scale = 0.4 / x_label.get_height()
        faded_opacity = 0.15
        focus_opacity = 0.25
        move_time = 1.5
        line_start = 0.9 * move_time

        def fade_die(die, opacity, **kwargs):
            start = die.die_opacity
            return ClippedUpdate(die, lambda d, a: d.set_die_opacity(interpolate(start, opacity, a)), **kwargs)

        def get_pair_targets(center_y):
            return dict(
                x=np.array([-pair_spacing, center_y, 0]),
                y=np.array([pair_spacing, center_y, 0]),
                label_y=center_y + 0.85,
            )

        upper_targets = get_pair_targets(upper_center)
        lower_targets = get_pair_targets(lower_center)

        indep_x = RollingDie(value=die_x.value, fill_color=RED_E, height=die_x.face_height, center=die_x.anchor.get_center())
        indep_y = RollingDie(value=die_y_mob.value, fill_color=BLUE_E, height=die_y_mob.face_height, center=die_y_mob.anchor.get_center())
        indep_dice = VGroup(indep_x, indep_y)
        indep_x_label = x_label.copy()
        indep_y_label = y_label.copy()
        indep_labels = VGroup(indep_x_label, indep_y_label)
        self.add(indep_dice, indep_labels)

        self.play(
            AnimationGroup(
                ReplacementTransform(expectation_wrappers[0][0], equation["E("][0]),
                TransformFromCopy(x_label, equation["X"][0]),
                ReplacementTransform(expectation_wrappers[0][1], equation[")"][0]),
                ReplacementTransform(top_plus, equation["+"][0]),
                ReplacementTransform(expectation_wrappers[1][0], equation["E("][1]),
                TransformFromCopy(y_label, equation["Y"][0]),
                ReplacementTransform(expectation_wrappers[1][1], equation[")"][1]),
                ReplacementTransform(top_equals, equation["="][0]),
                ReplacementTransform(expectation_wrappers[2][0], equation["E("][2]),
                ReplacementTransform(sum_label, equation["X + Y"][0]),
                ReplacementTransform(expectation_wrappers[2][1], equation[")"][2]),
                FadeOut(plus),
                FadeOut(equals),
                sum_opacity.animate.set_value(0),
                run_time=move_time
            ),
            indep_x.move_and_resize(upper_targets["x"], pair_die_height, opacity=focus_opacity, run_time=move_time),
            indep_y.move_and_resize(upper_targets["y"], pair_die_height, opacity=focus_opacity, run_time=move_time),
            die_x.move_and_resize(lower_targets["x"], pair_die_height, run_time=move_time),
            die_y_mob.move_and_resize(lower_targets["y"], pair_die_height, run_time=move_time),
            indep_x_label.animate(run_time=move_time).scale(label_scale).move_to([-pair_spacing, upper_targets["label_y"], 0]).set_opacity(focus_opacity),
            indep_y_label.animate(run_time=move_time).scale(label_scale).move_to([pair_spacing, upper_targets["label_y"], 0]).set_opacity(focus_opacity),
            x_label.animate(run_time=move_time).scale(label_scale).move_to([-pair_spacing, lower_targets["label_y"], 0]),
            y_label.animate(run_time=move_time).scale(label_scale).move_to([pair_spacing, lower_targets["label_y"], 0]),
            GrowFromCenter(top_line, time_span=(line_start, line_start + 1)),
            GrowFromCenter(middle_line, time_span=(line_start, line_start + 1)),
        )
        self.remove(sum_number)
        self.add(equation)

        # Show how the dice can be correlated
        joint = get_correlated_dice_joint()

        def get_correlation_arcs(left_die, right_die):
            start = left_die.get_right() + 0.08 * RIGHT
            end = right_die.get_left() + 0.08 * LEFT
            arcs = VGroup()
            for angle, width, opacity in [(1.7, 1.5, 0.5), (0.9, 4.0, 0.9), (0.3, 2.5, 0.75), (-0.55, 3.5, 0.85), (-1.3, 2.0, 0.6)]:
                arc = ArcBetweenPoints(start, end, angle=angle)
                arc.set_stroke(YELLOW, width=[0.3 * width, width, 0.3 * width], opacity=[0.2 * opacity, opacity, 0.2 * opacity])
                arcs.add(arc)
            return arcs

        def get_conditional_chart(first_value):
            row = joint[first_value - 1] / joint[first_value - 1].sum()
            mini_chart = get_distribution_chart(range(1, 7), y_max=0.7, y_step=0.1, width=3.0, height=1.4, font_size=24)
            mini_chart.next_to(die_y_mob, RIGHT, buff=0.6)
            mini_chart.shift((die_y_mob.get_bottom()[1] - mini_chart.axes.c2p(0, 0)[1]) * UP)
            set_chart_probabilities(mini_chart, row)
            return mini_chart

        def show_conditional_chart(mini_chart):
            return AnimationGroup(
                ShowCreation(mini_chart.axes.x_axis),
                LaggedStart(*(
                    FadeIn(VGroup(bar, label))
                    for bar, label in zip(mini_chart.bars, mini_chart.x_labels)
                ), lag_ratio=0.1),
            )

        arcs = get_correlation_arcs(die_x, die_y_mob)
        self.play(LaggedStartMap(ShowCreation, arcs, lag_ratio=0.15, run_time=1.5))
        self.play(fade_die(die_y_mob, faded_opacity))
        self.wait(0.2)
        self.play(die_x.roll(6), run_time=0.7)
        high_chart = get_conditional_chart(6)
        self.play(show_conditional_chart(high_chart))
        self.play(die_y_mob.roll(5, opacity_range=(faded_opacity, 1)), run_time=0.7)
        self.wait(0.5)
        self.play(fade_die(die_y_mob, faded_opacity), FadeOut(high_chart))
        self.play(die_x.roll(2), run_time=0.7)
        low_chart = get_conditional_chart(2)
        self.play(show_conditional_chart(low_chart))
        self.play(die_y_mob.roll(1, opacity_range=(faded_opacity, 1)), run_time=0.7)
        self.wait(2)

        # Show the expected values for all four dice
        expectations = VGroup()
        for die, name, color in [(indep_x, "X", RED), (indep_y, "Y", BLUE), (die_x, "X", RED), (die_y_mob, "Y", BLUE)]:
            expectation = Tex(f"E({name}) = 3.5", font_size=30).next_to(die, DOWN, buff=0.2)
            expectation[name].set_color(color)
            expectations.add(expectation)
        self.play(
            FadeOut(low_chart),
            fade_die(indep_x, 1),
            fade_die(indep_y, 1),
            indep_labels.animate.set_opacity(1),
        )
        self.play(FadeIn(expectations), run_time=1.5)
        self.wait()

        # Run both experiments
        left_shift = -FRAME_WIDTH / 4 * RIGHT
        chart_kwargs = dict(y_max=0.2, y_step=0.05, width=6.0, height=1.75, font_size=26)
        upper_chart = get_distribution_chart(range(2, 13), **chart_kwargs)
        lower_chart = get_distribution_chart(range(2, 13), **chart_kwargs)
        upper_chart.set_x(FRAME_WIDTH / 4)
        lower_chart.set_x(FRAME_WIDTH / 4)
        upper_chart.shift((upper_center - 1.0 - upper_chart.axes.c2p(0, 0)[1]) * UP)
        lower_chart.shift((lower_center - 0.785 - lower_chart.axes.c2p(0, 0)[1]) * UP)
        charts = VGroup(upper_chart, lower_chart)
        self.play(
            *(die.anchor.animate.shift(left_shift) for die in (indep_x, indep_y, die_x, die_y_mob)),
            *(mob.animate.shift(left_shift) for mob in (indep_labels, x_label, y_label, expectations, arcs)),
            *(FadeIn(VGroup(chart.axes, chart.x_labels, chart.y_labels), shift=LEFT * 2) for chart in charts),
            run_time=1.5
        )
        self.add(upper_chart.bars, lower_chart.bars)

        indep_samples = [(random.randint(1, 6), random.randint(1, 6)) for _ in range(self.n)]
        cells = [(i + 1, j + 1) for i in range(6) for j in range(6)]
        corr_samples = random.choices(cells, weights=joint.ravel(), k=self.n)

        def get_avg_marker(chart):
            line = get_chart_value_line(chart, 7, extra_height=0.2, color=YELLOW)
            label = VGroup(
                Text("Avg. =", font_size=26),
                DecimalNumber(7, num_decimal_places=2, font_size=26),
            ).set_color(YELLOW).arrange(RIGHT, buff=0.12)
            label.next_to(line, UP, SMALL_BUFF)
            line.set_stroke(opacity=0)
            label.set_opacity(0)
            return line, label

        upper_avg_line, upper_avg_label = get_avg_marker(upper_chart)
        lower_avg_line, lower_avg_label = get_avg_marker(lower_chart)
        self.add(upper_avg_line, upper_avg_label, lower_avg_line, lower_avg_label)

        tail_arrows = VGroup(*(
            Arrow(label.get_bottom() + 0.43 * DOWN, label.get_bottom() + 0.08 * DOWN, buff=0, fill_color=YELLOW, thickness=3)
            for label in (lower_chart.x_labels[0], lower_chart.x_labels[-1])
        ))

        experiment_run_time = 5
        avg_fade_start = experiment_run_time * 5 / self.n
        avg_fade_time = 2
        experiments = [
            (upper_chart, indep_samples, indep_x, indep_y, upper_avg_line, upper_avg_label),
            (lower_chart, corr_samples, die_x, die_y_mob, lower_avg_line, lower_avg_label),
        ]

        def update_experiments(mob, alpha):
            k = max(1, int(round(alpha * self.n)))
            avg_opacity = clip((alpha * experiment_run_time - avg_fade_start) / avg_fade_time, 0, 1)
            for chart, samples, first_die, second_die, avg_line, avg_label in experiments:
                sums = np.array([a + b for a, b in samples[:k]])
                set_chart_probabilities(chart, np.bincount(sums - 2, minlength=11) / k)
                first, second = samples[k - 1]
                if first_die.value != first:
                    first_die.set_face(first)
                if second_die.value != second:
                    second_die.set_face(second)
                average = sums.mean()
                avg_line.set_x(chart_value_to_point(chart, average)[0])
                avg_label[1].set_value(average)
                avg_label.arrange(RIGHT, buff=0.12)
                avg_label.next_to(avg_line, UP, SMALL_BUFF)
                avg_line.set_stroke(opacity=avg_opacity)
                avg_label.set_opacity(avg_opacity)

        self.play(
            ClippedUpdate(charts, update_experiments, rate_func=linear),
            AnimationGroup(*map(GrowArrow, tail_arrows), lag_ratio=0.3, time_span=(avg_fade_start, avg_fade_start + 1)),
            run_time=experiment_run_time
        )

        # Compare against the true distributions
        indep_distribution = np.zeros(11)
        corr_distribution = np.zeros(11)
        for i in range(6):
            for j in range(6):
                indep_distribution[i + j] += 1 / 36
                corr_distribution[i + j] += joint[i, j]

        true_bar_groups = VGroup()
        e_markers = VGroup()
        for chart, distribution in [(upper_chart, indep_distribution), (lower_chart, corr_distribution)]:
            true_bars = chart.bars.copy()
            y_unit = chart.axes.y_axis.get_unit_size()
            for bar, p in zip(true_bars, distribution):
                bar.set_height(max(min(p, chart.y_max) * y_unit, 1e-3), stretch=True, about_edge=DOWN)
            true_bar_groups.add(true_bars)
            e_line = get_chart_value_line(chart, np.dot(np.arange(2, 13), distribution))
            e_label = Tex("E(X + Y) = 7", font_size=30)
            e_label["X"].set_color(RED)
            e_label["Y"].set_color(BLUE)
            e_label.next_to(e_line, UP, SMALL_BUFF)
            e_markers.add(VGroup(e_line, e_label))

        self.play(
            *(FadeOut(chart.bars) for chart in charts),
            FadeIn(true_bar_groups),
            FadeOut(VGroup(upper_avg_line, upper_avg_label, lower_avg_line, lower_avg_label)),
            FadeIn(e_markers),
            ShowPassingFlash(
                SurroundingRectangle(equation, stroke_width=2, stroke_color=YELLOW, buff=0.2),
                run_time=2
            ),
            run_time=2
        )
        self.remove(true_bar_groups)
        for chart, distribution in [(upper_chart, indep_distribution), (lower_chart, corr_distribution)]:
            set_chart_probabilities(chart, distribution)
            chart.bars.set_fill(TEAL, 1)
            self.add(chart.bars)
        self.wait(2)

        # Center the equation
        self.play(
            FadeOut(VGroup(
                dice, indep_dice, x_label, y_label, indep_labels, expectations, arcs,
                charts, e_markers, tail_arrows
            ), run_time=1),
            equation.animate(run_time=1.5).scale(1.5).move_to(ORIGIN)
        )
        self.wait()


class WriteRandomVariable(InteractiveScene):
    def construct(self):
        # Write "Random Variable"
        self.play(Write(TexText("Random Variable", font_size=80).to_edge(UP, buff=1)))
        self.wait(1)


class ZEquals7Label(InteractiveScene):
    def construct(self):
        # Place the label
        z_label = Tex("Z = 7", font_size=48).align_to(ORIGIN, LEFT)
        self.add(BackgroundRectangle(z_label, buff=0.3).round_corners(0.2), z_label)


class ZEquals8Label(InteractiveScene):
    def construct(self):
        # Place the label
        z_label = Tex("Z = 8", font_size=48).align_to(ORIGIN, LEFT)
        self.add(BackgroundRectangle(z_label, buff=0.3).round_corners(0.2), z_label)


class ZEquals9Label(InteractiveScene):
    def construct(self):
        # Place the label
        z_label = Tex("Z = 9", font_size=48).align_to(ORIGIN, LEFT)
        self.add(BackgroundRectangle(z_label, buff=0.3).round_corners(0.2), z_label)


class ZEquals10Label(InteractiveScene):
    def construct(self):
        # Place the label
        z_label = Tex("Z = 10", font_size=48).align_to(ORIGIN, LEFT)
        self.add(BackgroundRectangle(z_label, buff=0.3).round_corners(0.2), z_label)