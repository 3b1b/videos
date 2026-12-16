from manim_imports_ext import *


class DicePairValueTracker(Group):
    def __init__(self):
        self.trackers = [ValueTracker(), ValueTracker()]
        self.values = [1, 2, 3, 4, 5, 6]
        super().__init__(*self.trackers)

    def set_randomly(self):
        self.trackers[0].set_value(random.choice(self.values))
        self.trackers[1].set_value(random.choice(self.values))

    def set_randomly_by_distribution(self):
        pass

    def get_x(self):
        return self.trackers[0].get_value()

    def get_y(self):
        return self.trackers[1].get_value()

    def set_value(self, x, y):
        return self.trackers[0].set_value(x)
        return self.trackers[1].set_value(y)


class DiagonalSlices(InteractiveScene):
    def construct(self):
        # Add grid
        grid = VGroup(
            Square(fill_color=BLACK, fill_opacity=0).get_grid(1, 6, buff=0)
            for n in range(6)
        ).arrange(UP, buff=0)
        grid.set_height(6)
        grid.to_edge(LEFT)
        grid.set_stroke(WHITE, 2)

        sum_to_group = dict()
        for i, row in enumerate(grid, start=1):
            for j, cell in enumerate(row, start=1):

                entries = VGroup(
                    DieFace(j, fill_color=BLUE_E),
                    DieFace(i, fill_color=RED_E),
                )
                entries.arrange(RIGHT, buff=0.1)
                entries.set_max_width(cell.get_width() * 0.7)
                entries.move_to(cell)
                cell.add(entries)
                if (i + j) not in sum_to_group:
                    sum_to_group[i + j] = VGroup()
                sum_to_group[i + j].add(entries.copy())
        self.add(grid)

        # Add sum expression
        kw = dict(t2c={"X": BLUE, "Y": RED}, font_size=60)
        exp_sum_expr = Tex(R"E[X + Y]", **kw)
        exp_sum_expr.to_corner(UR, buff=MED_LARGE_BUFF).shift(2 * LEFT)
        sum_expr = exp_sum_expr["X + Y"]
        rhs = Tex(R"= 7", **kw)
        rhs.next_to(sum_expr, RIGHT, SMALL_BUFF)
        sum_dec = rhs.make_number_changeable("7")

        self.add(sum_expr)

        # Show some random values
        pair_value_tracker = DicePairValueTracker()

        x_label = Integer(1, font_size=36, fill_color=GREY_B)
        x_label.next_to(exp_sum_expr["X"], DOWN)
        x_label.f_always.set_value(pair_value_tracker.get_x)
        y_label = Integer(1, font_size=36, fill_color=GREY_B)
        y_label.next_to(exp_sum_expr["Y"], DOWN)
        y_label.f_always.set_value(pair_value_tracker.get_y)
        sum_dec.f_always.set_value(lambda: pair_value_tracker.get_x() + pair_value_tracker.get_y())

        grid.save_state()

        def update_grid(grid):
            x = int(pair_value_tracker.get_x())
            y = int(pair_value_tracker.get_y())
            grid.restore()
            grid.set_opacity(0.25)
            grid[x - 1][y - 1].set_opacity(1)

        grid.add_updater(update_grid)

        self.add(x_label, y_label)
        self.play(
            UpdateFromFunc(pair_value_tracker, lambda m: m.set_randomly()),
            VFadeIn(rhs),
            run_time=0.5,
        )
        for _ in range(2):
            self.play(
                UpdateFromFunc(pair_value_tracker, lambda m: m.set_randomly()),
                run_time=0.5,
            )
            self.wait(0.5)

        # Add diagonal highlights
        grid.rotate(45 * DEG, about_point=ORIGIN)
        diag_highlights = VGroup()
        points = Group()
        for n, group in sum_to_group.items():
            rect = SurroundingRectangle(group, buff=0.05)
            rect.set_stroke(YELLOW, 2)
            rect.round_corners()
            diag_highlights.add(rect)
            points.add(Point(rect.get_corner(DR if n <= 7 else UR)))
        Group(grid, diag_highlights, points).rotate(-45 * DEG, about_point=ORIGIN)

        # Show sum distribution
        sum_bar_chart = self.get_sum_bar_chart(joint_distribution=[1 / 36] * 36)
        sum_bar_chart.to_corner(DR)
        axes = sum_bar_chart.axes
        bars = sum_bar_chart.bars
        cover_rect = BackgroundRectangle(grid, buff=SMALL_BUFF)
        bar_ghosts = bars.copy().fade(0.8)

        grid.clear_updaters()
        two_bar = sum_bar_chart.bars[2]
        self.play(
            FadeIn(sum_bar_chart.axes),
            FadeIn(sum_bar_chart.labels),
            FadeIn(bar_ghosts),
            FadeIn(two_bar),
            Restore(grid),
            FadeOut(x_label),
            FadeOut(y_label),
            FadeOut(rhs),
            FadeIn(cover_rect),
            FadeIn(sum_to_group[2]),
        )
        self.wait()
        for n in range(3, 13):
            sum_group = sum_to_group[n]
            self.play(
                FadeOut(sum_to_group[n - 1]),
                ShowIncreasingSubsets(sum_group, int_func=np.ceil, rate_func=linear),
                UpdateFromFunc(
                    sum_bar_chart.bars[n],
                    lambda m: m.set_height(max(len(sum_group), 1) * two_bar.get_height(), stretch=True, about_edge=DOWN)
                ),
                run_time=0.5
            )
            self.wait(0.5)
        self.play(
            FadeOut(cover_rect),
            FadeOut(sum_to_group[12]),
            FadeOut(bar_ghosts),
            grid.animate.set_opacity(0.75),
        )

        # Show expected value
        mid_line = DashedLine(axes.c2p(7, 0), axes.c2p(7, 1.2))
        mid_line.set_stroke(WHITE)
        expanded = Tex(R"E[X] + E[Y]", **kw)
        expanded.next_to(sum_expr, DOWN, buff=1.0).shift(0.2 * LEFT)
        equals = Tex(R"=", **kw).rotate(90 * DEG).move_to(VGroup(exp_sum_expr, expanded))
        indvidual_evs = VGroup(
            DecimalNumber(3.5, num_decimal_places=1, font_size=36, fill_color=GREY_B).next_to(expanded[substr], DOWN, SMALL_BUFF)
            for substr in ["E[X]", "E[Y]"]
        )
        rhs = Tex(R"= 7", **kw)
        rhs.next_to(exp_sum_expr, RIGHT, SMALL_BUFF)
        rhs.shift(0.05 * UR)

        self.play(
            ShowCreation(mid_line),
            Write(exp_sum_expr["E["]),
            Write(exp_sum_expr["]"]),
            bars.animate.set_opacity(0.5),
        )
        self.wait()
        self.play(LaggedStart(
            LaggedStart(
                (TransformFromCopy(exp_sum_expr[char][0], expanded[char][0])
                for char in "E[X]"),
                lag_ratio=0.05,
            ),
            Write(equals),
            LaggedStart(
                (TransformFromCopy(exp_sum_expr[char][0], expanded[char][-1])
                for char in "+E[Y]"),
                lag_ratio=0.05,
            ),
            lag_ratio=0.5,
            run_time=2
        ))
        self.play(
            FadeIn(indvidual_evs),
            FadeIn(rhs),
        )
        self.wait()

        # Reference correlation
        kw = dict(path_arc=-90 * DEG, buff=0.15)
        arrows = VGroup(
            Arrow(exp_sum_expr["X"].get_top(), exp_sum_expr["Y"].get_top(), **kw),
            Arrow(exp_sum_expr["Y"].get_bottom(), exp_sum_expr["X"].get_bottom(), **kw),
        )
        arrows.set_fill((BLUE, RED), 1)

        arrows.grad_dir_tracker = Point(RIGHT)

        self.play(*map(GrowArrow, arrows))
        self.play(
            Rotating(arrows.grad_dir_tracker, about_point=ORIGIN, run_time=3),
            UpdateFromFunc(arrows, lambda m: m.set_fill(gradient_direction=m.grad_dir_tracker.get_center()))
        )
        self.wait()

        # Show change to sum distribution
        new_dist = np.array([
            np.exp(-0.6 * (abs((x - y))))
            for x in range(1, 7)
            for y in range(1, 7)
        ])
        new_dist /= new_dist.sum()
        new_sum_bar_chart = self.get_sum_bar_chart(new_dist)
        new_sum_bar_chart.move_to(sum_bar_chart, DOWN)

        self.play(
            Transform(sum_bar_chart, new_sum_bar_chart),
            run_time=3
        )
        self.wait()

        # Show 3d plot
        frame = self.frame
        bars = Group(
            Cube(color=GREY_B, opacity=0.9).set_height(0.5 * cell.get_height()).move_to(cell, IN)
            for row in grid
            for cell in row
        )
        self.clear()
        self.add(grid)

        row_labels = VGroup(
            DieFace(n, fill_color=RED_E).set_height(0.5).next_to(row, LEFT)
            for n, row in enumerate(grid, start=1)
        )
        col_labels = VGroup(
            DieFace(n, fill_color=BLUE_E).set_height(0.5).next_to(cell, DOWN)
            for n, cell in enumerate(grid[0], start=1)
        )
        labels = VGroup(row_labels, col_labels)
        shift_vect = -grid.get_center()
        Group(bars, labels).shift(shift_vect)

        self.play(
            grid.animate.center(),
            FadeIn(labels, shift=shift_vect),
            FadeIn(bars, shift=shift_vect),
            frame.animate.reorient(26, 73, 0, (-0.18, -0.05, 0.11), 8.00),
            run_time=3
        )
        self.play(
            frame.animate.reorient(-24, 72, 0, (0.01, 0.00, 0.01), 8.00),
            run_time=3
        )
        self.wait()

        # Show correlation
        curr_depth = bars.get_depth()
        bars.generate_target()
        for prob, bar in zip(new_dist, bars.target):
            bar.set_depth(prob / (1 / 36), stretch=True, about_edge=IN)

        self.play(
            MoveToTarget(bars, run_time=3),
            frame.animate(run_time=5).reorient(10, 59, 0, (0.01, -0.00, 0.01)),
        )
        self.wait()

        bars.generate_target()
        bars.target.set_opacity(0.1)
        bars.target[5::6].set_opacity(0.8)
        grid.save_state()
        grid.generate_target()
        grid.target.fade(0.8)
        for row1, row2 in zip(grid.target, grid.saved_state):
            row1[-1].become(row2[-1])
        self.play(
            MoveToTarget(bars),
            MoveToTarget(grid),
            frame.animate.reorient(47, 73, 0, (-0.12, -0.04, 0.32)),
            run_time=2,
        )
        self.play(bars[-1].animate.set_color(YELLOW))
        self.wait()

        bars.generate_target()
        bars.target.set_color(GREY_B)
        bars.target.set_opacity(0.1)
        bars.target[0::6].set_opacity(0.8)
        grid.target.become(grid.saved_state)
        grid.target.fade(0.8)
        for row1, row2 in zip(grid.target, grid.saved_state):
            row1[0].become(row2[0])

        self.play(
            MoveToTarget(bars, time_span=(1.5, 3)),
            MoveToTarget(grid, time_span=(1.5, 3)),
            frame.animate.reorient(-49, 66, 0),
            run_time=3,
        )
        self.play(bars[0].animate.set_color(YELLOW))
        self.wait()
        self.play(
            Restore(grid, run_time=3),
            bars.animate(run_time=3).set_color(GREY_B).set_opacity(0.9),
            frame.animate(run_time=8).reorient(-33, 58, 0, (-0.11, 0.27, 0.45), 11.01),
        )
        self.wait()

    def get_sum_bar_chart(self, joint_distribution, width=6, height=3, max_prob=1 / 6, opacity=0.75, colors=(TEAL_E, YELLOW)):
        axes = Axes((0, 12), (0, 1), width=width, height=height)
        axes.x_axis.ticks.stretch(0, 1)
        sum_distribution = [0] * 13
        for n, prob in enumerate(joint_distribution):
            i = 1 + n // 6
            j = 1 + n % 6
            sum_distribution[i + j] += prob

        bar_width = get_norm(axes.c2p(1, 0) - axes.c2p(0, 0))
        bars = VGroup()
        for n, prob in enumerate(sum_distribution):
            bar = Rectangle(width=bar_width, height=axes.get_height() * sum_distribution[n] / max_prob)
            bar.move_to(axes.c2p(n, 0), DOWN)
            bars.add(bar)
        bars.set_fill(colors, opacity, gradient_direction=RIGHT)
        bars.set_stroke(WHITE, 1)

        labels = VGroup(
            Integer(n, font_size=24).next_to(bar, DOWN, SMALL_BUFF)
            for n, bar in enumerate(bars)
        )

        result = VGroup(axes, bars, labels)
        result.axes = axes
        result.bars = bars
        result.labels = labels

        return result
