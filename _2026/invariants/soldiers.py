from manim_imports_ext import *
from scipy.spatial.transform import Rotation, Slerp


class ClippedUpdate(UpdateFromAlphaFunc):
    def interpolate(self, alpha):
        self.update_function(self.mobject, self.rate_func(clip(alpha, 0, 1)))


class Soldiers(InteractiveScene):
    samples = 4
    plan_radius = 10
    # board_radius = 10
    board_radius = 30

    def construct(self):
        # Setup
        frame = self.frame
        frame.reorient(0, 34, 0, (0, -2.11, 0), 11.04)
        background, holes = self.get_board(radius=self.board_radius)
        self.add(background)

        # Add the grid and soldiers
        soldiers = Group(
            self.get_soldier(x, y)
            for x in range(-self.board_radius, self.board_radius + 1)
            for y in range(-self.board_radius, 0)
        ).set_z_index(5)
        soldiers.sort(lambda p: get_norm(p[:2]))
        for soldier in soldiers:
            soldier.save_state()

        hole_width = holes[0].get_width()
        hole_stroke_width = holes[0].get_stroke_width()
        for hole in holes:
            hole.set_width(1e-3)
            hole.set_stroke(width=0)
        self.add(holes)
        self.wait(0.3)

        def grow_hole(hole, a):
            hole.set_width(max(a * hole_width, 1e-3))
            hole.set_stroke(width=a * hole_stroke_width)

        self.play(self.lagged_by_distance(holes, grow_hole, run_time=5))

        for soldier in soldiers:
            soldier.shift(0.5 * OUT).set_opacity(0)
        self.add(soldiers)

        def drop_soldier(soldier, a):
            soldier.restore()
            soldier.shift((1 - a) * 0.5 * OUT)
            soldier.set_opacity(a)

        dividing_line = DashedLine(
            background.get_left(), background.get_right(), dash_length=0.2
        )
        dividing_line.set_y(-0.5).shift(0.01 * OUT)
        dividing_line.set_stroke(WHITE, 2)

        self.play(
            self.lagged_by_distance(soldiers, drop_soldier, run_time=5),
            FadeIn(dividing_line, run_time=2.5),
        )
        self.wait()

        # Label a soldier
        labeled_soldier = min(soldiers, key=lambda m: get_norm(m.get_center()[:2] - np.array([-2, -2])))
        soldier_top = self.to_fixed_frame(labeled_soldier[0].get_center() + 0.2 * OUT)
        soldier_label = Text("soldier", font_size=45)
        soldier_label.set_backstroke(BLACK, 5)
        soldier_label.move_to([soldier_top[0] + 1.5, 2.0, 0], DL)
        label_line = Line(soldier_top, soldier_label.get_corner(DL) + 0.08 * DL)
        label_line.set_stroke(WHITE, [1, 6])
        label_group = VGroup(label_line, soldier_label).fix_in_frame().set_z_index(10)

        self.play(ShowCreation(label_line), Write(soldier_label, time_span=(0.3, 1.3), stroke_color=WHITE))
        self.wait(1)
        self.play(FadeOut(label_group))

        # Show a few jumps
        self.set_camera_target_position(-36, 54, 0, (-0.95, -1.39, 0.03), 6.68)
        soldier_at = {
            (int(round(soldier.get_x())), int(round(soldier.get_y()))): soldier
            for soldier in soldiers
        }
        jumps = self.plan_jumps(n_jumps=20, seed=1)
        arrow_index = 10
        arrow_xs = np.linspace(-self.board_radius + 1, self.board_radius - 1, max(2, int(round(self.board_radius / 1.25))))
        forward_arrows = self.get_forward_arrows(dividing_line.get_y(), arrow_xs)
        row_rects = self.get_row_rectangles(background).shift(OUT * 0.01)
        farthest_row = -1

        def update_row_highlight(highlight):
            if farthest_row < 0:
                highlight.set_stroke(opacity=0)
                return
            rect = row_rects[farthest_row]
            highlight.match_points(rect)
            highlight.set_stroke(YELLOW, 3, opacity=clip(rect.get_fill_opacity() / row_rects.max_opacity, 0, 1))

        row_highlight = VMobject().set_fill(opacity=0).set_z_index(-1)
        row_highlight.add_updater(update_row_highlight)

        for index, (start, over, end) in enumerate(jumps):
            if index == arrow_index:
                self.add(forward_arrows, row_rects, row_highlight)
            jumper = soldier_at.pop(start)
            jumped = soldier_at.pop(over)
            soldier_at[end] = jumper
            if index == 0:
                self.play(self.arc_soldier_jump(jumper, jumped, run_time=3, time_traced=1.5))
                self.wait(2)
                self.play(jumped.animate.set_color(RED))
                self.wait(1.5)
                self.play(FadeOut(jumped))
                self.set_camera_target_position(35, 53, 0, (0.53, -0.31, 0.06), 7.73, drift_time=20)
            else:
                jump_time = 0.7
                self.play(
                    self.arc_soldier_jump(jumper, jumped, run_time=jump_time, time_traced=jump_time),
                    Succession(
                        jumped.animate.set_color(RED),
                        FadeOut(jumped),
                        run_time=jump_time
                    ),
                )
            farthest_row = max(farthest_row, end[1])
        self.remove(forward_arrows)
        self.wait(2)

        # Restore the pegs and the camera position
        lower_spots = [
            (x, y)
            for x in range(-self.board_radius, self.board_radius + 1)
            for y in range(-self.board_radius, 0)
        ]
        empty_spots = [spot for spot in lower_spots if spot not in soldier_at]
        upper_positions = sorted((pos for pos in soldier_at if pos[1] >= 0), key=lambda p: p[0])

        restore_items = []
        for pos in upper_positions:
            soldier = soldier_at.pop(pos)
            spot = min(empty_spots, key=lambda e: (e[0] - pos[0]) ** 2 + (e[1] - pos[1]) ** 2)
            empty_spots.remove(spot)
            soldier_at[spot] = soldier
            restore_items.append((spot[0], self.lift_soldier_to(soldier, spot)))

        for spot in empty_spots:
            new_soldier = self.get_soldier(*spot).set_z_index(5)
            soldiers.add(new_soldier)
            soldier_at[spot] = new_soldier
            restore_items.append((spot[0], FadeIn(new_soldier, shift=0.5 * IN)))

        restore_items.sort(key=lambda item: item[0])
        lag_ratio = 0.08
        restore_time = 3
        self.set_camera_target_position(0, 34, 0, (0, -2.11, 0), 11.04, drift_time=restore_time)
        row_highlight.clear_updaters()
        self.play(
            LaggedStart(*(anim for _, anim in restore_items), lag_ratio=lag_ratio),
            FadeOut(row_highlight),
            run_time=restore_time
        )
        self.wait()

        # Highlight two cells and show the distance between them
        def get_hole(x, y):
            return min(holes, key=lambda h: get_norm(h.get_center()[:2] - np.array([x, y])))

        point_a = np.array([-4, -2, 0.02])
        point_b = np.array([3, 3, 0.02])
        corner = np.array([point_b[0], point_a[1], 0.02])
        hole_a = get_hole(*point_a[:2])
        hole_b = get_hole(*point_b[:2])
        kept_holes = {id(hole_a), id(hole_b)}
        faded_holes = VGroup(*(hole for hole in holes if id(hole) not in kept_holes))
        active_soldiers = Group(*soldier_at.values())
        dimmed = [faded_holes, row_rects]
        for hole in (hole_a, hole_b):
            hole.save_state()

        x_line = DashedLine(point_a, corner, dash_length=0.15).set_stroke(YELLOW, 4)
        y_line = DashedLine(corner, point_b, dash_length=0.15).set_stroke(GREEN, 4)
        x_label = Tex("x", font_size=60).set_color(YELLOW).next_to(x_line, DOWN, buff=0.2)
        y_label = Tex("y", font_size=60).set_color(GREEN).next_to(y_line, RIGHT, buff=0.2)
        distance_marks = VGroup(x_line, y_line, x_label, y_label).set_z_index(6)

        dist_equation = Tex(R"\text{dist} = |x| + |y|", font_size=90).set_backstroke(BLACK, 4)
        dist_equation["x"][-1].set_fill(YELLOW)
        dist_equation["y"][0].set_fill(GREEN)
        dist_equation.shift(UP * 2 + LEFT * 1.5).fix_in_frame().set_z_index(10)

        self.play(
            active_soldiers.animate.set_opacity(0),
            *(mob.animate.set_opacity(0.3) for mob in dimmed),
            dividing_line.animate.set_stroke(opacity=0.3),
            hole_a.animate.set_stroke(width=4),
            hole_b.animate.set_stroke(width=4),
        )
        self.play(
            ShowCreation(x_line, time_span=(0, 1.25)),
            Write(x_label, time_span=(0, 1.25)),
            ShowCreation(y_line, time_span=(1.25, 2.5)),
            Write(y_label, time_span=(1.25, 2.5)),
            Write(dist_equation, stroke_color=WHITE, run_time=2.5),
        )
        self.wait(2)
        self.play(
            FadeOut(distance_marks),
            FadeOut(dist_equation),
            active_soldiers.animate.set_opacity(1),
            *(mob.animate.set_opacity(1) for mob in dimmed),
            dividing_line.animate.set_stroke(opacity=1),
            hole_a.animate.restore(),
            hole_b.animate.restore(),
        )

        # Mark the target and its unreachable rows
        target = np.array([0, 4, 0])
        target_radius = 0.3
        target_circle = self.get_archery_target(outer_radius=target_radius)
        target_circle.move_to(target + 0.02 * OUT).set_z_index(6)
        self.play(FadeIn(target_circle, shift=0.1 * IN))
        self.play(row_rects[target[1]:].animate.set_fill(RED))
        self.wait()

        # Show the correct weights
        weight_radius = min(self.board_radius, 12)
        weight_labels = VGroup()
        for x in range(-weight_radius, weight_radius + 1):
            for y in range(-weight_radius, weight_radius + 1):
                d = abs(x - target[0]) + abs(y - target[1])
                label = Tex(f"\\varphi^{{{-d}}}", font_size=20)
                label_offset = target_radius if (x, y) == tuple(target[:2]) else 0.12
                label.next_to(np.array([x, y, 0]) + label_offset * RIGHT, RIGHT, buff=0.05)
                label.shift(0.03 * OUT).apply_depth_test()
                weight_labels.add(label)
        weight_labels.sort(lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1]))
        weight_labels.set_z_index(6)
        self.play(FadeIn(weight_labels, run_time=1.5))
        self.wait(3)
        golden_ratio_text = Tex(R"\varphi = \frac{1 + \sqrt{5}}{2}")
        rect = BackgroundRectangle(golden_ratio_text, buff=0.3).round_corners(0.2)
        VGroup(rect, golden_ratio_text).fix_in_frame().to_corner(UL, buff=0.8)
        self.play(frame.animate(run_time=2).reorient(0, 27, 0, (0.05, 0.19, 1.51), 3.49))
        self.play(FadeIn(rect), Write(golden_ratio_text))
        self.wait(2)
        self.remove(weight_labels, golden_ratio_text, rect)

        # Zoom in on 3 lattice points
        lattice_points = [(-2, -2), (-2, -1), (-2, 0)]
        back_soldier, middle_soldier = (soldier_at[point] for point in lattice_points[:2])
        other_soldiers = Group(*(
            soldier for point, soldier in soldier_at.items() if point not in lattice_points[:2]
        ))
        lattice_holes = [get_hole(*point) for point in lattice_points]
        lattice_hole_ids = {id(hole) for hole in lattice_holes}
        other_holes = VGroup(*(hole for hole in holes if id(hole) not in lattice_hole_ids))
        hole_colors = [hole.get_stroke_color() for hole in lattice_holes]
        highlight_width = 9

        self.play(
            frame.animate.reorient(65, 56, 0, (0.23, 0.21, 1.08), 5.37),
            other_soldiers.animate.set_opacity(0),
            row_rects.animate.set_opacity(0.1),
            other_holes.animate.set_opacity(0.3),
            dividing_line.animate.set_stroke(opacity=0.3),
            run_time=2
        )

        # Step through the holes and do the jump
        def reset_hole(index):
            lattice_holes[index].set_stroke(hole_colors[index], hole_stroke_width)

        def highlight_holes(colors, keep_last=True):
            for index, color in enumerate(colors):
                lattice_holes[index].set_stroke(color, highlight_width)
                if index < len(colors) - 1 or not keep_last:
                    self.wait(0.6)
                    reset_hole(index)

        highlight_holes([PURE_GREEN, PURE_GREEN, PURE_RED])
        soldier_at.pop(lattice_points[0])
        soldier_at.pop(lattice_points[1])
        soldier_at[lattice_points[2]] = back_soldier
        ghost_opacity = 0.2
        back_ghost = back_soldier.copy().set_opacity(ghost_opacity)
        self.play(
            lattice_holes[2].animate.set_stroke(hole_colors[2], hole_stroke_width),
            self.arc_soldier_jump(back_soldier, middle_soldier, run_time=1.5, time_traced=1.5),
            FadeIn(back_ghost),
            Succession(
                middle_soldier.animate.set_color(RED),
                middle_soldier.animate.set_color(RED).set_opacity(ghost_opacity),
                run_time=1
            ),
        )
        self.wait(0.5)
        highlight_holes([PURE_RED, PURE_RED, PURE_GREEN])

        # Label the distances to the target
        camera_to_world = frame.get_inverse_camera_rotation_matrix().T
        distance_labels = VGroup()
        for point, text in zip(reversed(lattice_points), ["d", "d + 1", "d + 2"]):
            label = Tex(text, font_size=30)
            label.apply_matrix(camera_to_world, about_point=label.get_center())
            label.move_to(np.array([*point, 0]) + (0.7 if text == "d" else 0.7) * OUT)
            distance_labels.add(label)
        distance_labels.set_z_index(10)
        self.play(LaggedStart(
            *(FadeIn(label, shift=0.1 * OUT) for label in distance_labels),
            lag_ratio=1.1
        ))
        self.wait(3)

        # Guess a weight of (1/2)^d
        half_weight_labels = VGroup()
        exponent_parts = []
        base_parts = []
        for point, exponent in zip(reversed(lattice_points), ["d", "d + 1", "d + 2"]):
            label = Tex(Rf"\left(\tfrac{{1}}{{2}}\right)^{{{exponent}}}", font_size=20)
            label.next_to(np.array([*point, 0]) + 0.12 * RIGHT, RIGHT, buff=0.05)
            label.shift(0.03 * OUT)
            half_weight_labels.add(label)
            glyphs = sorted(label.family_members_with_points(), key=lambda m: m.get_x())
            n_exponent = len(exponent.replace(" ", ""))
            exponent_parts.append(VGroup(*glyphs[-n_exponent:]))
            base_parts.append(VGroup(*glyphs[:-n_exponent]))
        half_weight_labels.set_z_index(10)

        self.play(
            frame.animate.reorient(-1, 45, 0, (-1.09, -0.17, 0.41), 5.37),
            lattice_holes[2].animate.set_stroke(hole_colors[2], hole_stroke_width),
            *(ReplacementTransform(label, part) for label, part in zip(distance_labels, exponent_parts)),
            *(FadeIn(part, time_span=(1, 2)) for part in base_parts),
            run_time=2
        )
        self.remove(*exponent_parts, *base_parts)
        self.add(half_weight_labels)
        self.wait()

        # Show the weights graphically
        max_prism_distance = 20
        prism_height_scale = 3
        min_prism_height = 1 / 768
        prisms = Group()
        for x in range(-self.board_radius, self.board_radius + 1):
            for y in range(-self.board_radius, self.board_radius + 1):
                d = abs(x - target[0]) + abs(y - target[1])
                if d > max_prism_distance:
                    continue
                height = prism_height_scale * max(0.5 ** d, min_prism_height)
                prism = Prism(1, 1, height)
                prism.set_color(GREY).set_opacity(0.6)
                prism.move_to(np.array([x, y, 0.01]), IN)
                prisms.add(prism)
        prisms.sort(lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1]))

        max_fraction_distance = 20
        prism_fractions = VGroup()
        for prism in prisms:
            d = int(round(abs(prism.get_x() - target[0]) + abs(prism.get_y() - target[1])))
            if d > max_fraction_distance:
                continue
            fraction_size = max(10, 40 * 0.9 ** d)
            fraction = Tex("1" if d == 0 else Rf"\frac{{1}}{{{2 ** d}}}", font_size=fraction_size)
            fraction.move_to(prism.get_zenith() + 0.05 * OUT)
            if prism.get_y() > target[1]:
                fraction.apply_depth_test()
            prism_fractions.add(fraction)
        prism_fractions.set_z_index(10)

        target_circle.apply_depth_test()
        self.play(
            FadeOut(half_weight_labels),
            back_soldier.animate.set_opacity(0),
            back_ghost.animate.set_opacity(0),
            middle_soldier.animate.set_opacity(0),
            other_holes.animate.set_opacity(1),
            dividing_line.animate.set_stroke(opacity=1),
            self.lagged_by_ring(prisms, lambda prism: GrowFromEdge(prism, IN), target, run_time=5),
            self.lagged_by_ring(prism_fractions, lambda fraction: FadeIn(fraction, shift=0.3 * IN), target, run_time=5),
            frame.animate(run_time=3).reorient(-10, 28, 0, (-0.24, 1.63, 1.71), 7.73),
            FadeOut(target_circle, time_span=(1, 2))
        )
        self.wait()

        # Pan the camera around
        self.play(frame.animate.reorient(44, 50, 0, (1.47, 2.05, 0.61), 7.17), run_time=5)

        # Go back to the example with 3 pegs
        target_circle.deactivate_depth_test()
        self.play(
            FadeOut(prisms),
            FadeOut(prism_fractions),
            FadeIn(half_weight_labels),
            back_soldier.animate.set_opacity(1),
            back_ghost.animate.set_opacity(ghost_opacity),
            middle_soldier.animate.set_opacity(ghost_opacity),
            other_holes.animate.set_opacity(0.3),
            dividing_line.animate.set_stroke(opacity=0.3),
            frame.animate.reorient(-1, 45, 0, (-1.09, -0.17, 0.41), 5.37),
            FadeIn(target_circle),
            run_time=2
        )
        self.wait()

        # Show the implied equation using the guess for the weights
        eq_font_size = 48
        eq_scale = eq_font_size / 40
        peg_screen_point = self.to_fixed_frame(np.array([*lattice_points[1], 0]))
        exponents = ["d", "d + 1", "d + 2"]
        weight_points = list(reversed(lattice_points))

        def get_algebra_tex(tex):
            return Tex(tex, font_size=eq_font_size).set_backstroke(BLACK, 8).fix_in_frame().set_z_index(10)

        def get_weight_labels(tex_template, label_exponents=exponents):
            labels = VGroup()
            for point, exponent in zip(weight_points, label_exponents):
                label = Tex(tex_template.replace("EXP", exponent), font_size=20)
                label.next_to(np.array([*point, 0]) + 0.12 * RIGHT, RIGHT, buff=0.05)
                label.shift(0.03 * OUT)
                labels.add(label)
            return labels.set_z_index(10)

        half_eq = get_algebra_tex(
            R"\left(\frac{1}{2}\right)^{d} = \left(\frac{1}{2}\right)^{d + 1} + \left(\frac{1}{2}\right)^{d + 2}"
        )
        half_eq.move_to([peg_screen_point[0] + 1.7, peg_screen_point[1] + 2.0, 0], LEFT)
        half_glyphs = half_eq.family_members_with_points()
        assert len(half_glyphs) == 24, f"Expected 24 glyphs, found {len(half_glyphs)}"
        half_terms = [VGroup(*half_glyphs[0:6]), VGroup(*half_glyphs[7:15]), VGroup(*half_glyphs[16:24])]
        half_eq_sign, half_plus = half_glyphs[6], half_glyphs[15]
        for term in half_terms:
            term.set_z_index(10)

        weight_copies = []
        for label, term in zip(half_weight_labels, half_terms):
            projected_label = label.copy()
            projected_label.apply_function(self.to_fixed_frame)
            label_glyphs = projected_label.family_members_with_points()
            assert len(label_glyphs) == len(term), f"Expected {len(term)} glyphs, found {len(label_glyphs)}"
            weight_copy = VGroup()
            for label_glyph, term_glyph in zip(label_glyphs, term):
                start_glyph = term_glyph.copy()
                start_glyph.replace(label_glyph, stretch=True)
                start_glyph.set_backstroke(BLACK, 0)
                weight_copy.add(start_glyph)
            weight_copies.append(weight_copy.set_z_index(10))

        self.play(
            *(ReplacementTransform(weight_copy, term, time_span=(0, 2)) for weight_copy, term in zip(weight_copies, half_terms)),
            FadeIn(VGroup(half_eq_sign, half_plus).set_z_index(10), time_span=(1.5, 2.5)),
            run_time=2.5
        )
        self.add(half_eq)
        self.wait(2)

        # It's not actually true
        neq_slash = Line(0.18 * UP + 0.08 * RIGHT, 0.18 * DOWN + 0.08 * LEFT)
        neq_slash.scale(eq_scale)
        neq_slash.move_to(half_eq_sign).set_stroke(RED, 5).fix_in_frame().set_z_index(11)
        self.play(ShowCreation(neq_slash))
        self.wait()

        # Swap the guess of 1/2 for an unknown x
        x_eq = get_algebra_tex(R"x^{d} = x^{d + 1} + x^{d + 2}")
        x_glyphs = self.get_sorted_glyphs(x_eq, 12)
        x_eq.align_to(half_eq, LEFT)
        x_eq.shift((half_eq_sign.get_y() - x_glyphs[2].get_y()) * UP)
        x_terms = [VGroup(*x_glyphs[0:2]), VGroup(*x_glyphs[3:7]), VGroup(*x_glyphs[8:12])]
        x_weight_labels = get_weight_labels("x^{EXP}")

        half_label_glyphs = [self.get_sorted_glyphs(label) for label in half_weight_labels]
        x_label_glyphs = [self.get_sorted_glyphs(label) for label in x_weight_labels]
        self.play(
            *(FadeOut(VGroup(*half_term[:5]).set_z_index(10)) for half_term in half_terms),
            *(FadeOut(VGroup(*glyphs[:5]).set_z_index(10)) for glyphs in half_label_glyphs),
            LaggedStart(*(FadeIn(x_term[0]) for x_term in x_terms), lag_ratio=0.3),
            LaggedStart(*(FadeIn(glyphs[0]) for glyphs in x_label_glyphs), lag_ratio=0.3),
            LaggedStart(
                ReplacementTransform(VGroup(*half_terms[0][5:]).set_z_index(10), VGroup(*x_terms[0][1:]).set_z_index(10)),
                ReplacementTransform(half_eq_sign, x_glyphs[2]),
                ReplacementTransform(VGroup(*half_terms[1][5:]).set_z_index(10), VGroup(*x_terms[1][1:]).set_z_index(10)),
                ReplacementTransform(half_plus, x_glyphs[7]),
                ReplacementTransform(VGroup(*half_terms[2][5:]).set_z_index(10), VGroup(*x_terms[2][1:]).set_z_index(10)),
                lag_ratio=0.1,
            ),
            LaggedStart(
                *(
                    ReplacementTransform(VGroup(*old[5:]).set_z_index(10), VGroup(*new[1:]).set_z_index(10))
                    for old, new in zip(half_label_glyphs, x_label_glyphs)
                ),
                lag_ratio=0.1,
            ),
            FadeOut(neq_slash),
            run_time=1.5
        )
        self.add(x_eq, x_weight_labels)
        self.wait()

        # Copy the equation down and divide through by x^d
        x_eq2 = x_eq.copy().shift(DOWN * 0.9)
        self.play(TransformFromCopy(x_eq, x_eq2))
        self.wait()

        x2_glyphs = self.get_sorted_glyphs(x_eq2, 12)
        numerators = [VGroup(*x2_glyphs[0:2]), VGroup(*x2_glyphs[3:7]), VGroup(*x2_glyphs[8:12])]
        for numerator in numerators:
            numerator.set_z_index(10)
        x2_eq_sign, x2_plus = x2_glyphs[2], x2_glyphs[7]
        axis_y = x2_eq_sign.get_y()
        bar_y = x2_glyphs[0].get_bottom()[1] - 0.1

        fraction_bars = VGroup()
        denominators = VGroup()
        for numerator in numerators:
            denominator = get_algebra_tex("x^{d}")
            bar = Line(LEFT, RIGHT).set_width(max(numerator.get_width(), denominator.get_width()) + 0.1)
            bar.move_to([numerator.get_x(), bar_y, 0])
            bar.set_stroke(WHITE, 2.5).fix_in_frame().set_z_index(10)
            denominator.next_to(bar, DOWN, buff=0.1)
            fraction_bars.add(bar)
            denominators.add(denominator)

        self.play(
            LaggedStart(*(GrowFromCenter(bar) for bar in fraction_bars), lag_ratio=0.25),
            LaggedStart(*(Write(denominator, stroke_color=WHITE) for denominator in denominators), lag_ratio=0.25)
        )
        self.wait()

        # Simplify to 1 = x + x^2
        simple_eq = get_algebra_tex(R"1 = x + x^{2}")
        simple_glyphs = self.get_sorted_glyphs(simple_eq, 6)
        simple_eq.align_to(x_eq2, LEFT)
        simple_eq.shift((axis_y - simple_glyphs[1].get_y()) * UP)

        one_glyph = simple_glyphs[0].copy()
        one_glyph.align_to(numerators[0][0], DOWN).set_x(numerators[0].get_x())
        one_glyph_copy = one_glyph.copy()
        squared_position = numerators[2][0].get_center() + (simple_glyphs[5].get_center() - simple_glyphs[4].get_center())
        self.play(
            LaggedStart(
                AnimationGroup(
                    FadeOut(VGroup(fraction_bars[0], denominators[0])),
                    ReplacementTransform(numerators[0][0], one_glyph),
                    ReplacementTransform(numerators[0][1], one_glyph_copy),
                ),
                AnimationGroup(
                    FadeOut(VGroup(fraction_bars[1], denominators[1])),
                    FadeOut(numerators[1][1:]),
                ),
                AnimationGroup(
                    FadeOut(VGroup(fraction_bars[2], denominators[2])),
                    FadeOut(numerators[2][1:3]),
                    numerators[2][3].animate.move_to(squared_position),
                ),
                lag_ratio=0.2,
            ),
            run_time=1.5
        )
        self.remove(one_glyph_copy)
        self.wait(0.3)
        self.play(
            ReplacementTransform(one_glyph, simple_glyphs[0]),
            ReplacementTransform(x2_eq_sign, simple_glyphs[1]),
            ReplacementTransform(numerators[1][0], simple_glyphs[2]),
            ReplacementTransform(x2_plus, simple_glyphs[3]),
            ReplacementTransform(numerators[2][0], simple_glyphs[4]),
            ReplacementTransform(numerators[2][3], simple_glyphs[5]),
        )
        self.add(simple_eq)
        self.wait()

        # Hop everything over to get a quadratic
        quadratic = get_algebra_tex(R"x^{2} + x - 1 = 0")
        quad_glyphs = self.get_sorted_glyphs(quadratic, 8)
        quadratic.align_to(simple_eq, LEFT)
        quadratic.shift((axis_y - 0.9 - quad_glyphs[6].get_y()) * UP)

        self.play(
            TransformFromCopy(
                VGroup(simple_glyphs[4], simple_glyphs[5], simple_glyphs[3], simple_glyphs[2]).set_z_index(10),
                VGroup(*quad_glyphs[0:4]).set_z_index(10),
                path_arc=PI * 0.3,
            ),
            TransformFromCopy(simple_glyphs[0], quad_glyphs[5]),
            TransformFromCopy(simple_glyphs[1], quad_glyphs[6]),
            FadeIn(quad_glyphs[4]),
            FadeIn(quad_glyphs[7]),
            run_time=1.5
        )
        self.add(quadratic)
        self.wait()

        # Bring up the quadratic formula where the solutions will go
        def place_like_solution(tex):
            reference = get_algebra_tex(R"x = \frac{-1 + \sqrt{5}}{2} = \frac{1}{\varphi}")
            reference.next_to(quadratic, DOWN, buff=0.7).align_to(quadratic, LEFT)
            tex.align_to(quadratic, LEFT)
            tex.shift((self.get_sorted_glyphs(reference)[1].get_y() - self.get_sorted_glyphs(tex)[1].get_y()) * UP)
            return tex

        formula = place_like_solution(self.merge_radicals(get_algebra_tex(R"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}")))
        f_lhs, f_bar, f_num, f_den = self.split_fraction_glyphs(formula.family_members_with_points())
        assert len(f_num) == 10 and len(f_den) == 2, f"Unexpected formula glyphs: {len(f_num)}, {len(f_den)}"
        self.play(Write(formula, stroke_color=WHITE, run_time=1.5))
        self.wait()

        # Plug in a, b and c
        a_term, b_term, c_term = VGroup(*quad_glyphs[0:2]), VGroup(quad_glyphs[3]), VGroup(*quad_glyphs[4:6])
        f_a, f_b, f_c = [f_num[8], f_den[1]], [f_num[1], f_num[4]], [f_num[9]]
        plugged = place_like_solution(self.merge_radicals(get_algebra_tex(R"x = \frac{-1 \pm \sqrt{1^2 - 4(1)(-1)}}{2(1)}")))
        p_lhs, p_bar, p_num, p_den = self.split_fraction_glyphs(plugged.family_members_with_points())
        assert len(p_num) == 15 and len(p_den) == 4, f"Unexpected plugged glyphs: {len(p_num)}, {len(p_den)}"
        p_a, p_b, p_c = [p_num[9], p_den[2]], [p_num[1], p_num[4]], [p_num[12], p_num[13]]
        p_parens = [p_num[8], p_num[10], p_num[11], p_num[14], p_den[1], p_den[3]]

        def fly_from_term(glyph, term):
            glyph.save_state()
            glyph.move_to(term).set_opacity(0)
            return Restore(glyph, path_arc=-PI / 4)

        kept_pairs = [
            (f_lhs[0], p_lhs[0]), (f_lhs[1], p_lhs[1]), (f_bar, p_bar), (f_den[0], p_den[0]),
            *((f_num[i], p_num[i]) for i in (0, 2, 5, 6, 7)),
        ]
        self.play(
            *(ReplacementTransform(old, new) for old, new in kept_pairs),
            self.slide_radical(f_num[3], p_num[3]),
            *(FadeOut(letter, shift=0.2 * UP) for letter in [*f_a, *f_b, *f_c]),
            *(fly_from_term(glyph, a_term) for glyph in p_a),
            *(fly_from_term(glyph, b_term) for glyph in p_b),
            TransformFromCopy(c_term, VGroup(*p_c), path_arc=-PI / 4),
            *(FadeIn(paren) for paren in p_parens),
            run_time=2
        )
        self.remove(f_num[3])
        self.add(plugged)
        self.wait()

        # Simplify under the square root
        simplified = place_like_solution(self.merge_radicals(get_algebra_tex(R"x = \frac{-1 \pm \sqrt{5}}{2}")))
        s_lhs, s_bar, s_num, s_den = self.split_fraction_glyphs(simplified.family_members_with_points())
        assert len(s_num) == 5 and len(s_den) == 1, f"Unexpected simplified glyphs: {len(s_num)}, {len(s_den)}"
        self.play(
            *(
                ReplacementTransform(old, new)
                for old, new in [(p_lhs[0], s_lhs[0]), (p_lhs[1], s_lhs[1]), (p_bar, s_bar), (p_den[0], s_den[0]), *zip(p_num[:3], s_num[:3])]
            ),
            self.slide_radical(p_num[3], s_num[3]),
            *(glyph.animate.move_to(s_num[4]).set_opacity(0) for glyph in p_num[4:]),
            FadeOut(VGroup(*p_den[1:])),
            FadeIn(s_num[4], time_span=(0.5, 1.5)),
            run_time=1.5
        )
        self.remove(*p_num[3:])
        self.add(simplified)
        self.wait()

        # Split into the positive and negative roots
        solution = get_algebra_tex(R"x = \frac{-1 + \sqrt{5}}{2} = \frac{1}{\varphi}")
        solution.next_to(quadratic, DOWN, buff=0.7).align_to(quadratic, LEFT)
        self.merge_radicals(solution)
        solution_glyphs = self.get_sorted_glyphs(solution)
        positive_root = VGroup(*solution_glyphs[:-4]).set_z_index(10).set_backstroke(BLACK, 8)
        golden_ratio = VGroup(*solution_glyphs[-4:]).set_z_index(10).set_backstroke(BLACK, 8)
        other_root = get_algebra_tex(R"\text{or} \ \frac{-1 - \sqrt{5}}{2}")
        self.merge_radicals(other_root)
        other_root.next_to(positive_root, RIGHT, buff=0.35)

        r_lhs, r_bar, r_num, r_den = self.split_fraction_glyphs(positive_root)
        o_lhs, o_bar, o_num, o_den = self.split_fraction_glyphs(other_root.family_members_with_points())
        plus_minus = s_num[2]
        plus_part, minus_part = self.split_plus_minus(plus_minus, r_num[2], o_num[2])
        self.remove(plus_minus)
        self.add(plus_part, minus_part)
        self.play(
            *(
                ReplacementTransform(old, new)
                for old, new in [
                    (s_lhs[0], r_lhs[0]), (s_lhs[1], r_lhs[1]), (s_bar, r_bar), (s_den[0], r_den[0]),
                    (plus_part, r_num[2]), *((s_num[i], r_num[i]) for i in (0, 1, 3, 4)),
                ]
            ),
            *(
                TransformFromCopy(old, new)
                for old, new in [(s_bar, o_bar), (s_den[0], o_den[0]), *((s_num[i], o_num[i]) for i in (0, 1, 3, 4))]
            ),
            ReplacementTransform(minus_part, o_num[2]),
            FadeIn(VGroup(*o_lhs), time_span=(0.5, 1.5)),
            run_time=1.5
        )
        self.wait()

        # Keep the positive root and recognize 1 / phi
        self.play(FadeOut(other_root))
        self.play(Write(golden_ratio))
        self.add(solution)
        self.wait(2)

        # Rewrite the weights in terms of phi
        inv_phi_weight_labels = get_weight_labels(R"\left(\tfrac{1}{\varphi}\right)^{EXP}")
        x_label_glyphs = [self.get_sorted_glyphs(label) for label in x_weight_labels]
        inv_phi_label_glyphs = [self.get_sorted_glyphs(label) for label in inv_phi_weight_labels]
        self.play(
            FadeOut(VGroup(x_eq, simple_eq, quadratic, solution)),
            *(FadeOut(glyphs[0]) for glyphs in x_label_glyphs),
            LaggedStart(*(FadeIn(VGroup(*glyphs[:5]).set_z_index(10)) for glyphs in inv_phi_label_glyphs), lag_ratio=0.3, time_span=(0.35, 1.3)),
            LaggedStart(
                *(
                    ReplacementTransform(VGroup(*old[1:]).set_z_index(10), VGroup(*new[5:]).set_z_index(10))
                    for old, new in zip(x_label_glyphs, inv_phi_label_glyphs)
                ),
                lag_ratio=0.1,
            ),
            run_time=1.5
        )
        self.add(inv_phi_weight_labels)
        self.wait()

        phi_weight_labels = get_weight_labels(
            R"\varphi^{-EXP}", [exponent if exponent == "d" else f"({exponent})" for exponent in exponents]
        )
        phi_anims = []
        for old_label, new_label in zip(inv_phi_weight_labels, phi_weight_labels):
            old_glyphs = self.get_sorted_glyphs(old_label)
            new_glyphs = self.get_sorted_glyphs(new_label)
            inner_glyphs = old_glyphs[1:4]
            phi_glyph = min(inner_glyphs, key=lambda m: m.get_y())
            dropped = [old_glyphs[0], old_glyphs[4], *(m for m in inner_glyphs if m is not phi_glyph)]
            old_exponent = old_glyphs[5:]
            if len(old_exponent) == 1:
                new_exponent = new_glyphs[2:3]
                new_parens = []
            else:
                new_exponent = new_glyphs[3:3 + len(old_exponent)]
                new_parens = [new_glyphs[2], new_glyphs[-1]]

            start_phi = new_glyphs[0].copy()
            start_phi.replace(phi_glyph, stretch=True)
            self.remove(phi_glyph)
            self.add(start_phi)

            phi_anims += [
                FadeOut(VGroup(*dropped).set_z_index(10)),
                ReplacementTransform(start_phi, new_glyphs[0]),
                ReplacementTransform(VGroup(*old_exponent).set_z_index(10), VGroup(*new_exponent).set_z_index(10)),
                FadeIn(new_glyphs[1], shift=0.1 * RIGHT),
                *(FadeIn(paren) for paren in new_parens),
            ]
        self.play(*phi_anims, run_time=1.5)
        self.add(phi_weight_labels)
        self.wait(2)

        # Show the weights across the whole board
        phi = (1 + math.sqrt(5)) / 2
        weight_prism_opacity = 0.6

        def get_weight_prism(point, amount=1):
            d = abs(point[0] - target[0]) + abs(point[1] - target[1])
            prism = Prism(1, 1, max(amount * prism_height_scale * max(phi ** -d, min_prism_height), 1e-4))
            prism.set_color(GREY).set_opacity(amount * weight_prism_opacity)
            prism.move_to(np.array([point[0], point[1], 0.01]), IN)
            prism.set_z_index(7)
            return prism

        def morph_weight_prism(prism, point, grow, start_time, end_time, total_time):
            def update(mob, alpha):
                sub_alpha = smooth(clip((alpha * total_time - start_time) / (end_time - start_time), 0, 1))
                mob.become(get_weight_prism(point, sub_alpha if grow else 1 - sub_alpha))

            return ClippedUpdate(prism, update, run_time=total_time, rate_func=linear)

        prism_at = {
            (x, y): get_weight_prism((x, y))
            for x in range(-self.board_radius, self.board_radius + 1)
            for y in range(-self.board_radius, self.board_radius + 1)
        }
        phi_prisms = Group(*prism_at.values())
        phi_prisms.sort(lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1]))

        top_label_at = {}
        for point, prism in prism_at.items():
            d = abs(point[0] - target[0]) + abs(point[1] - target[1])
            if d > max_fraction_distance:
                continue
            top_label = Tex(f"{phi ** -d:.2f}", font_size=max(10, 40 * 0.9 ** d))
            top_label.move_to(prism.get_zenith() + 0.05 * OUT)
            if point[1] > target[1]:
                top_label.apply_depth_test()
            top_label_at[point] = top_label
        top_labels = VGroup(*top_label_at.values()).set_z_index(10)
        lattice_top_labels = [top_label_at[point] for point in weight_points]
        other_top_labels = VGroup(*(label for point, label in top_label_at.items() if point not in weight_points))
        other_top_labels.sort(lambda p: abs(p[0] - target[0]) + abs(p[1] - target[1]))

        target_circle.apply_depth_test()
        self.play(
            frame.animate(time_span=(0, 1.5)).reorient(0, 33, 0, (-0.02, -0.80, 0.88), 11.04),
            *(FadeTransform(old, new, time_span=(0, 1)) for old, new in zip(phi_weight_labels, lattice_top_labels)),
            self.lagged_by_ring(phi_prisms, lambda prism: GrowFromEdge(prism, IN), target),
            self.lagged_by_ring(other_top_labels, lambda label: FadeIn(label, shift=0.3 * IN), target),
            other_soldiers.animate.set_opacity(1),
            back_ghost.animate.set_opacity(1),
            middle_soldier.animate.set_color(GREY_B).set_opacity(1),
            FadeOut(back_soldier),
            other_holes.animate.set_opacity(1),
            dividing_line.animate.set_stroke(opacity=1),
            row_rects.animate.set_opacity(1),
            FadeOut(target_circle, time_span=(1, 2)),
            run_time=6
        )
        soldiers.remove(back_soldier)
        soldiers.add(back_ghost)
        soldier_at.pop(lattice_points[2])
        soldier_at[lattice_points[0]] = back_ghost
        soldier_at[lattice_points[1]] = middle_soldier

        # Pan around the weights
        self.set_camera_target_position(-21, 45, 0, (-0.75, 0.14, 1.47), 11.04, drift_time=4)
        self.wait(4)
        self.set_camera_target_position(23, 49, 0, (0.99, 0.15, 0.61), 11.04, drift_time=4)
        self.wait(4)

        # Keep only the weights under the soldiers
        empty_points = [point for point in prism_at if point not in soldier_at]
        target_circle.deactivate_depth_test()
        self.play(
            frame.animate.reorient(0, 33, 0, (-0.02, -0.80, 0.88), 11.04),
            FadeOut(top_labels),
            FadeOut(Group(*(prism_at.pop(point) for point in empty_points))),
            FadeIn(target_circle),
            run_time=2
        )

        # Hop toward the target as the weights update
        self.set_camera_target_position(-145, 55, 0, (-1.93, 0.13, -0.13), 8.84, drift_time=14, rotate=True)
        hop_jumps = self.plan_jumps(n_jumps=14, seed=3) + [
            ((2, -5), (1, -5), (0, -5)),
            ((0, -6), (0, -5), (0, -4)),
            ((0, -4), (0, -3), (0, -2)),
            ((-1, -3), (-1, -2), (-1, -1)),
            ((0, -2), (0, -1), (0, 0)),
            ((-2, -1), (-1, -1), (0, -1)),
            ((0, -1), (0, 0), (0, 1)),
            ((0, 1), (0, 2), (0, 3)),
        ]
        hop_jumps += self.plan_jumps(n_jumps=10, seed=4, initial_jumps=hop_jumps)

        def play_hops(jumps, total_time, on_jump=None):
            jump_time = total_time / len(jumps)
            for start, over, end in jumps:
                jumper = soldier_at.pop(start)
                jumped = soldier_at.pop(over)
                soldier_at[end] = jumper
                start_prism = prism_at.pop(start)
                over_prism = prism_at.pop(over)
                end_prism = get_weight_prism(end, 0)
                prism_at[end] = end_prism
                self.play(
                    self.arc_soldier_jump(jumper, jumped, run_time=jump_time, time_traced=jump_time),
                    Succession(
                        jumped.animate.set_color(RED),
                        FadeOut(jumped),
                        run_time=jump_time
                    ),
                    morph_weight_prism(start_prism, start, False, 0, 0.5 * jump_time, jump_time),
                    morph_weight_prism(over_prism, over, False, 0.5 * jump_time, jump_time, jump_time),
                    morph_weight_prism(end_prism, end, True, 0.6 * jump_time, jump_time, jump_time),
                )
                self.remove(start_prism, over_prism)
                if on_jump is not None:
                    on_jump(start, over, end)

        play_hops(hop_jumps, 14)
        self.set_camera_target_position(-25, 48, 0, (0.08, -0.41, -2.55), 12.19, drift_time=14, rotate=True)
        extra_jumps = self.plan_jumps(n_jumps=len(hop_jumps), seed=5, initial_jumps=hop_jumps)
        play_hops(extra_jumps, 14)
        self.wait()

        # Reset the board, with the prisms following the pegs
        lower_spots = [
            (x, y)
            for x in range(-self.board_radius, self.board_radius + 1)
            for y in range(-self.board_radius, 0)
        ]
        empty_spots = [spot for spot in lower_spots if spot not in soldier_at]
        upper_positions = sorted((pos for pos in soldier_at if pos[1] >= 0), key=lambda p: p[0])

        reset_items = []
        vacated_prisms = []
        for pos in upper_positions:
            soldier = soldier_at.pop(pos)
            spot = min(empty_spots, key=lambda e: (e[0] - pos[0]) ** 2 + (e[1] - pos[1]) ** 2)
            empty_spots.remove(spot)
            soldier_at[spot] = soldier
            old_prism = prism_at.pop(pos)
            new_prism = get_weight_prism(spot, 0)
            prism_at[spot] = new_prism
            vacated_prisms.append(old_prism)
            reset_items.append((spot[0], AnimationGroup(
                self.lift_soldier_to(soldier, spot),
                morph_weight_prism(old_prism, pos, False, 0, 1, 1),
                morph_weight_prism(new_prism, spot, True, 0, 1, 1),
            )))

        def drop_in(soldier, max_opacity=1, drop_height=0.5, grow_fraction=0):
            soldier.save_state()
            soldier.shift(drop_height * OUT).set_opacity(0).scale(1e-3)

            def update(mob, alpha):
                mob.restore()
                mob.shift((1 - alpha) * drop_height * OUT)
                mob.set_opacity(alpha * max_opacity)
                if alpha <= 0:
                    mob.scale(1e-3)
                elif alpha < grow_fraction:
                    mob.scale(max(smooth(alpha / grow_fraction), 1e-3))

            return ClippedUpdate(soldier, update, run_time=1)

        for spot in empty_spots:
            new_soldier = self.get_soldier(*spot).set_z_index(5)
            soldiers.add(new_soldier)
            soldier_at[spot] = new_soldier
            new_prism = get_weight_prism(spot, 0)
            prism_at[spot] = new_prism
            reset_items.append((spot[0], AnimationGroup(
                drop_in(new_soldier),
                morph_weight_prism(new_prism, spot, True, 0, 1, 1),
            )))

        label_templates = {}

        def get_prism_label(point, min_d):
            d = int(abs(point[0] - target[0]) + abs(point[1] - target[1]))
            key = (d, min_d)
            if key not in label_templates:
                label_templates[key] = Tex(Rf"\varphi^{{{-d}}}", font_size=max(10, 55 * 0.9 ** (d - min_d)))
                label_templates[key].set_backstroke(BLACK, 2)
            label = label_templates[key].copy()
            height = prism_height_scale * max(phi ** -d, min_prism_height)
            label.move_to(np.array([point[0], point[1], 0.01 + height + 0.05]))
            return label

        def get_prism_labels():
            min_d = int(min(abs(x - target[0]) + abs(y - target[1]) for x, y in soldier_at))
            labels = VGroup(*(
                get_prism_label(point, min_d)
                for point in soldier_at
                if abs(point[0] - target[0]) + abs(point[1] - target[1]) <= max_fraction_distance
            ))
            return labels.set_z_index(10)

        prism_labels = get_prism_labels()
        label_columns = {}
        for label in prism_labels:
            label_columns.setdefault(int(round(label.get_x())), []).append(label)

        reset_items.sort(key=lambda item: item[0])
        self.set_camera_target_position(0, 34, 0, (0, -2.11, 0), 11.04, drift_time=2)
        self.play(
            LaggedStart(*(anim for _, anim in reset_items), lag_ratio=0.08),
            LaggedStart(
                *(
                    AnimationGroup(*(FadeIn(label, shift=0.3 * IN) for label in label_columns[x]))
                    for x in sorted(label_columns)
                ),
                lag_ratio=0.08,
            ),
            run_time=2
        )
        self.remove(*vacated_prisms)
        self.wait()

        # Snap the target up row by row and track the total weight
        weight_label = Text("Total weight:", font_size=48)
        weight_label.to_corner(UL).fix_in_frame().set_z_index(10)
        weight_value = VGroup().fix_in_frame().set_z_index(10)

        digit_templates = {}
        for digit in "0123456789":
            template = Text(f"Total weight: {digit}.{digit}{digit}", font_size=48)
            template.shift(weight_label[0].get_center() - template[0].get_center())
            digit_templates[digit] = template[len(weight_label):]
        digit_templates["."] = digit_templates["0"]

        def get_weight_value(total):
            chars = f"{total:.2f}"
            value = VGroup(*(digit_templates[char][index].copy() for index, char in enumerate(chars)))
            return value.fix_in_frame().set_z_index(10)

        def get_weight_background(value):
            content = VGroup(weight_label, value)
            background = RoundedRectangle(
                width=content.get_width() + 2 * 0.3,
                height=content.get_height() + 2 * 0.3,
                corner_radius=0.2,
            )
            background.set_fill(BLACK, 0.75).set_stroke(width=0)
            return background.move_to(content).fix_in_frame().set_z_index(9)

        weight_background = get_weight_background(get_weight_value(0))

        for index, row in enumerate(range(0, 5)):
            target[:] = [0, row, 0]
            target_circle.move_to(target + 0.02 * OUT)
            for point in list(prism_at):
                self.remove(prism_at[point])
                prism_at[point] = get_weight_prism(point)
                self.add(prism_at[point])
            self.remove(prism_labels, *prism_labels)
            prism_labels.set_submobjects(list(get_prism_labels()))
            self.add(prism_labels)
            total_weight = sum(phi ** -(abs(x - target[0]) + abs(y - target[1])) for x, y in soldier_at)
            if row == 4:
                total_weight = 1
            new_value = get_weight_value(total_weight)
            weight_background.become(get_weight_background(new_value))
            weight_value.set_submobjects(list(new_value))
            self.add(weight_background, weight_label, weight_value)
            self.wait(0.5)
        self.wait()

        # Clear the weight labels
        self.play(FadeOut(prism_labels))

        # Trade the whole army for a single soldier on the target
        target_point = (int(target[0]), int(target[1]))
        sinking_soldiers = list(soldier_at.values())
        sinking_prisms = [(point, prism_at[point]) for point in soldier_at]
        target_soldier = self.get_soldier(*target_point).set_z_index(5)
        target_prism = get_weight_prism(target_point, 0)
        target_label = Tex("1", font_size=55).set_backstroke(BLACK, 3)
        target_label.move_to(get_weight_prism(target_point).get_zenith() + 0.05 * OUT)
        target_label.set_z_index(10)

        dummy_rng = random.Random(7)
        dummy_spots = []
        candidate_spots = [
            (x, y)
            for x in range(-self.board_radius, self.board_radius + 1)
            for y in range(-self.board_radius, 4)
        ]
        dummy_count = round(len(candidate_spots) * 15 / (13 * 6))
        dummy_rng.shuffle(candidate_spots)
        for spot in candidate_spots:
            if len(dummy_spots) >= dummy_count:
                break
            if all(abs(spot[0] - other[0]) + abs(spot[1] - other[1]) >= 2 for other in [*dummy_spots, target_point]):
                dummy_spots.append(spot)
        dummy_soldiers = [self.get_soldier(*spot).set_z_index(5) for spot in dummy_spots]
        for dummy in dummy_soldiers:
            for part in dummy.get_family():
                part.deactivate_depth_test()

        self.set_camera_target_position(0, 33, 0, (-0.02, 0.02, 1.44), 9.49, drift_time=2)
        self.play(
            *(soldier.animate.shift(0.3 * IN).set_opacity(0) for soldier in sinking_soldiers),
            *(morph_weight_prism(prism, point, False, 0, 1, 1) for point, prism in sinking_prisms),
            drop_in(target_soldier),
            morph_weight_prism(target_prism, target_point, True, 0, 1, 1),
            FadeIn(target_label, shift=0.3 * IN),
            *(drop_in(dummy, max_opacity=0.5, grow_fraction=0.3) for dummy in dummy_soldiers),
            FadeOut(VGroup(weight_background, weight_label, weight_value)),
            run_time=2
        )
        self.remove(*sinking_soldiers, *(prism for _, prism in sinking_prisms))
        soldier_at.clear()
        prism_at.clear()
        soldier_at[target_point] = target_soldier
        prism_at[target_point] = target_prism
        self.wait(2)

        # Swing around to show that none of the other soldiers could be left
        target_label_base = target_label.copy()

        def face_camera_in_plane(label):
            screen_up = frame.get_inverse_camera_rotation_matrix().T @ UP
            angle = math.atan2(screen_up[1], screen_up[0]) - PI / 2
            label.become(target_label_base.copy().rotate(angle, OUT))

        target_label.add_updater(face_camera_in_plane)
        self.play(
            frame.animate.reorient(160, 54, 0, (1.06, 0.97, -0.66), 9.28),
            run_time=2
        )

        # Fade out the phantom soldiers
        dummy_soldiers.sort(key=lambda dummy: -dummy.get_y())
        self.play(
            LaggedStart(*(FadeOut(dummy) for dummy in dummy_soldiers), lag_ratio=0.01),
            run_time=1.5
        )
        self.wait(2)

        # Pull back and bring back the soldiers in the back rows
        back_rows = sorted({spot[1] for spot in lower_spots if spot[1] <= -13}, reverse=True)
        back_row_groups = []
        for row in back_rows:
            row_soldiers = []
            for spot in lower_spots:
                if spot[1] == row:
                    new_soldier = self.get_soldier(*spot).set_z_index(5)
                    soldier_at[spot] = new_soldier
                    row_soldiers.append(new_soldier)
            back_row_groups.append(row_soldiers)

        row_drops = [
            AnimationGroup(*(drop_in(soldier, drop_height=0) for soldier in row_soldiers))
            for row_soldiers in back_row_groups
        ]
        self.play(
            frame.animate(run_time=2).reorient(165, 56, 0, (3.10, -2.64, 4.93), 0.21),
            *([LaggedStart(*row_drops, lag_ratio=0.1, time_span=(0.6, 2.8))] if row_drops else []),
        )
        self.wait()

        # Bring the army back
        reset_items = []
        for spot in lower_spots:
            new_prism = get_weight_prism(spot, 0)
            prism_at[spot] = new_prism
            if spot in soldier_at:
                reset_items.append((spot[0], morph_weight_prism(new_prism, spot, True, 0, 1, 1)))
                continue
            new_soldier = self.get_soldier(*spot).set_z_index(5)
            soldier_at[spot] = new_soldier
            reset_items.append((spot[0], AnimationGroup(
                drop_in(new_soldier),
                morph_weight_prism(new_prism, spot, True, 0, 1, 1),
            )))
        reset_items.sort(key=lambda item: item[0])
        soldier_at.pop(target_point)
        prism_at.pop(target_point)

        self.set_camera_target_position(0, 34, 0, (0, -2.11, 0), 11.04, drift_time=2.2, rotate=True)
        self.play(
            LaggedStart(*(anim for _, anim in reset_items), lag_ratio=0.08),
            target_soldier.animate.shift(0.3 * IN).set_opacity(0),
            morph_weight_prism(target_prism, target_point, False, 0, 1, 1),
            FadeOut(target_label),
            FadeIn(VGroup(weight_background, weight_label, weight_value)),
            run_time=3
        )
        self.remove(target_soldier, target_prism)
        self.wait()

        # Replay the experiment, rapidfire
        self.set_camera_target_position(0, 33, 0, (-0.01, -0.70, 0.95), 9.84, drift_time=10)
        replay_jumps = self.plan_jumps(n_jumps=15, seed=6)
        play_hops(replay_jumps, 10)
        self.wait()

        # Zoom in on a sideways jump that makes no progress
        total_weight = [1.0]

        def lose_weight(start, over, end):
            total_weight[0] += sum(
                sign * phi ** -(abs(point[0] - target[0]) + abs(point[1] - target[1]))
                for sign, point in [(-1, start), (-1, over), (1, end)]
            )

        def drop_weight_value(start, over, end):
            lose_weight(start, over, end)
            new_value = get_weight_value(total_weight[0])
            weight_background.become(get_weight_background(new_value))
            weight_value.set_submobjects(list(new_value))

        self.play(frame.animate.reorient(0, 54, 0, (0.45, -0.58, 1.19), 3.57), run_time=2)
        for i, jump in enumerate([((1, 1), (0, 1), (-1, 1)), ((-1, 1), (-1, 0), (-1, -1))]):
            if i == 1:
                self.set_camera_target_position(0, 55, 0, (-0.58, -0.80, 0.89), 3.57, drift_time=1)
            play_hops([jump], 1.5)
            drop_weight_value(*jump)
            self.wait()

        # Zoom back out for a flurry of hops that make no progress
        losing_jumps = self.plan_losing_jumps(set(soldier_at), n_jumps=25, target=(int(target[0]), int(target[1])))
        self.set_camera_target_position(0, 33, 0, (-0.04, -3.06, -0.64), 11.04, drift_time=3)
        self.wait(1)
        play_hops(losing_jumps, 23, on_jump=drop_weight_value)
        self.wait()

        # Reset the soldiers and clear away the weights
        empty_spots = [spot for spot in lower_spots if spot not in soldier_at]
        upper_positions = sorted((pos for pos in soldier_at if pos[1] >= 0), key=lambda p: p[0])
        reset_items = []
        for pos in upper_positions:
            soldier = soldier_at.pop(pos)
            spot = min(empty_spots, key=lambda e: (e[0] - pos[0]) ** 2 + (e[1] - pos[1]) ** 2)
            empty_spots.remove(spot)
            soldier_at[spot] = soldier
            reset_items.append((spot[0], self.lift_soldier_to(soldier, spot)))
        for spot in empty_spots:
            new_soldier = self.get_soldier(*spot).set_z_index(5)
            soldier_at[spot] = new_soldier
            reset_items.append((spot[0], drop_in(new_soldier)))
        reset_items.sort(key=lambda item: item[0])
        old_prisms = list(prism_at.values())
        prism_at.clear()

        self.play(
            self.frame.animate.reorient(0, 34, 0, (0, -2.11, 0), 11.04),
            LaggedStart(*(anim for _, anim in reset_items), lag_ratio=0.08),
            FadeOut(Group(*old_prisms)),
            FadeOut(VGroup(weight_background, weight_label, weight_value)),
            run_time=2
        )
        self.remove(*old_prisms)
        self.wait()

        # Slide the target left, then right, then back
        snap_time = 0.2
        target_legs = [list(range(-1, -6, -1)), list(range(-4, 8)), list(range(6, -1, -1))]
        for leg in target_legs:
            def snap_target(mob, alpha, leg=leg):
                target[:] = [leg[min(int(alpha * len(leg)), len(leg) - 1)], 4, 0]
                mob.move_to(target + 0.02 * OUT)

            self.play(
                ClippedUpdate(target_circle, snap_target, rate_func=linear),
                run_time=snap_time * len(leg)
            )
        self.wait(1)

        # Fade the target column's weights back in, front to back
        for spot in soldier_at:
            prism_at[spot] = get_weight_prism(spot)
        column_spots = sorted((spot for spot in prism_at if spot[0] == target[0]), key=lambda spot: -spot[1])
        self.play(
            self.frame.animate.reorient(0, 53, 0, (0.05, -2.15, 0.07), 8.43),
            LaggedStart(*(FadeIn(prism_at[spot]) for spot in column_spots), lag_ratio=0.9),
            run_time=4
        )

        # Then the rest, column by column outward
        column_distances = sorted({abs(spot[0] - target[0]) for spot in prism_at} - {0})
        self.play(
            LaggedStart(
                *(
                    FadeIn(Group(*(prism for spot, prism in prism_at.items() if abs(spot[0] - target[0]) == distance)))
                    for distance in column_distances
                ),
                lag_ratio=0.6,
            ),
            run_time=4
        )

        # Pan the camera around
        self.set_camera_target_position(8, 53, 0, (1.20, -1.93, 0.12), 8.43, drift_time=10)
        self.wait(10)
        self.set_camera_target_position(-15, 58, 0, (-0.81, -1.52, -0.35), 8.43, drift_time=10)
        self.wait(10)

    def lift_soldier_to(self, soldier, spot, lift_height=0.8, run_time=1):
        start = soldier.get_center().copy()
        end = np.array([spot[0], spot[1], start[2]])

        def update(mob, alpha):
            mob.move_to(interpolate(start, end, alpha) + lift_height * np.sin(PI * alpha) * OUT)

        return ClippedUpdate(soldier, update, run_time=run_time)

    def get_forward_arrows(
        self, start_y, xs, length=4.5, thickness=20, max_opacity=0.35,
        grow_time=1.5, hold_time=1.2, fade_time=2.2
    ):
        starts = [np.array([x, start_y, 0.02]) for x in xs]
        forward_arrows = VGroup(*(VMobject() for _ in starts))
        elapsed = 0.0

        def update_arrows(arrows, dt):
            nonlocal elapsed
            elapsed += dt
            grow = smooth(min(elapsed / grow_time, 1))
            fade = clip((elapsed - grow_time - hold_time) / fade_time, 0, 1)
            for arrow, start in zip(arrows, starts):
                new_arrow = Arrow(start, start + max(grow, 0.01) * length * UP, buff=0, thickness=thickness)
                new_arrow.set_fill(YELLOW, max_opacity * (1 - fade)).set_stroke(width=0)
                arrow.become(new_arrow)
            if fade >= 1:
                arrows.remove_updater(update_arrows)

        forward_arrows.add_updater(update_arrows)
        return forward_arrows

    def get_row_rectangles(
        self, background, max_opacity=1, fade_in_time=4, rect_fade_time=1,
        visible_rows=12, steep_rows=5
    ):
        n_rows = self.board_radius + 1
        rects = VGroup()
        for row in range(n_rows):
            steep = 1 - np.exp(-row / steep_rows)
            linear = row / max(n_rows - 1, 1)
            alpha = 0.75 * steep + 0.25 * linear
            rect = Rectangle(width=background.get_width(), height=1)
            rect.move_to([background.get_x(), row, 0.003])
            rect.set_fill(interpolate_color(TEAL_E, TEAL_A, alpha), 0)
            rect.set_stroke(BLACK, 1, 0)
            rects.add(rect)
        rects.set_z_index(-1)
        rects.apply_depth_test()
        rects.max_opacity = max_opacity

        lag = (fade_in_time - rect_fade_time) / max(min(n_rows, visible_rows) - 1, 1)
        elapsed = 0.0

        def update_rects(group, dt):
            nonlocal elapsed
            elapsed += dt
            for row, rect in enumerate(group):
                opacity = max_opacity * smooth(clip((elapsed - min(row, visible_rows) * lag) / rect_fade_time, 0, 1))
                rect.set_fill(opacity=opacity)
                rect.set_stroke(opacity=opacity)
            if elapsed > fade_in_time + rect_fade_time:
                group.remove_updater(update_rects)

        rects.add_updater(update_rects)
        return rects

    def plan_jumps(self, n_jumps=20, seed=1, target=(0, 4), noise=0.02, initial_jumps=()):
        rng = random.Random(seed)
        radius = min(self.board_radius, self.plan_radius)
        sigma = (math.sqrt(5) - 1) / 2
        occupied = {(x, y) for x in range(-radius, radius + 1) for y in range(-radius, 0)}
        for start, over, end in initial_jumps:
            occupied -= {start, over}
            occupied.add(end)

        def weight(point):
            return sigma ** (abs(point[0] - target[0]) + abs(point[1] - target[1]))

        jumps = []
        for _ in range(n_jumps):
            candidates = []
            for start in sorted(occupied):
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    over = (start[0] + dx, start[1] + dy)
                    end = (start[0] + 2 * dx, start[1] + 2 * dy)
                    if over not in occupied or end in occupied:
                        continue
                    if max(abs(end[0]), abs(end[1])) > radius:
                        continue
                    score = weight(end) - weight(start) - weight(over) + rng.uniform(0, noise) * weight(end)
                    candidates.append((score, start, over, end))
            _, start, over, end = max(candidates)
            occupied -= {start, over}
            occupied.add(end)
            jumps.append((start, over, end))
        return jumps

    def plan_losing_jumps(self, occupied, n_jumps=25, target=(0, 4)):
        radius = min(self.board_radius, self.plan_radius)
        occupied = {spot for spot in occupied if max(abs(spot[0]), abs(spot[1])) <= radius}

        def dist(point):
            return abs(point[0] - target[0]) + abs(point[1] - target[1])

        def legal_jumps(spots):
            jumps = []
            for start in sorted(spots):
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    over = (start[0] + dx, start[1] + dy)
                    end = (start[0] + 2 * dx, start[1] + 2 * dy)
                    if over not in spots or end in spots:
                        continue
                    if max(abs(end[0]), abs(end[1])) > radius:
                        continue
                    jumps.append((start, over, end))
            return jumps

        def losing_jumps(spots):
            return [jump for jump in legal_jumps(spots) if dist(jump[2]) >= dist(jump[0])]

        def after(spots, jump):
            return (spots - {jump[0], jump[1]}) | {jump[2]}

        jumps = []
        for _ in range(n_jumps):
            options = losing_jumps(occupied)
            if options:
                jump = max(options, key=lambda j: len(losing_jumps(after(occupied, j))))
            else:
                jump = max(
                    legal_jumps(occupied),
                    key=lambda j: (len(losing_jumps(after(occupied, j))), -dist(j[2]))
                )
            occupied = after(occupied, jump)
            jumps.append(jump)
        return jumps

    def to_fixed_frame(self, point):
        frame = self.frame
        view_point = frame.to_fixed_frame_point(point)
        depth_factor = 1 - view_point[2] * frame.get_scale() / frame.get_focal_distance()
        return np.array([view_point[0] / depth_factor, view_point[1] / depth_factor, 0])

    def merge_radicals(self, tex, tol=0.03):
        glyphs = tex.family_members_with_points()
        pairs = []
        for bar in glyphs:
            if bar.get_width() < 3 * bar.get_height():
                continue
            for radical in glyphs:
                if radical is bar or radical.get_width() > 2 * radical.get_height():
                    continue
                touches = radical.get_left()[0] < bar.get_left()[0] <= radical.get_right()[0] + tol
                if touches and abs(bar.get_top()[1] - radical.get_top()[1]) < tol:
                    pairs.append((radical, bar))
                    break
        for radical, bar in pairs:
            radical.append_vectorized_mobject(bar)
            bar.clear_points()
        return tex

    def slide_radical(self, old, new):
        def get_parts(radical):
            subpaths = radical.get_subpaths()
            check = VMobject()
            for subpath in subpaths[:-1]:
                check.add_subpath(subpath)
            return check, subpaths[-1].min(axis=0), subpaths[-1].max(axis=0)

        old_check, old_bar_min, old_bar_max = get_parts(old)
        new_check, new_bar_min, new_bar_max = get_parts(new)
        old_box = (old_check.get_center(), old_check.get_width(), old_check.get_height())
        new_box = (new_check.get_center(), new_check.get_width(), new_check.get_height())

        def update(mob, alpha):
            if alpha >= 1:
                check = new_check
            else:
                check = old_check.copy()
                check.stretch_to_fit_width(interpolate(old_box[1], new_box[1], alpha))
                check.stretch_to_fit_height(interpolate(old_box[2], new_box[2], alpha))
                check.move_to(interpolate(old_box[0], new_box[0], alpha))
            low = interpolate(old_bar_min, new_bar_min, alpha)
            high = interpolate(old_bar_max, new_bar_max, alpha)
            bar = Rectangle(width=high[0] - low[0], height=high[1] - low[1]).move_to((low + high) / 2)
            result = new.copy()
            result.clear_points()
            for subpath in [*check.get_subpaths(), *bar.get_subpaths()]:
                result.add_subpath(subpath)
            mob.become(result)

        return ClippedUpdate(old, update)

    def get_bar_centers(self, glyph):
        points = glyph.get_points()
        left_cap = points[points[:, 0] < points[:, 0].min() + 0.15 * glyph.get_width()][:, 1]
        split = (left_cap.min() + left_cap.max()) / 2
        groups = [left_cap[left_cap >= split], left_cap[left_cap < split]] if np.ptp(left_cap) > 0.3 * glyph.get_height() else [left_cap]
        return [(group.min() + group.max()) / 2 for group in groups]

    def split_plus_minus(self, plus_minus, plus, minus):
        middle_y, bottom_y = self.get_bar_centers(plus_minus)
        top_y = plus_minus.get_top()[1]

        plus_part = plus.copy()
        plus_part.stretch_to_fit_width(plus_minus.get_width())
        plus_bar_y = self.get_bar_centers(plus_part)[0]
        plus_part.stretch((top_y - middle_y) / (plus_part.get_top()[1] - plus_bar_y), 1, about_point=[0, plus_bar_y, 0])
        plus_part.shift([plus_minus.get_x() - plus_part.get_x(), middle_y - plus_bar_y, 0])

        minus_part = minus.copy()
        minus_part.stretch_to_fit_width(plus_minus.get_width())
        minus_part.shift([plus_minus.get_x() - minus_part.get_x(), bottom_y - minus_part.get_y(), 0])
        return plus_part, minus_part

    def split_fraction_glyphs(self, glyphs):
        glyphs = list(glyphs)
        flat = [glyph for glyph in glyphs if glyph.get_width() > 4 * glyph.get_height()]
        bar = max(flat, key=lambda glyph: glyph.get_width())
        lhs = sorted((g for g in glyphs if g.get_right()[0] < bar.get_left()[0]), key=lambda g: g.get_x())
        used = {id(bar), *(id(g) for g in lhs)}
        rest = [g for g in glyphs if id(g) not in used]
        num = sorted((g for g in rest if g.get_y() > bar.get_y()), key=lambda g: g.get_left()[0])
        den = sorted((g for g in rest if g.get_y() < bar.get_y()), key=lambda g: g.get_left()[0])
        return lhs, bar, num, den

    def get_sorted_glyphs(self, tex, count=None):
        glyphs = sorted(tex.family_members_with_points(), key=lambda m: m.get_x())
        if count is not None:
            assert len(glyphs) == count, f"Expected {count} glyphs, found {len(glyphs)}"
        return glyphs

    def lagged_by_distance(self, mobjects, func, run_time=1.0, item_time=0.3, visible_radius=17):
        visible_radius = min(visible_radius, math.sqrt(2) * self.board_radius)
        distances = np.array([get_norm(mob.get_center()[:2]) for mob in mobjects])
        start_fractions = np.clip(distances / visible_radius, 0, 1) * (1 - item_time / run_time)
        item_fraction = item_time / run_time
        last_alphas = np.zeros(len(mobjects))

        def update(group, alpha):
            sub_alphas = np.clip((alpha - start_fractions) / item_fraction, 0, 1)
            for i in np.where(sub_alphas != last_alphas)[0]:
                func(mobjects[i], smooth(sub_alphas[i]))
            last_alphas[:] = sub_alphas

        return ClippedUpdate(mobjects, update, run_time=run_time, rate_func=linear)

    def lagged_by_ring(self, mobjects, get_anim, center, lag_ratio=0.2, ring_width=1.0, **kwargs):
        rings = {}
        for mob in mobjects:
            d = int(round(math.hypot(mob.get_x() - center[0], mob.get_y() - center[1]) / ring_width))
            rings.setdefault(d, []).append(get_anim(mob))
        return LaggedStart(
            *(AnimationGroup(*rings[d]) for d in sorted(rings)),
            lag_ratio=lag_ratio,
            **kwargs
        )

    def illustrated_soldier_jump(self, soldier1, soldier2, color=YELLOW, run_time=3, time_traced=4):
        line = DashedLine(soldier2.get_center(), soldier1.get_center(), dash_length=0.025)
        line.set_z(0.03).set_z_index(3)
        line.set_color(color)
        line.apply_depth_test()
        moving_line = line.copy().set_opacity(0)
        self.add(moving_line)
        traced_path = TracingTail(moving_line.get_end, stroke_color=color, time_traced=time_traced).set_z_index(4)
        self.add(traced_path)

        axis = np.cross(soldier1.get_center() - soldier2.get_center(), OUT)

        return Succession(
            LaggedStart(
                moving_line.animate.set_opacity(1),
                Rotate(moving_line, PI, axis=axis, run_time=2, about_point=line.get_start()),
                self.simple_soldier_jump(soldier1, soldier2),
                lag_ratio=0.3
            ),
            FadeOut(VGroup(line, moving_line), run_time=0.4), run_time=run_time)

    def arc_soldier_jump(self, soldier1, soldier2, color=YELLOW, run_time=3, time_traced=4):
        pivot = soldier2.get_center().copy()
        pivot[2] = 0.03
        tracer = Point(soldier1.get_center())
        tracer.set_z(0.03)
        self.add(tracer)
        traced_path = TracingTail(tracer.get_center, stroke_color=color, time_traced=time_traced).set_z_index(4)
        self.add(traced_path)

        axis = np.cross(soldier1.get_center() - soldier2.get_center(), OUT)

        return LaggedStart(
            Rotate(tracer, PI, axis=axis, run_time=2, about_point=pivot),
            self.simple_soldier_jump(soldier1, soldier2),
            lag_ratio=0.3,
            run_time=run_time
        )

    def simple_soldier_jump(self, soldier1, soldier2, height=0.5, run_time=2):
        center = soldier2.get_center()
        radius_vect = soldier1.get_center() - center
        semi_circ = ParametricCurve(
            lambda t: center + math.cos(t) * radius_vect + math.sin(t) * OUT,
            t_range=(0, PI, 0.01)
        )
        semi_circ.shift(height * OUT)
        line1, line2 = VGroup(
            Line(point + height * IN, point)
            for point in semi_circ.get_start_and_end()
        )
        path = line1.copy()
        path.append_vectorized_mobject(semi_circ)
        path.append_vectorized_mobject(line2.reverse_points())

        path.set_stroke(RED)
        path.insert_n_curves(100)

        return MoveAlongPath(soldier1, path, run_time=run_time)

    def get_board(self, radius=10):
        holes = VGroup(
            Dot(radius=0.1).move_to((x, y, 0))
            for x in range(-radius, radius + 1)
            for y in range(-radius, radius + 1)
        )
        holes.set_fill(BLACK, 1)
        for hole in holes:
            hole.set_stroke(BLUE_D if hole.get_y() < 0 else BLUE_B, 2)
        holes.sort(lambda p: get_norm(p[:2]))
        holes.shift(0.005 * OUT)
        background = SurroundingRectangle(holes, buff=0.5)
        background.set_fill(GREY_D, 0.5).set_stroke(WHITE, 1)
        background.set_z_index(-2)
        return background, holes

    def get_archery_target(self, inner_radius=0.13, outer_radius=0.3):
        colors = ["#F7D117", "#E8262B", "#2EA3DD", "#151515", "#F2F2F2"]
        ring_width = (outer_radius - inner_radius) / len(colors)
        rings = VGroup()
        for index, color in enumerate(colors):
            r0 = inner_radius + index * ring_width
            rings.add(Annulus(inner_radius=r0, outer_radius=r0 + ring_width, fill_color=color, fill_opacity=1, stroke_width=0))
        return rings

    def get_soldier(self, x, y, ball_radius=0.15, base_radius=0.07, base_height=0.25, neck_overlap=0.015):
        top = TrueDot(radius=ball_radius)
        base = Cone(radius=base_radius, height=1 - ball_radius + neck_overlap, resolution=(12, 2))
        base.rotate(PI, RIGHT)
        base.move_to(top.get_center() + (ball_radius - neck_overlap) * IN, OUT)
        soldier = Group(top, base)
        soldier.set_color(GREY_B)
        base.set_shading(0.5, 0.5, 0.1)
        top.set_shading(1).apply_depth_test()
        z = -base_height + ball_radius
        soldier.shift((x, y, z + (1 - ball_radius) / 2))
        return soldier

    def choose_weighted_jump(self, soldiers, target_xy=np.array([1, 1]), bias=0.3, exclude_jump=None):
        candidates = []
        for jumper in soldiers:
            for pivot in soldiers:
                if jumper is pivot:
                    continue
                if exclude_jump is not None and jumper is exclude_jump[0] and pivot is exclude_jump[1]:
                    continue
                landing_xy = (2 * pivot.get_center() - jumper.get_center())[:2]
                dist = np.linalg.norm(landing_xy - target_xy)
                candidates.append((dist, jumper, pivot))
        candidates.sort(key=lambda c: c[0])
        weights = [bias ** rank for rank in range(len(candidates))]
        _, jumper, pivot = random.choices(candidates, weights=weights, k=1)[0]
        return jumper, pivot

    def set_camera_target_position(
        self,
        theta_degrees=None,
        phi_degrees=None,
        gamma_degrees=None,
        center=None,
        height=None,
        drift_time=2.0,
        rotate=False,
    ):
        frame = self.camera.frame
        frame.clear_updaters()
        initial_orientation = frame.get_orientation()
        initial_height = frame.get_height()
        initial_eye = frame.get_implied_camera_location()
        initial_center = frame.get_center().copy()
        target_frame = frame.copy()
        target_frame.reorient(theta_degrees, phi_degrees, gamma_degrees, center, height)
        target_orientation = target_frame.get_orientation()
        target_height = target_frame.get_height()
        target_eye = target_frame.get_implied_camera_location()
        target_center = target_frame.get_center().copy()
        fovy = frame.get_field_of_view()
        slerp = Slerp([0, 1], Rotation.concatenate([initial_orientation, target_orientation]))
        drift_time = max(drift_time, 1e-4)
        elapsed = 0.0

        def update_camera(f, dt):
            nonlocal elapsed
            elapsed += dt
            t = min(elapsed / drift_time, 1.0)
            alpha = smooth(t)
            current_orientation = slerp(alpha)
            current_height = interpolate(initial_height, target_height, alpha)
            if rotate:
                current_center = interpolate(initial_center, target_center, alpha)
            else:
                current_eye = interpolate(initial_eye, target_eye, alpha)
                focal_distance = 0.5 * current_height / np.tan(0.5 * fovy)
                to_camera = current_orientation.as_matrix().T[2]
                current_center = current_eye - focal_distance * to_camera
            f.set_orientation(current_orientation)
            f.move_to(current_center)
            f.set_height(current_height)
            if t >= 1.0:
                f.remove_updater(update_camera)
        frame.add_updater(update_camera)


class ManhattanDistanceAndL1Norm(InteractiveScene):
    def construct(self):
        # Write "Manhattan Distance"
        manhattan_distance = TexText("Manhattan Distance", font_size=80).set_backstroke(BLACK, 4).to_edge(LEFT)
        self.play(Write(manhattan_distance, stroke_color=WHITE))
        self.wait(0.3)

        # Write "L1 Norm"
        l1_norm = TexText("L1 Norm", font_size=80).set_backstroke(BLACK, 4).next_to(manhattan_distance, DOWN, buff=0.7).to_edge(LEFT)
        self.play(Write(l1_norm, stroke_color=WHITE))
        self.wait(1)


class WriteMonovariant(InteractiveScene):
    def construct(self):
        # Write "Monovariant"
        monovariant = TexText("Monovariant", font_size=80).set_backstroke(BLACK, 8).to_edge(LEFT)
        self.play(Write(monovariant, stroke_color=WHITE))
        self.wait(1)


class TotalWeightCalculation(InteractiveScene):
    def construct(self):
        # Show the total weight calculation
        phi_def = Tex(R"\varphi = \frac{1 + \sqrt{5}}{2}")

        key_fact = Tex(R"\text{Key fact: } \varphi^{-2} + \varphi^{-1} = 1 \quad \Rightarrow \quad 1 - \varphi^{-1} = \varphi^{-2}")
        top_line = VGroup(phi_def, key_fact)
        top_line.arrange(RIGHT, buff=1.5)

        first_row_lines = VGroup(
            Tex(R"\text{First row: } \varphi^{-5} + 2\left(\varphi^{-6} + \varphi^{-7} + \varphi^{-8} + \cdots\right) = \varphi^{-5} + 2 \cdot \frac{\varphi^{-6}}{1 - \varphi^{-1}} = \varphi^{-5} + 2 \cdot \frac{\varphi^{-6}}{\varphi^{-2}}"),
            Tex(R"= \varphi^{-5} + 2\varphi^{-4} = \left(\varphi^{-5} + \varphi^{-4}\right) + \varphi^{-4} = \varphi^{-3}\left(\varphi^{-2} + \varphi^{-1}\right) + \varphi^{-4} = \varphi^{-3} + \varphi^{-4} = \varphi^{-2}\left(\varphi^{-1} + \varphi^{-2}\right) = \varphi^{-2}"),
        )

        all_rows_line = Tex(R"\text{All rows: } \varphi^{-2} + \varphi^{-3} + \varphi^{-4} + \cdots = \frac{\varphi^{-2}}{1 - \varphi^{-1}} = \frac{\varphi^{-2}}{\varphi^{-2}} = 1")

        first_row_lines.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        content = VGroup(top_line, first_row_lines, all_rows_line)
        content.arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        content.set_width(FRAME_WIDTH - 1)
        content.set_max_height(FRAME_HEIGHT / 2 - 0.3)
        content.to_edge(UP, buff=0.2)
        content.to_edge(LEFT, buff=0.5)

        self.add(content)
        self.wait()

        # Circle the final result
        answer = all_rows_line[-1]
        answer_box = SurroundingRectangle(answer, buff=0.1).set_stroke(YELLOW, 3)
        self.play(ShowCreation(answer_box))
        self.wait()