from manim_imports_ext import *


CLAIRE_ASSETS_DIRECTORY = os.path.join(
    os.path.dirname(manim_config.file_writer.output_directory),
    "Claire_Ants_Puzzle_Assets"
)

SOUND_EFFECTS_DIRECTORY = os.path.join(
    os.path.dirname(manim_config.file_writer.output_directory),
    "sound_effects"
)


class Ant(Group):
    def __init__(self, red=False, show_glow=True):
        super().__init__()
        dot_radius = 0.14
        self.dot_group = GlowDot(radius=dot_radius).set_opacity(0.5 if show_glow else 0).set_color(YELLOW)
        self.add(self.dot_group)
        self.add(ImageMobject(os.path.join(CLAIRE_ASSETS_DIRECTORY, "ant.png" if not red else "ant_red.png")))
        self.set_height(2 * dot_radius)


class Stopwatch(VGroup):
    def __init__(self, label="t=", font="Consolas", font_size=48, equals_padding=0.2, decimal_squeeze=0.2):
        self.label = label
        self.font = font
        self.font_size = font_size
        template_string = f"{label}00.00s"
        template = Text(template_string, font=font, font_size=font_size)
        super().__init__(*template)
        self.digit_slots = [i for i, char in enumerate(template_string) if char.isdigit()]
        equals_index = template_string.index("=")
        decimal_index = template_string.index(".")
        char_width = template[self.digit_slots[1]].get_x() - template[self.digit_slots[0]].get_x()
        self.slot_offsets = []
        for i in range(len(template_string)):
            offset = -equals_padding if i < equals_index else 0
            if i > equals_index:
                offset = equals_padding
            if equals_index < i < decimal_index:
                offset += decimal_squeeze
            elif i > decimal_index:
                offset -= decimal_squeeze
            self.slot_offsets.append(offset * char_width * RIGHT)
        self.digit_glyphs = {}
        for digit in range(10):
            digit_text = Text(f"{label}{digit}{digit}.{digit}{digit}s", font=font, font_size=font_size)
            digit_text.shift(template[-1].get_center() - digit_text[-1].get_center())
            self.digit_glyphs[str(digit)] = [digit_text[i].shift(self.slot_offsets[i]) for i in self.digit_slots]
        for glyph, offset in zip(template, self.slot_offsets):
            glyph.shift(offset)
        self.reference_point = template[-1].get_center().copy()
        self.showing_overflow = False

    def set_value(self, value):
        if value >= 99.995:
            if not self.showing_overflow:
                overflow_text = Text(f"{self.label}{value:.2f}s", font=self.font, font_size=self.font_size)
                overflow_text.move_to(self.get_left(), aligned_edge=LEFT)
                self.set_submobjects(list(overflow_text))
                self.showing_overflow = True
            return self
        shift = self[-1].get_center() - self.reference_point
        for k, (slot, digit) in enumerate(zip(self.digit_slots, f"{value:05.2f}".replace(".", ""))):
            self[slot].become(self.digit_glyphs[digit][k]).shift(shift)
        return self


class Ants(InteractiveScene):
    def construct(self):
        # Add the circle and the ants
        self.camera.background_rgba = list(color_to_rgba("#2C2C2C"))
        r = 1.8
        circle = Circle(radius=r, fill_opacity=0, stroke_width=3, stroke_color=BLUE)

        n = 16
        initial_facing = 1
        target_first_collision_time = 11
        first_collision_tolerance = 0.25
        first_collision_clearance = 0.35
        clockwise_fraction_range = (0.3, 0.7)

        def get_first_collision_info(angles, turns):
            directions = [initial_facing * (1 if turn_count % 2 == 0 else -1) for turn_count in turns]
            order = sorted(range(len(angles)), key=lambda i: angles[i])
            first = None
            for k, i in enumerate(order):
                j = order[(k + 1) % len(order)]
                if directions[i] == 1 and directions[j] == -1:
                    collision_time = ((angles[j] - angles[i]) % TAU) / (2 * TAU / 100)
                    if first is None or collision_time < first[0]:
                        first = (collision_time, i, j)
            if first is None:
                return np.inf, 0
            collision_time, i, j = first
            collision_angle = angles[i] + TAU / 100 * collision_time
            clearance = min(
                abs((angles[k] + directions[k] * TAU / 100 * collision_time - collision_angle + PI) % TAU - PI)
                for k in range(len(angles))
                if k not in (i, j)
            )
            return collision_time, clearance

        best_layout = None
        random.seed(1)
        for _ in range(100000):
            candidate_angles = [random.uniform(0, 2 * PI) for _ in range(n)]
            candidate_turns = [random.randint(3, 6) for _ in range(n)]
            collision_time, clearance = get_first_collision_info(candidate_angles, candidate_turns)
            clockwise_fraction = sum(
                1 for turn_count in candidate_turns
                if initial_facing * (1 if turn_count % 2 == 0 else -1) == -1
            ) / n
            fraction_error = max(clockwise_fraction_range[0] - clockwise_fraction, clockwise_fraction - clockwise_fraction_range[1], 0)
            error = (
                abs(collision_time - target_first_collision_time)
                + 10 * max(first_collision_clearance - clearance, 0)
                + 10 * fraction_error
            )
            if best_layout is None or error < best_layout[0]:
                best_layout = (error, candidate_angles, candidate_turns)
            if (
                abs(collision_time - target_first_collision_time) <= first_collision_tolerance
                and clearance >= first_collision_clearance
                and fraction_error == 0
            ):
                break
        ant_starting_angles, half_turns = best_layout[1], best_layout[2]
        ants = Group(*[
            Ant().rotate(angle).move_to([r * np.cos(angle), r * np.sin(angle), 0])
            for angle in ant_starting_angles
        ])
        self.play(
            FadeIn(circle, run_time=1.2),
            AnimationGroup(*[FadeIn(ant, shift=IN) for ant in ants], lag_ratio=0.04, time_span=(0.2, 2.2))
        )
        self.wait(0.4)

        # Show the circumference of the circle
        red_ant_angle = ant_starting_angles[0]
        circle_tracker = ValueTracker(0)
        partial_circle = always_redraw(
            lambda: circle.copy().set_stroke(GREEN, 6).pointwise_become_partial(
                circle, 0, circle_tracker.get_value()
            )
        )
        circumference_label = DecimalNumber(0, num_decimal_places=0, unit="cm", font_size=32, color=GREEN)
        label_buff = 0.15

        def update_circumference_label(label):
            alpha = circle_tracker.get_value()
            angle = TAU * alpha
            direction = np.array([np.cos(angle), np.sin(angle), 0])
            label.set_value(100 * alpha)
            radial_half_extent = 0.5 * (abs(direction[0]) * label.get_width() + abs(direction[1]) * label.get_height())
            label.move_to((r - label_buff - radial_half_extent) * direction)
            label.set_opacity(clip(20 * alpha, 0, 1))

        circumference_label.add_updater(update_circumference_label)
        self.add(partial_circle, circumference_label)
        ants.save_state()
        self.play(
            ants.animate.fade(0.9),
            circle_tracker.animate(time_span=(0.2, 2)).set_value(1)
        )

        # Bring the ants back
        partial_circle.clear_updaters()
        circumference_label.clear_updaters()
        self.wait(0.3)
        self.play(
            FadeOut(partial_circle),
            FadeOut(circumference_label),
            ants.animate.restore(),
            run_time=0.7
        )
        self.wait(0.6)

        # Show the red ant
        red_ant = ants[0]
        red_image = ImageMobject(os.path.join(CLAIRE_ASSETS_DIRECTORY, "ant_red.png"))
        red_image.set_points(red_ant[1].get_points()).set_opacity(0)
        red_ant.add(red_image)
        self.camera.frame.save_state()
        self.play(
            self.camera.frame.animate.scale(0.4, about_point=red_ant.get_center()),
            run_time=0.9
        )
        self.wait(0.3)
        self.play(
            red_ant.dot_group.animate.set_color(PURE_RED),
            red_ant[1].animate.set_opacity(0),
            red_image.animate.set_opacity(1),
            run_time=0.6
        )
        self.wait(0.2)
        self.play(self.camera.frame.animate.restore(), run_time=1)

        # Turn the ants randomly clockwise/counterclockwise
        spin_directions = [random.choice([-1, 1]) for ant in ants]
        arrow_length = 0.12
        arrow_buff = -0.05
        arrow_opacity = ValueTracker(0)
        heading_arrows = VGroup(*[
            Arrow(LEFT * arrow_length / 2, RIGHT * arrow_length / 2, buff=0, fill_color=WHITE, thickness=2).set_fill(opacity=0)
            for ant in ants
        ]).set_z_index(2)
        arrow_offset = 0.5 * Ant()[1].get_width() + arrow_buff + 0.5 * heading_arrows[0].get_height()

        def get_arrow_updater(ant):
            def update_arrow(arrow):
                image_points = ant[1].get_points()
                head_direction = initial_facing * normalize(image_points[0] - image_points[1])
                arrow_angle = angle_of_vector(head_direction)
                arrow.rotate(arrow_angle - arrow.heading_angle)
                arrow.heading_angle = arrow_angle
                arrow.move_to(ant.get_center() + normalize(ant.get_center()) * arrow_offset)
                arrow.set_fill(opacity=arrow_opacity.get_value())
            return update_arrow

        for ant, arrow in zip(ants, heading_arrows):
            arrow.heading_angle = 0
            arrow.add_updater(get_arrow_updater(ant))
        self.add(heading_arrows)

        def get_spin_animation(ant, total_angle, spin_center):
            spun = [0.0]

            def spin(mob, alpha):
                mob.rotate(total_angle * alpha - spun[0], about_point=spin_center)
                spun[0] = total_angle * alpha

            return UpdateFromAlphaFunc(ant, spin)

        self.play(
            AnimationGroup(*[
                get_spin_animation(ant, direction * turns * PI, np.array([r * np.cos(angle), r * np.sin(angle), 0]))
                for ant, turns, direction, angle in zip(ants, half_turns, spin_directions, ant_starting_angles)
            ]),
            arrow_opacity.animate(time_span=(0, 0.5)).set_value(1),
            run_time=4
        )
        self.wait(2)

        # The ants start marching
        march_duration = 100
        angular_speed = TAU / 100
        facing_directions = [initial_facing * (1 if turns % 2 == 0 else -1) for turns in half_turns]
        marching_order = sorted(range(n), key=lambda i: ant_starting_angles[i])
        current_directions = list(facing_directions)
        turn_duration = 0.4
        offset_starts = [PI * (turns % 2) for turns in half_turns]
        offset_ends = list(offset_starts)
        turn_start_times = [-turn_duration for ant in ants]
        current_headings = [angle + PI / 2 + offset for angle, offset in zip(ant_starting_angles, offset_starts)]
        timer_font_size = 58
        timer = Stopwatch(font_size=timer_font_size)
        if timer.get_width() > 0.6 * 2 * r:
            timer_font_size *= 0.6 * 2 * r / timer.get_width()
            timer = Stopwatch(font_size=timer_font_size)
        timer.move_to(ORIGIN)
        timer_group = timer.set_opacity(0)
        timer_opacity = ValueTracker(0)
        clack_sound = os.path.join(SOUND_EFFECTS_DIRECTORY, "clack.wav")
        flash_duration = 0.5
        active_flashes = []
        shrink_start_time = 3
        shrink_duration = 1
        glow_shrink_factor = 2
        core_dot_radius = 0.022
        min_scale = 1e-3
        core_dots = [
            TrueDot(radius=core_dot_radius, color=PURE_RED if ant is red_ant else YELLOW).scale(min_scale)
            for ant in ants
        ]
        image_scales = [1.0 for ant in ants]
        glow_scales = [1.0 for ant in ants]
        core_dot_scales = [min_scale for ant in ants]

        def apply_shrink(ant_index, t):
            ant = ants[ant_index]
            shrink = smooth(clip((t - shrink_start_time) / shrink_duration, 0, 1))
            image_scale = max(1 - shrink, min_scale)
            glow_scale = 1 - (1 - 1 / glow_shrink_factor) * shrink
            core_dot_scale = max(shrink, min_scale)
            center = ant.get_center()
            for image in [mob for mob in ant.submobjects if isinstance(mob, ImageMobject)]:
                image.scale(image_scale / image_scales[ant_index], about_point=center)
            ant.dot_group.scale(glow_scale / glow_scales[ant_index], about_point=center)
            core_dots[ant_index].scale(core_dot_scale / core_dot_scales[ant_index], about_point=center)
            image_scales[ant_index] = image_scale
            glow_scales[ant_index] = glow_scale
            core_dot_scales[ant_index] = core_dot_scale

        def get_offset(ant_index, t):
            progress = clip((t - turn_start_times[ant_index]) / turn_duration, 0, 1)
            return interpolate(offset_starts[ant_index], offset_ends[ant_index], smooth(progress))

        def update_ants(ant_group, t):
            unwrapped = [
                angle + direction * angular_speed * t
                for angle, direction in zip(ant_starting_angles, facing_directions)
            ]
            shift = sum(int(np.floor(angle / TAU)) for angle in unwrapped)
            ghost_states = sorted((angle % TAU, direction) for angle, direction in zip(unwrapped, facing_directions))
            for k, ant_index in enumerate(marching_order):
                angle, direction = ghost_states[(k + shift) % n]
                if direction != current_directions[ant_index]:
                    current_directions[ant_index] = direction
                    if direction == -1:
                        flash = Flash(
                            r * np.array([np.cos(angle), np.sin(angle), 0]),
                            color=WHITE,
                            line_length=0.06,
                            flash_radius=0.18,
                            num_lines=10,
                            line_stroke_width=2
                        )
                        flash.lines.set_z_index(3)
                        flash.begin()
                        self.add(flash.lines)
                        self.add_sound(clack_sound)
                        active_flashes.append((flash, t))
                    travel_offset = 0 if direction * initial_facing == 1 else PI
                    offset_starts[ant_index] = get_offset(ant_index, t)
                    offset_ends[ant_index] = offset_starts[ant_index] + (travel_offset - offset_starts[ant_index]) % TAU
                    turn_start_times[ant_index] = t
                heading = angle + PI / 2 + get_offset(ant_index, t)
                turn = (heading - current_headings[ant_index] + PI) % TAU - PI
                current_headings[ant_index] = heading
                ant = ant_group[ant_index]
                ant.rotate(turn).move_to([r * np.cos(angle), r * np.sin(angle), 0])
                apply_shrink(ant_index, t)
            for flash, flash_start in list(active_flashes):
                progress = (t - flash_start) / flash_duration
                if progress >= 1:
                    flash.finish()
                    self.remove(flash.lines)
                    active_flashes.remove((flash, flash_start))
                else:
                    flash.interpolate(progress)
            timer.set_value(t)
            timer_group.set_opacity(timer_opacity.get_value())

        def simulate(start_time, end_time, run_time, time_curve=lambda alpha: alpha, *extra_animations):
            return self.play(
                UpdateFromAlphaFunc(
                    ants,
                    lambda ant_group, alpha: update_ants(
                        ant_group, start_time + (end_time - start_time) * time_curve(alpha)
                    ),
                    rate_func=linear
                ),
                *extra_animations,
                run_time=run_time
            )

        first_collision = None
        for k, ant_index in enumerate(marching_order):
            next_index = marching_order[(k + 1) % n]
            if facing_directions[ant_index] == 1 and facing_directions[next_index] == -1:
                gap = (ant_starting_angles[next_index] - ant_starting_angles[ant_index]) % TAU
                collision_time = gap / (2 * angular_speed)
                if first_collision is None or collision_time < first_collision[0]:
                    first_collision = (collision_time, ant_starting_angles[ant_index] + angular_speed * collision_time)
        collision_time = first_collision[0] if first_collision else 0
        collision_time = min(collision_time, march_duration)

        for ant, core_dot in zip(ants, core_dots):
            ant.add(core_dot.move_to(ant.get_center()))
        update_ants(ants, 0)
        ants.set_z_index(2)
        self.add(timer_group)
        red_start_point = r * np.array([np.cos(red_ant_angle), np.sin(red_ant_angle), 0])
        red_start_outward = normalize(red_start_point)
        red_start_arrow = Arrow(
            red_start_point - 0.35 * red_start_outward,
            red_start_point,
            buff=0,
            fill_color=PURE_RED,
            thickness=3
        ).set_fill(opacity=0).set_z_index(1)
        red_arrow_max_opacity = 0.5
        red_arrow_fade_time = 5
        red_arrow_elapsed = [0.0]

        def fade_in_red_arrow(arrow, dt):
            red_arrow_elapsed[0] += dt
            arrow.set_fill(opacity=red_arrow_max_opacity * clip(red_arrow_elapsed[0] / red_arrow_fade_time, 0, 1))

        red_start_arrow.add_updater(fade_in_red_arrow)
        timer_opacity.set_value(1)
        timer_group.set_opacity(1)
        self.play(FadeIn(timer_group), run_time=0.5)
        self.wait(1.5)
        zoom_lead_time = min(2, collision_time) if first_collision else 0
        pre_zoom_time = collision_time - zoom_lead_time
        if pre_zoom_time > 0:
            simulate(0, pre_zoom_time, pre_zoom_time)

        # Zoom in on the first collision
        sim_time = pre_zoom_time
        if first_collision:
            collision_point = r * np.array([np.cos(first_collision[1]), np.sin(first_collision[1]), 0])
            frame = self.camera.frame
            frame.save_state()
            if zoom_lead_time > 0:
                simulate(
                    sim_time, collision_time, zoom_lead_time, lambda alpha: alpha,
                    frame.animate.set_height(1.2).move_to(collision_point)
                )
            else:
                self.play(frame.animate.set_height(1.2).move_to(collision_point), run_time=1)
            sim_time = collision_time
            hold_time = min(1, march_duration - sim_time)
            if hold_time > 0:
                simulate(sim_time, sim_time + hold_time, hold_time)
                sim_time += hold_time
            zoom_out_time = min(2, march_duration - sim_time)
            if zoom_out_time > 0:
                simulate(sim_time, sim_time + zoom_out_time, zoom_out_time, lambda alpha: alpha, frame.animate.restore())
                sim_time += zoom_out_time
            else:
                self.play(frame.animate.restore(), run_time=2)

        # Keep marching for a bit
        zoom_in_delay = min(5, march_duration - sim_time)
        if zoom_in_delay > 0:
            simulate(sim_time, sim_time + zoom_in_delay, zoom_in_delay)
            sim_time += zoom_in_delay

        # Ask where the red ant ends up
        self.add(red_start_arrow)
        ghost_ant = Ant(red=True).rotate(red_ant_angle + PI * (half_turns[0] % 2))
        ghost_ant.dot_group.set_color(PURE_RED)
        ghost_ant.move_to(red_start_point).set_opacity(0).set_z_index(100)
        ghost_max_opacity = 0.5
        flash_period = 3
        self.add(ghost_ant)

        def flash_ghost(ghost, alpha):
            elapsed = alpha * flash_time
            ghost.set_opacity(ghost_max_opacity * 0.7 * (1 - np.cos(TAU * elapsed / flash_period)))

        flash_time = min(5 * flash_period, march_duration - sim_time)
        if flash_time > 0:
            simulate(
                sim_time, sim_time + flash_time, flash_time, lambda alpha: alpha,
                UpdateFromAlphaFunc(ghost_ant, flash_ghost, rate_func=linear)
            )
            sim_time += flash_time
        self.remove(ghost_ant)

        # Let the rest of the march play out
        final_zoom_out_time = min(3, march_duration - sim_time)
        if final_zoom_out_time > 0:
            simulate(
                sim_time, sim_time + final_zoom_out_time, final_zoom_out_time, lambda alpha: alpha,
                self.camera.frame.animate.restore()
            )
            sim_time += final_zoom_out_time
        else:
            self.play(self.camera.frame.animate.restore(), run_time=3)
        remaining_sim_time = march_duration - sim_time
        if remaining_sim_time > 0:
            simulate(sim_time, march_duration, remaining_sim_time)