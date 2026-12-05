from manim_imports_ext import *


CLAIRE_ASSETS_DIRECTORY = os.path.join(
    os.path.dirname(manim_config.file_writer.output_directory),
    "Claire_Ants_Puzzle_Assets"
)


class Ant(Group):
    def __init__(self, red=False, show_glow=True):
        super().__init__()
        dot_radius = 0.14
        self.dot_group = GlowDot(radius=dot_radius).set_opacity(0.5 if show_glow else 0).set_color(YELLOW)
        self.add(self.dot_group)
        self.add(ImageMobject(os.path.join(CLAIRE_ASSETS_DIRECTORY, "ant.png" if not red else "ant_red.png")))
        self.set_height(2 * dot_radius)


class Ants(InteractiveScene):
    def construct(self):
        # Add the circle and the ants
        self.camera.background_rgba = list(color_to_rgba("#2C2C2C"))
        r = 1.8
        circle = Circle(radius=r, fill_opacity=0, stroke_width=3, stroke_color=BLUE)

        n = 16
        initial_facing = 1
        target_first_collision_time = 3
        first_collision_tolerance = 0.25

        def get_first_collision_time(angles, turns):
            directions = [initial_facing * (1 if turn_count % 2 == 0 else -1) for turn_count in turns]
            order = sorted(range(len(angles)), key=lambda i: angles[i])
            collision_times = [
                ((angles[order[(k + 1) % len(order)]] - angles[i]) % TAU) / (2 * TAU / 100)
                for k, i in enumerate(order)
                if directions[i] == 1 and directions[order[(k + 1) % len(order)]] == -1
            ]
            return min(collision_times) if collision_times else np.inf

        best_layout = None
        for _ in range(100000):
            candidate_angles = [random.uniform(0, 2 * PI) for _ in range(n)]
            candidate_turns = [random.randint(3, 6) for _ in range(n)]
            error = abs(get_first_collision_time(candidate_angles, candidate_turns) - target_first_collision_time)
            if best_layout is None or error < best_layout[0]:
                best_layout = (error, candidate_angles, candidate_turns)
            if error <= first_collision_tolerance:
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
        ant_length = Ant()[1].get_height()
        head_reach = 0.35 * ant_length
        heading_buff = 0.005
        triangle_height = 0.056
        triangle_opacity = ValueTracker(0)
        heading_triangles = Group(*[
            Triangle().set_fill(WHITE, 0).set_stroke(width=0).set_height(triangle_height)
            for ant in ants
        ]).set_z_index(2)

        def get_triangle_updater(ant):
            def update_triangle(triangle):
                image_points = ant[1].get_points()
                head_direction = initial_facing * normalize(image_points[0] - image_points[1])
                triangle_angle = angle_of_vector(head_direction)
                triangle.rotate(triangle_angle - triangle.heading_angle)
                triangle.heading_angle = triangle_angle
                triangle.move_to(ant.get_center() + head_direction * (head_reach + heading_buff + 0.5 * triangle_height))
                triangle.set_fill(opacity=triangle_opacity.get_value())
            return update_triangle

        for ant, triangle in zip(ants, heading_triangles):
            triangle.heading_angle = PI / 2
            triangle.add_updater(get_triangle_updater(ant))
        self.add(heading_triangles)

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
            triangle_opacity.animate(time_span=(0, 0.5)).set_value(1),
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
        timer_label = Tex("t =", font_size=58)
        timer = DecimalNumber(0, num_decimal_places=0, unit="s", font_size=58)
        timer_group = VGroup(timer_label, timer).set_opacity(0)
        timer_opacity = ValueTracker(0)
        timer_seconds = [0]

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
                    travel_offset = 0 if direction * initial_facing == 1 else PI
                    offset_starts[ant_index] = get_offset(ant_index, t)
                    offset_ends[ant_index] = offset_starts[ant_index] + (travel_offset - offset_starts[ant_index]) % TAU
                    turn_start_times[ant_index] = t
                heading = angle + PI / 2 + get_offset(ant_index, t)
                turn = (heading - current_headings[ant_index] + PI) % TAU - PI
                current_headings[ant_index] = heading
                ant = ant_group[ant_index]
                ant.rotate(turn).move_to([r * np.cos(angle), r * np.sin(angle), 0])
            seconds = int(np.floor(t + 1e-6))
            if seconds != timer_seconds[0]:
                timer.set_value(seconds)
                timer_seconds[0] = seconds
            timer.next_to(timer_label, RIGHT, buff=0.15, aligned_edge=DOWN)
            timer_group.move_to(ORIGIN)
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

        update_ants(ants, 0)
        ants.set_z_index(2)
        self.add(timer_group)
        red_marker = Dot(red_ant.get_center(), radius=0.025, fill_color=PURE_RED).set_z_index(1)
        self.add(red_marker)
        timer_opacity.set_value(1)
        timer_group.set_opacity(1)
        self.play(FadeIn(red_marker), FadeIn(timer_group), run_time=0.5)
        self.wait(1.5)
        if collision_time > 0:
            simulate(0, collision_time, collision_time)

        # Zoom in on the first collision
        sim_time = collision_time
        if first_collision:
            collision_point = r * np.array([np.cos(first_collision[1]), np.sin(first_collision[1]), 0])
            frame = self.camera.frame
            frame.save_state()
            self.play(frame.animate.set_height(1.2).move_to(collision_point), run_time=1)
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

        # Zoom in on the red dot
        zoom_in_delay = min(6, march_duration - sim_time)
        if zoom_in_delay > 0:
            simulate(sim_time, sim_time + zoom_in_delay, zoom_in_delay)
            sim_time += zoom_in_delay
        zoom_in_time = min(1.5, march_duration - sim_time)
        if zoom_in_time > 0:
            simulate(
                sim_time, sim_time + zoom_in_time, zoom_in_time, lambda alpha: alpha,
                self.camera.frame.animate.scale(0.5, about_point=red_marker.get_center())
            )
            sim_time += zoom_in_time

        # Ask where the red ant ends up
        ghost_ant = Ant(red=True).rotate(red_ant_angle + PI * (half_turns[0] % 2))
        ghost_ant.dot_group.set_color(PURE_RED)
        ghost_ant.move_to(red_marker.get_center()).set_opacity(0).set_z_index(100)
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

        # Zoom back out for the rest of the march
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