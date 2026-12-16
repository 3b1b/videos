from manim_imports_ext import *
from scipy.spatial.transform import Rotation, Slerp


class ClippedUpdate(UpdateFromAlphaFunc):
    def interpolate(self, alpha):
        self.update_function(self.mobject, self.rate_func(clip(alpha, 0, 1)))


class Soldiers(InteractiveScene):
    samples = 4
    board_radius = 10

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

        self.play(self.lagged_by_distance(holes, grow_hole, run_time=1.5))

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
            self.lagged_by_distance(soldiers, drop_soldier, run_time=2.5),
            FadeIn(dividing_line, run_time=2.5),
        )
        self.wait()

        # Label a soldier
        labeled_soldier = min(soldiers, key=lambda m: get_norm(m.get_center()[:2] - np.array([-2, -2])))
        soldier_top = self.to_fixed_frame(labeled_soldier.get_zenith() + 0.05 * OUT)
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
        for index, (start, over, end) in enumerate(jumps):
            jumper = soldier_at.pop(start)
            jumped = soldier_at.pop(over)
            soldier_at[end] = jumper
            if index == 0:
                self.play(self.arc_soldier_jump(jumper, jumped, run_time=1.5, time_traced=1.5))
                self.play(jumped.animate.set_color(RED))
                self.set_camera_target_position(35, 53, 0, (0.53, -0.31, 0.06), 7.73, drift_time=20)
                self.play(FadeOut(jumped))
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
        self.wait()

    def plan_jumps(self, n_jumps=20, seed=1, target=(0, 4), noise=0.02):
        rng = random.Random(seed)
        radius = self.board_radius
        sigma = (math.sqrt(5) - 1) / 2
        occupied = {(x, y) for x in range(-radius, radius + 1) for y in range(-radius, 0)}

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

    def to_fixed_frame(self, point):
        frame = self.frame
        view_point = frame.to_fixed_frame_point(point)
        depth_factor = 1 - view_point[2] * frame.get_scale() / frame.get_focal_distance()
        return np.array([view_point[0] / depth_factor, view_point[1] / depth_factor, 0])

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
            hole.set_stroke(BLUE_B if hole.get_y() < 0 else BLUE_E, 2)
        holes.sort(lambda p: get_norm(p[:2]))
        holes.shift(0.005 * OUT)
        background = SurroundingRectangle(holes, buff=0.5)
        background.set_fill(GREY_D, 0.5).set_stroke(WHITE, 1)
        return background, holes

    def get_soldier(self, x, y, ball_radius=0.15, base_radius=0.07, base_height=0.25):
        top = Sphere(radius=ball_radius, resolution=(15, 8))
        base = Cone(radius=base_radius, height=1, resolution=(12, 2))
        base.rotate(PI, RIGHT)
        base.move_to(top.get_center(), OUT)
        soldier = Group(top, base)
        soldier.set_color(GREY_B)
        soldier.set_shading(0.5, 0.5, 0.1)
        z = -base_height + ball_radius
        soldier.move_to((x, y, z))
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
    ):
        frame = self.camera.frame
        frame.clear_updaters()
        initial_orientation = frame.get_orientation()
        initial_height = frame.get_height()
        initial_eye = frame.get_implied_camera_location()
        target_frame = frame.copy()
        target_frame.reorient(theta_degrees, phi_degrees, gamma_degrees, center, height)
        target_orientation = target_frame.get_orientation()
        target_height = target_frame.get_height()
        target_eye = target_frame.get_implied_camera_location()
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


class SoldiersTest(Soldiers):
    board_radius = 10