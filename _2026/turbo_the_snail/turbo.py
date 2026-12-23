from manim_imports_ext import *
import csv
import random
from scipy.spatial.transform import Slerp

SPRITES_DIRECTORY = os.path.join(
    os.path.dirname(manim_config.file_writer.output_directory),
    "Mitchell-Animations", "Manim Pixel Art v03"
)


class TileFlip(Animation):
    def __init__(self, tile, axis=RIGHT, depth_margin=0.2, **kwargs):
        self.axis = normalize(np.array(axis, dtype=float))
        self.depth_margin = depth_margin
        super().__init__(tile, **kwargs)

    def begin(self):
        self.center = self.mobject.get_center().copy()
        half_extent = max(self.mobject.get_width(), self.mobject.get_height()) / 2
        self.depth = half_extent * (1 + self.depth_margin)
        super().begin()

    def interpolate_mobject(self, alpha):
        angle = PI * self.rate_func(alpha)

        pairs = zip(
            self.mobject.family_members_with_points(),
            self.starting_mobject.family_members_with_points()
        )
        for sm1, sm2 in pairs:
            for key in sm1.pointlike_data_keys:
                sm1.data[key][:] = sm2.data[key]

        self.mobject.rotate(angle, axis=self.axis, about_point=self.center)
        self.mobject.shift(IN * self.depth * np.sin(angle))


class Tile(Group):
    def __init__(self, parity=True, finish_line=False, has_monster=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.finish_line = finish_line
        self.has_monster = has_monster

        self.top = TexturedSurface(
            Square3D(side_length=1),
            os.path.join(SPRITES_DIRECTORY, "MTilv3-1.png" if parity else "MTilv3-3.png"),
            texture_filter="nearest"
        )
        self.bot = TexturedSurface(
            Square3D(side_length=1),
            os.path.join(SPRITES_DIRECTORY, "MTilv2-4.png" if has_monster else "MTilv2-5.png" if finish_line else "MTilv2-2.png"),
            texture_filter="nearest"
        )
        self.add(self.top, self.bot)
        self.arrange(IN, buff=0.001)
        self.set_shading(0, 0, 0)

    def reveal(self, axis=RIGHT, run_time=0.5, **kwargs):
        if self.top.get_z() > self.bot.get_z():
            if abs(axis[0]) > 0:
                self.rotate(PI * 0.5)
            else:
                self.rotate(3 * PI / 2)
            return TileFlip(self, axis=axis, run_time=run_time, **kwargs)
        else:
            return Animation(Mobject(), run_time=run_time, **kwargs)

    def set_has_monster(self, has_monster):
        if has_monster == self.has_monster:
            return
        self.has_monster = has_monster
        new_bot = TexturedSurface(
            Square3D(side_length=1),
            os.path.join(SPRITES_DIRECTORY, "MTilv2-4.png" if has_monster else "MTilv2-5.png" if self.finish_line else "MTilv2-2.png"),
            texture_filter="nearest"
        )
        new_bot.data['point'][:] = self.bot.data['point']
        new_bot.set_shading(0, 0, 0)
        self.replace_submobject(self.submobjects.index(self.bot), new_bot)
        self.bot = new_bot


class Turbo(Sprite):
    FRAME_DURATION = 0.1
    FRAMES_PER_ANIMATION = 8
    ANIMATION_DURATION = FRAMES_PER_ANIMATION * FRAME_DURATION
    LAST_FRAME_OFFSET = (FRAMES_PER_ANIMATION - 1) * FRAME_DURATION

    RIGHT_START = 0 * ANIMATION_DURATION
    DOWN_START = 1 * ANIMATION_DURATION
    LEFT_START = 2 * ANIMATION_DURATION
    UP_START = 3 * ANIMATION_DURATION
    DEATH_START = 4 * ANIMATION_DURATION
    DEATH_END = DEATH_START + LAST_FRAME_OFFSET

    def __init__(self, grid, *args, **kwargs):
        self.grid = grid
        self.current_position = [0, 0]
        self.previous_position = (0, 0)
        self.start_position = (0, 0)
        super().__init__(
            os.path.join(SPRITES_DIRECTORY, "MTurbv3-Turbo.gif"),
            height=grid.get_tile(0, 0).get_height() * 0.8,
            *args,
            **kwargs
        )
        self.move_to(
            self.grid.get_tile(0, 0)
        ).align_to(
            self.grid.get_tile(0, 0).get_zenith(), IN
        ).shift(
            OUT * 0.02
        )

        self.time_tracker = ValueTracker(self.RIGHT_START)
        # Hacky fix below: if self.time_tracker.add_updater(lambda t: self.set_time(t.get_value())) is used,
        # it causes the tracker to get stuck oscillating between the two keyframe values, since the other .animates
        # create copies of the tracker.
        self.time_tracker.add_updater(lambda _: self.set_time(self.time_tracker.get_value()))

        self.opacity_tracker = ValueTracker(1)
        self.opacity_tracker.add_updater(lambda _: self.set_opacity(self.opacity_tracker.get_value()))
        self.add(self.time_tracker, self.opacity_tracker)

    def move_to_position(self, i, j, **kwargs):
        target_tile = self.grid.get_tile(i, j)
        self.current_position = [i, j]
        return self.animate(**kwargs).match_x(target_tile).match_y(target_tile)

    def move_to_start(self, **kwargs):
        target_tile = self.grid.get_tile(*self.start_position)
        start_center = self.get_center()
        end_center = target_tile.get_center()
        move_vector = end_center - start_center

        arc_axis = np.cross(move_vector, IN)

        self.time_tracker.set_value(self.RIGHT_START)
        return self.move_to_position(
            *self.start_position,
            path_arc=PI * 0.8,
            path_arc_axis=arc_axis,
            **kwargs
        )

    def get_neighbor(self, direction):
        i, j = self.current_position
        if (direction == UP).all():
            return (i, j - 1)
        if (direction == RIGHT).all():
            return (i + 1, j)
        if (direction == DOWN).all():
            return (i, j + 1)
        if (direction == LEFT).all():
            return (i - 1, j)
        raise ValueError("Direction of movement must be UP, RIGHT, DOWN, or LEFT")

    def get_direction_start(self, direction):
        if (direction == RIGHT).all():
            return self.RIGHT_START
        if (direction == DOWN).all():
            return self.DOWN_START
        if (direction == LEFT).all():
            return self.LEFT_START
        if (direction == UP).all():
            return self.UP_START
        raise ValueError("Direction of movement must be UP, RIGHT, DOWN, or LEFT")

    def move(self, direction, run_time=0.5):
        i, j = self.current_position
        self.previous_position = (i, j)
        new_position = self.get_neighbor(direction)

        walk_start = self.get_direction_start(direction)
        walk_end = walk_start + self.LAST_FRAME_OFFSET
        self.time_tracker.set_value(walk_start)

        walk_in = AnimationGroup(
            self.move_to_position(*new_position, run_time=run_time),
            self.time_tracker.animate(run_time=run_time).set_value(walk_end)
        )

        if self.grid.is_monster(*new_position):
            return walk_in

        reveal_anim = self.grid.reveal_tile(*new_position, axis=[new_position[1] - j, new_position[0] - i, 0], run_time=run_time)
        return AnimationGroup(walk_in, reveal_anim, lag_ratio=0.3)

    def bounce_and_die(self):
        original_tile = self.grid.get_tile(*self.previous_position)
        current_x, current_y = self.get_x(), self.get_y()
        target_x, target_y = original_tile.get_x(), original_tile.get_y()

        def bounce_update(mob, alpha):
            mob.set_x(interpolate(current_x, target_x, alpha))
            mob.set_y(interpolate(current_y, target_y, alpha))
        bounce_back = UpdateFromAlphaFunc(self, bounce_update, run_time=0.3)

        death_anim = UpdateFromAlphaFunc(
            self.time_tracker,
            lambda mob, alpha: mob.set_value(interpolate(self.DEATH_START, self.DEATH_END, alpha)),
            run_time=0.6
        )
        return AnimationGroup(bounce_back, death_anim)


class Monster(Sprite):
    FRAME_DURATION = 0.3
    BOB_START = 0 * FRAME_DURATION
    BOB_END = 1 * FRAME_DURATION
    X_START = 2 * FRAME_DURATION
    BURROW_START = 3 * FRAME_DURATION

    def __init__(self, grid, i, j, *args, **kwargs):
        self.position = [i, j]
        self.grid = grid
        super().__init__(
            os.path.join(SPRITES_DIRECTORY, "MMonv3-Monster.gif"),
            height=self.grid.get_tile(i, j).get_height() * 0.8,
            *args,
            **kwargs
        )
        self.move_to(
            self.grid.get_tile(i, j)
        ).align_to(
            self.grid.get_tile(i, j).get_zenith(), IN
        ).shift(
            OUT * 0.04
        )
        self.set_time(self.BOB_START)


class DummyMonster(Monster):
    def __init__(self, *args, **kwargs):
        super().__init__(TurboGrid(2), 0, 0, *args, **kwargs)
        self.set_time(self.BOB_END)
        self.center()


class TurboGrid(Group):
    def __init__(self, n, monster_positions=[], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n = n
        self.monster_positions = monster_positions

        self.tiles = Group(*[
            Tile(
                parity=((i % (n - 1)) + (i // (n - 1))) % 2,
                finish_line=i // (n - 1) == n - 1,
                has_monster=(i % (n - 1), i // (n - 1)) in self.monster_positions
            )
            for i in range(n * (n - 1))
        ]).arrange_in_grid(
            n_rows=n, n_cols=n - 1, buff=0
        ).set_z_index(0)
        for tile in self.get_row(0):
            tile.rotate(PI * 0.5).flip(axis=RIGHT)
        for tile in self.get_row(n - 1):
            tile.rotate(PI * 0.5).flip(axis=RIGHT)
        self.add(self.tiles)

        self.turbo = Turbo(self).set_z_index(100)
        self.monsters = Group(*[
            Monster(self, i, j)
            for (i, j) in self.monster_positions
        ]).set_z_index(200)
        self.add(self.turbo, self.monsters)

    def create(self, run_time=None):
        tiles_sorted_from_center = sorted(self.tiles, key=lambda t: np.linalg.norm(t.get_center() - self.tiles.get_center()))
        kwargs = {} if run_time is None else {"run_time": run_time}
        return AnimationGroup(
            *[
                FadeIn(tile, shift=IN * 0.3)
                for tile in tiles_sorted_from_center
            ],
            self.turbo.shift(OUT * 0.3).animate.shift(IN * 0.3),
            self.turbo.opacity_tracker.set_value(0).animate.set_value(1),
            FadeIn(self.monsters), lag_ratio=0.1, **kwargs)

    def get_tile(self, i, j):
        if i < 0:
            raise IndexError("Tile column index is negative")
        if j < 0:
            raise IndexError("Tile row index is negative")
        if i >= self.n - 1:
            raise IndexError("Tile column index is greater than the number of columns")
        if j >= self.n:
            raise IndexError("Tile row index is greater than the number of rows")
        return self.tiles[i + j * (self.n - 1)]

    def reveal_tile(self, i, j, axis=RIGHT, run_time=0.5):
        return self.get_tile(i, j).reveal(axis=axis, run_time=run_time)

    def get_col(self, i):
        return Group(*[self.get_tile(i, j) for j in range(self.n)])

    def get_row(self, j):
        return Group(*[self.get_tile(i, j) for i in range(self.n - 1)])

    def is_monster(self, i, j):
        return (i, j) in self.monster_positions

    def get_monster(self, i, j):
        for monster, pos in zip(self.monsters, self.monster_positions):
            if pos == (i, j):
                return monster
        raise LookupError(F"No monster at position ({i}, {j})")

    def sync_tile_monster_flags(self):
        for i in range(self.n - 1):
            for j in range(self.n):
                self.get_tile(i, j).set_has_monster((i, j) in self.monster_positions)

    def reveal_monster(self, i, j, run_time=3, reveal_free_alleys=True):
        monster = self.get_monster(i, j)
        monster_tile = self.get_tile(i, j)

        def dist_to_monster_tile(tile):
            return np.linalg.norm(tile.get_center() - monster_tile.get_center())
        monster_col = sorted(self.get_col(i), key=dist_to_monster_tile)
        monster_row = sorted(self.get_row(j), key=dist_to_monster_tile)
        monster_col.remove(monster_tile)
        monster_row.remove(monster_tile)
        monster.set_opacity(1).set_time(monster.BOB_END)
        anims = [monster_tile.reveal()]
        if reveal_free_alleys:
            anims.append(
                AnimationGroup(
                    AnimationGroup(*[
                        t.reveal(axis=UP if t.get_x() > monster_tile.get_x() else DOWN)
                        for t in monster_row
                    ], lag_ratio=0.1),
                    AnimationGroup(*[
                        t.reveal(axis=LEFT if t.get_y() > monster_tile.get_y() else RIGHT)
                        for t in monster_col
                    ], lag_ratio=0.1)
                )
            )
        return AnimationGroup(*anims, lag_ratio=0.2)


class TurboController:
    def __init__(self, scene):
        self.scene = scene
        self.n = scene.grid.n
        self.move_speed = 1
        self.reveal_free_alleys = True

    @property
    def position(self):
        return tuple(self.scene.turbo.current_position)

    @property
    def col(self):
        return self.position[0]

    @property
    def row(self):
        return self.position[1]

    def move(self, direction, hit_animations=None):
        target = self.scene.turbo.get_neighbor(direction)
        if not self.scene.move_turbo(direction, 0.5 / self.move_speed, reveal_free_alleys=self.reveal_free_alleys, hit_animations=hit_animations):
            self.last_monster_pos = target
            return False
        return True

    def move_to_col(self, col):
        direction = RIGHT if col > self.col else LEFT
        for _ in range(abs(col - self.col)):
            if not self.move(direction):
                return False
        return True

    def move_to_row(self, row):
        direction = DOWN if row > self.row else UP
        for _ in range(abs(row - self.row)):
            if not self.move(direction):
                return False
        return True

    def try_col(self, col):
        self.move_to_col(col)
        return self.move_to_row(self.n - 1)


def get_random_monster_positions(n, hardcoded_monsters=[], free_column=None):
    monster_positions = []
    remaining_rows = set(range(1, n - 1))
    remaining_columns = set(range(n - 1))
    for (i, j) in hardcoded_monsters:
        monster_positions.append((i, j))
        remaining_columns.remove(i)
        remaining_rows.remove(j)
    if free_column is None:
        free_column = random.choice(list(remaining_columns))
    remaining_columns.remove(free_column)
    for j in remaining_rows:
        i = random.choice(list(remaining_columns))
        monster_positions.append((i, j))
        remaining_columns.remove(i)
    return monster_positions


def get_monster_staircase(n):
    return [(i, i + 1) for i in range(n - 2)]


def get_monster_staircase_inverted(n):
    return [(i, n - (i + 2)) for i in range(n - 2)]


def get_partial_monster_staircase(min_x, max_x, min_y, max_y):
    return [(min_x + i, min_y + i) for i in range(min(max_x - min_x + 1, max_y - min_y + 1))]


def get_partial_monster_staircase_inverted(min_x, max_x, min_y, max_y):
    return [(max_x - i, min_y + i) for i in range(min(max_x - min_x + 1, max_y - min_y + 1))]


class TurboScene(InteractiveScene):
    def __init__(self, n, monster_positions, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.grid = TurboGrid(n, monster_positions)
        self.grid.set_height(FRAME_HEIGHT * 0.9)
        self.turbo = self.grid.turbo

    def move_turbo(self, direction, *args, reveal_free_alleys=True, hit_animations=None, **kwargs):
        self.play(self.turbo.move(direction, *args, **kwargs))
        position = tuple(self.turbo.current_position)
        if not self.grid.is_monster(*position):
            return True
        monster = self.grid.get_monster(*position)
        extra_animations = hit_animations() if callable(hit_animations) else list(hit_animations or [])
        self.play(
            AnimationGroup(
                self.turbo.bounce_and_die(),
                self.grid.reveal_monster(*position, reveal_free_alleys=reveal_free_alleys),
                *extra_animations
            )
        )
        monster.set_time(monster.X_START)
        self.play(self.turbo.move_to_start())
        return False

    def reset_grid(self, n=None, monster_positions=[]):
        if n is None:
            n = self.grid.n
        new_grid = TurboGrid(n, monster_positions)
        new_grid.match_height(self.grid).move_to(self.grid)
        self.clear()
        self.add(new_grid)

        self.grid = new_grid
        self.turbo = new_grid.turbo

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
        self.add(frame)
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


class TurboTest(TurboScene, ThreeDScene):
    def __init__(self, *args, **kwargs):
        n = 6
        super().__init__(n, get_monster_staircase(n), *args, **kwargs)

    def construct(self):
        # Set the camera
        self.camera.frame.reorient(26, 58, 0, (-0.19, -0.72, -0.82), 8.21)

        # Add the grid
        grid, turbo = self.grid, self.turbo
        self.play(
            self.camera.frame.animate.reorient(-8, 38, 0, (-0.56, -0.79, -0.65), 9.93),
            grid.create(), run_time=4)

        # Label the number of rows with "N"
        brace = Brace(grid.tiles, LEFT, buff=0.4)
        label = brace.get_tex("N", font_size=100)
        self.play(
            Succession(
                AnimationGroup(
                    GrowFromEdge(brace, RIGHT),
                    Write(label), run_time=1),
                Animation(VMobject(), run_time=4),
                FadeOut(VGroup(brace, label), run_time=1)
            ),
            self.camera.frame.animate(run_time=30, rate_func=there_and_back).reorient(13, 47, 0, (0.82, -0.71, -0.92), 9.93)
        )

        # Reset the camera to an overhead position
        self.play(self.camera.frame.animate.reorient(0, 0, 0, (0, 0, 0), 7), run_time=2)

        # Move turbo
        moves = [RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN]
        for direction in moves:
            self.move_turbo(direction)


class ProblemStatementPart1(InteractiveScene):
    def construct(self):
        # Write the problem statement
        raw_text = R"""
            Turbo the snail plays a game on a board \\
            with $2024$ rows and $2023$ columns.\hfill\break

            There are hidden monsters in $2022$ of \\
            the cells. Initially, Turbo does not \\
            know where any of the monsters are, but \\
            he knows that there is exactly one \\
            monster in each row except the first \\
            row and the last row, and that each \\
            column contains at most one monster.
        """

        problem_statement = TexText(raw_text, alignment="\\raggedright").set_height(FRAME_HEIGHT * 0.5).set_y(0).to_edge(LEFT, buff=1).set_z_index(1)

        # Split into lines by clustering glyphs on their y-coordinate
        glyphs = sorted(problem_statement.submobjects, key=lambda m: -m.get_y())
        tol = 0.5 * np.median([g.get_height() for g in glyphs])

        line_groups = [[glyphs[0]]]
        for glyph in glyphs[1:]:
            line_y = np.mean([g.get_y() for g in line_groups[-1]])
            if abs(glyph.get_y() - line_y) < tol:
                line_groups[-1].append(glyph)
            else:
                line_groups.append([glyph])

        lines = VGroup(
            VGroup(*sorted(group, key=lambda m: m.get_x()))
            for group in line_groups
        )

        self.play(AnimationGroup(*[FadeIn(line, shift=DOWN * 0.3) for line in lines], lag_ratio=0.1), run_time=2)

        # Highlight the number of columns and monsters
        rect1 = SurroundingRectangle(
            problem_statement["$2023$ columns."],
            buff=0.08,
            stroke_width=0
        ).set_opacity(0.8).round_corners(0.07).set_color(TEAL_E).set_z_index(0)
        rect1.set_opacity(0)
        self.play(
            DrawBorderThenFill(rect1, run_time=1.5),
            problem_statement["$2023$ columns."].animate(lag_ratio=0.3).set_color(YELLOW)
        )

        rect2 = SurroundingRectangle(
            problem_statement[66:88],
            buff=0.08,
            stroke_width=0
        ).set_opacity(0.8).round_corners(0.07).set_color(TEAL_E).set_z_index(0)
        rect2.set_opacity(0)
        rect3 = SurroundingRectangle(
            problem_statement[88:97],
            buff=0.08,
            stroke_width=0
        ).set_opacity(0.8).round_corners(0.07).set_color(TEAL_E).set_z_index(0)
        rect3.set_opacity(0)
        self.play(
            AnimationGroup(
                AnimationGroup(
                    DrawBorderThenFill(rect2, run_time=1.5),
                    problem_statement[66:88].animate(lag_ratio=0.3).set_color(YELLOW)
                ),
                AnimationGroup(
                    DrawBorderThenFill(rect3, run_time=1.5),
                    problem_statement[88:97].animate(lag_ratio=0.3).set_color(YELLOW)
                ),
                lag_ratio=0.1
            )
        )
        self.wait(1)

        # Highlight the fact that each column has at most one monster
        rect4 = SurroundingRectangle(
            problem_statement[233:237],
            buff=0.08,
            stroke_width=0
        ).set_opacity(0.8).round_corners(0.07).set_color(TEAL_E).set_z_index(0)
        rect5 = SurroundingRectangle(
            problem_statement[237:268],
            buff=0.08,
            stroke_width=0
        ).set_opacity(0.8).round_corners(0.07).set_color(TEAL_E).set_z_index(0)
        self.play(
            AnimationGroup(
                AnimationGroup(
                    DrawBorderThenFill(rect4, run_time=1.5),
                    problem_statement[233:237].animate(lag_ratio=0.3).set_color(YELLOW)
                ),
                AnimationGroup(
                    DrawBorderThenFill(rect5, run_time=1.5),
                    problem_statement[237:268].animate(lag_ratio=0.3).set_color(YELLOW)
                ),
                lag_ratio=0.1
            )
        )


class BruteForce(TurboScene):
    def __init__(self, *args, **kwargs):
        n = 15
        random.seed(3)
        super().__init__(n, get_random_monster_positions(n, hardcoded_monsters=[(0, 2)], free_column=10), *args, **kwargs)

    def construct(self):
        # Set the camera
        self.camera.frame.save_state()
        self.camera.frame.reorient(
            -23, 53, 0,
            self.grid.get_center(),
            self.grid.get_height() * 0.6
        )

        # Add the grid
        brace = Brace(self.grid, UP)
        label = brace.get_tex("N - 1")
        self.play(
            AnimationGroup(
                AnimationGroup(
                    self.camera.frame.animate(run_time=3.5).restore().scale(1.1, about_point=self.grid.get_bottom()),
                    self.grid.create(run_time=3.5),
                ),
                AnimationGroup(
                    GrowFromEdge(brace, DOWN, run_time=2),
                    Write(label, run_time=1)
                ),
                lag_ratio=0.6
            )
        )

        # Show the initial positions of the monsters
        num_monsters = len(self.grid.monsters)
        monster_numbers = Group()
        reveal_anims = []
        for i, monster in enumerate(sorted(self.grid.monsters, key=lambda m: -m.get_y())):
            number = Tex(
                R"\dots" if i == num_monsters - 2 else
                "N - 2" if i == num_monsters - 1 else
                str(i + 1),
                font_size=40
            ).set_color(
                RED_E
            ).set_stroke(
                width=5, color=BLACK, behind=True
            ).next_to(
                monster, UP, buff=0.275 if i == num_monsters - 2 else 0.15
            )
            monster_numbers.add(number)
            reveal_anims.append(
                AnimationGroup(
                    monster.animate_set_time(monster.BOB_END),
                    FadeIn(number, shift=UP * 0.2)
                )
            )
        self.play(AnimationGroup(*reveal_anims, lag_ratio=0.08))
        self.wait(0.3)

        # Show how each column has at most one monster
        rect = Rectangle(
            width=self.grid.get_col(0).get_width(),
            height=self.grid.get_col(0).get_height(),
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0
        ).move_to(
            self.grid.get_col(0)
        ).shift(
            OUT * 0.02
        )
        self.play(FadeIn(rect), run_time=0.6)
        free_columns = set(range(self.grid.n - 1))
        for (i, j) in self.grid.monster_positions:
            free_columns.remove(i)
        free_column = list(free_columns)[0]
        for col in range(1, free_column + 1):
            self.play(rect.animate.match_x(self.grid.get_col(col)), run_time=0.6)

        self.play(
            AnimationGroup(
                AnimationGroup(
                    FadeOut(brace),
                    FadeOut(label),
                    FadeOut(monster_numbers),
                    AnimationGroup(*[
                        monster.animate.set_opacity(0.7)
                        for monster in self.grid.monsters[::-1]
                    ])
                ),
                self.camera.frame.animate(run_time=2).restore()
            ),
        )

        # Execute the strategy
        turbo = TurboController(self)
        turbo.reveal_free_alleys = False
        turbo.move_speed = 10
        n = self.grid.n

        def brute_force():
            for col in range(n - 1):
                if turbo.try_col(col):
                    return
        brute_force()
        self.wait(2)

        # Change the positions of the monsters and show the new free column
        new_positions = get_random_monster_positions(n, free_column=n - 2)
        new_grid = TurboGrid(n, new_positions)
        new_grid.match_height(self.grid).move_to(self.grid)
        self.remove(self.grid, rect)
        self.add(new_grid)
        self.wait(2)

        self.grid = new_grid
        self.turbo = new_grid.turbo

        # Show the monsters and the free column
        shuffled_monsters = list(self.grid.monsters)
        random.shuffle(shuffled_monsters)
        rect.match_x(self.grid.get_col(n - 2))
        self.play(
            AnimationGroup(*[
                monster.animate_set_time(monster.BOB_END)
                for monster in shuffled_monsters
            ], lag_ratio=0.1),
            FadeIn(rect),
            self.camera.frame.animate(run_time=1).restore().scale(1.1, about_point=self.grid.get_bottom()),
            AnimationGroup(
                GrowFromEdge(brace, DOWN, run_time=1),
                Write(label, run_time=1.5)
            ),
        )
        self.wait(1)

        # Hide the monsters again
        self.play(
            AnimationGroup(*[
                monster.animate.set_opacity(0.7)
                for monster in self.grid.monsters[::-1]
            ])
        )

        # Run the strategy again
        turbo = TurboController(self)
        turbo.reveal_free_alleys = False
        turbo.move_speed = 25
        brute_force()
        self.wait(2)


class GetUnderneath(TurboScene):
    def __init__(self, *args, **kwargs):
        random.seed(1)
        n = 15
        # super().__init__(n, get_monster_staircase(n), *args, **kwargs)
        # super().__init__(n, get_monster_staircase_inverted(n), *args, **kwargs)
        super().__init__(n, get_random_monster_positions(n, hardcoded_monsters=[(0, 2)]), *args, **kwargs)

    def construct(self):
        # Add the grid
        self.add(self.grid, self.turbo)

        # # Show the initial positions of the monsters
        # self.play(
        #     AnimationGroup(
        #         *[
        #             monster.animate_set_time(monster.BOB_END)
        #             for monster in self.grid.monsters
        #         ],
        #         lag_ratio=0.3)
        # )
        # self.wait(0.3)

        # # Hide the monsters again
        # self.play(
        #     AnimationGroup(
        #         *[
        #             monster.animate_set_time(monster.BOB_START)
        #             for monster in self.grid.monsters[::-1]
        #         ],
        #         lag_ratio=0.3
        #     )
        # )

        # Execute the strategy
        turbo = TurboController(self)
        n = self.grid.n

        def get_underneath():
            # Try a column
            col = 0
            if turbo.try_col(col):
                return

            while True:
                # Move just before the last monster
                turbo.move_to_col(turbo.last_monster_pos[0])
                turbo.move_to_row(turbo.last_monster_pos[1] - 1)

                # Attempt to pass the monster on the right
                moves = [RIGHT, DOWN, DOWN, LEFT]
                found_monster = False
                for move in moves:
                    if not turbo.move(move):
                        found_monster = True
                        break
                # If successful, move to the bottom row
                if not found_monster:
                    turbo.move_to_row(n - 1)
                    return

        get_underneath()
        self.wait(2)

        # Change the positions of the monsters
        new_positions = get_random_monster_positions(n, hardcoded_monsters=[(0, 2), (1, 1)])
        new_grid = TurboGrid(n, new_positions)
        new_grid.match_height(self.grid).move_to(self.grid)
        self.remove(self.grid)
        self.add(new_grid)
        self.wait(1)

        self.grid = new_grid
        self.turbo = new_grid.turbo
        for monster in self.grid.monsters:
            monster.set_time(monster.BOB_END)
        self.wait(1)

        # Change the positions of the monsters to the second case
        new_positions = get_random_monster_positions(n, hardcoded_monsters=[(0, 2), (1, 3)])
        new_grid = TurboGrid(n, new_positions)
        new_grid.match_height(self.grid).move_to(self.grid)
        self.remove(self.grid)
        self.add(new_grid)
        self.wait(1)

        self.grid = new_grid
        self.turbo = new_grid.turbo
        for monster in self.grid.monsters:
            monster.set_time(monster.BOB_END)
        self.wait(1)

        # Hide the monsters
        for monster in self.grid.monsters:
            monster.set_time(monster.BOB_START)

        # Try the strategy again
        get_underneath()
        self.wait(2)

        # Try the strategy on many random arrangements
        for _ in range(10):
            new_positions = get_random_monster_positions(n)
            new_grid = TurboGrid(n, new_positions)
            new_grid.match_height(self.grid).move_to(self.grid)
            self.remove(self.grid)
            self.add(new_grid)

            self.grid = new_grid
            self.turbo = new_grid.turbo

            for monster in self.grid.monsters:
                monster.set_time(monster.BOB_END)
            self.wait(1)

            get_underneath()
        self.wait(2)

        # Try the strategy again with a diagonal wall of monsters
        new_positions = get_monster_staircase(n)
        new_grid = TurboGrid(n, new_positions)
        new_grid.match_height(self.grid).move_to(self.grid)
        self.remove(self.grid)
        self.add(new_grid)

        self.grid = new_grid
        self.turbo = new_grid.turbo

        self.play(
            AnimationGroup(
                *[
                    monster.animate_set_time(monster.BOB_END)
                    for monster in self.grid.monsters
                ],
                lag_ratio=0.3
            )
        )
        self.wait(0.3)

        brace = Brace(self.grid, UP)
        label = brace.get_tex("N - 1")
        self.play(
            AnimationGroup(
                self.camera.frame.animate(run_time=1).scale(1.1, about_point=self.grid.get_bottom()),
                AnimationGroup(
                    GrowFromEdge(brace, DOWN, run_time=1),
                    Write(label, run_time=1)
                ),
                lag_ratio=0.2
            )
        )

        get_underneath()


def perfect_quadrant_explorer_num_cols(k):
    if k <= 1:
        return 1
    return 2 * perfect_quadrant_explorer_num_cols(k - 1) + 1


def perfect_quadrant_explorer_num_rows(k):
    return perfect_quadrant_explorer_num_cols(k) + 1


class QuadrantExplorerPart1(TurboScene):
    def __init__(self, *args, **kwargs):
        random.seed(1)
        n = perfect_quadrant_explorer_num_rows(5)
        # super().__init__(n, get_monster_staircase(n), *args, **kwargs)
        # super().__init__(n, get_monster_staircase_inverted(n), *args, **kwargs)
        random.seed(2)
        super().__init__(n, get_random_monster_positions(n, hardcoded_monsters=[((n - 1) // 2, 12)]), *args, **kwargs)

    def construct(self):
        # Add the grid
        self.add(self.grid, self.turbo)

        # Turbo tries the middle column
        turbo = TurboController(self)
        turbo.move_speed = 2
        n = self.grid.n

        turbo.try_col((n - 1) // 2)
        self.wait(2)

        # Highlight the four quadrants
        rectangle_points = [
            [
                self.grid.get_tile(
                    0,
                    0
                ).get_corner(UL),
                self.grid.get_tile(
                    turbo.last_monster_pos[0] - 1,
                    turbo.last_monster_pos[1]
                ).get_corner(DR)
            ],
            [
                self.grid.get_tile(
                    turbo.last_monster_pos[0] + 1,
                    0
                ).get_corner(UL),
                self.grid.get_tile(
                    n - 2,
                    turbo.last_monster_pos[1]
                ).get_corner(DR)
            ],
            [
                self.grid.get_tile(
                    0,
                    turbo.last_monster_pos[1]
                ).get_corner(UL),
                self.grid.get_tile(
                    turbo.last_monster_pos[0] - 1,
                    n - 1
                ).get_corner(DR)
            ],
            [
                self.grid.get_tile(
                    turbo.last_monster_pos[0] + 1,
                    turbo.last_monster_pos[1]
                ).get_corner(UL),
                self.grid.get_tile(
                    n - 2,
                    n - 1
                ).get_corner(DR)
            ]
        ]
        rects = VGroup(*[
            Rectangle(
                width=pts[1][0] - pts[0][0],
                height=pts[1][1] - pts[0][1],
                fill_opacity=0.4,
                fill_color=YELLOW,
                stroke_width=0
            ).align_to(pts[0], UL)
            for pts in rectangle_points
        ]).match_z(self.grid.tiles)
        prev = VMobject()
        for rect in rects:
            self.play(FadeOut(prev), FadeIn(rect))
            prev = rect
        self.play(FadeOut(rects[-1]))

        # Zoom in on the lower-left quadrant
        self.camera.frame.save_state()
        lane2 = SurroundingRectangle(
            self.grid.get_row(turbo.last_monster_pos[1])[:turbo.last_monster_pos[0]],
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        self.play(
            self.camera.frame.animate.scale(0.6).move_to(rects[2]),
            self.turbo.move_to_position(0, turbo.last_monster_pos[1]),
            FadeIn(lane2),
            run_time=2
        )

        # Luckily get to the bottom (lower-left quadrant)
        self.grid.tiles.save_state()
        turbo.move_speed = 4
        moves = [
            RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, DOWN, RIGHT, DOWN, DOWN,
            LEFT, LEFT, LEFT, LEFT, DOWN, DOWN, RIGHT, RIGHT, DOWN, DOWN,
            RIGHT, DOWN, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, DOWN,
            DOWN, DOWN, LEFT, LEFT, LEFT, LEFT, LEFT, LEFT, UP, LEFT, LEFT,
            LEFT, DOWN, DOWN, DOWN, RIGHT, DOWN, DOWN, RIGHT, DOWN, DOWN,
            RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN
        ]
        for direction in moves:
            turbo.move(direction)
        self.wait(1)

        # Repeat for the lower-right
        self.wait(1)
        lane1 = lane2.copy().move_to(self.grid.get_row(turbo.last_monster_pos[1])[turbo.last_monster_pos[0] + 1:]).match_z(self.grid.tiles)
        self.play(
            self.grid.tiles.animate(run_time=2).restore(),
            self.camera.frame.animate(path_arc=-PI * 0.3, path_arc_axis=DOWN, run_time=2).move_to(rects[3]),
            FadeOut(lane2, run_time=2),
            self.turbo.move_to_position(turbo.last_monster_pos[0] + 1, turbo.last_monster_pos[1], run_time=2),
            self.turbo.time_tracker.animate(run_time=0.5).set_value(self.turbo.RIGHT_START),
            FadeIn(lane1, run_time=2)
        )

        moves = [
            RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, RIGHT, RIGHT, RIGHT,
            RIGHT, DOWN, DOWN, DOWN, DOWN, LEFT, LEFT, DOWN, DOWN, DOWN,
            DOWN, DOWN, DOWN, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, UP, UP,
            UP, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN, DOWN, DOWN, LEFT,
            LEFT, LEFT, DOWN, DOWN, DOWN
        ]
        for direction in moves:
            turbo.move(direction)
        self.wait(1)

        # Show a diagonal wall of monsters blocking off the section, moving down iteratively until there's a free column
        original_monster_pos = turbo.last_monster_pos
        for i in range(5):
            hardcoded_monsters = get_partial_monster_staircase(original_monster_pos[0] + 1, n - 2, original_monster_pos[1] + 1 + i, n - 2)
            hardcoded_monsters += [(original_monster_pos[0], original_monster_pos[1] + i)]
            self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=hardcoded_monsters))
            self.play(self.grid.reveal_monster(*hardcoded_monsters[-1]), run_time=0.001)
            monster = self.grid.get_monster(*hardcoded_monsters[-1])
            monster.set_time(monster.X_START)
            self.play(self.turbo.move_to_position(original_monster_pos[0] + 1, original_monster_pos[1] + i), run_time=0.001)
            if i == 0:
                self.play(
                    AnimationGroup(
                        *[
                            monster.animate_set_time(monster.BOB_END)
                            for monster in self.grid.monsters[:len(hardcoded_monsters) - 1]
                        ],
                        lag_ratio=0.3
                    )
                )
                self.wait(1)
                self.play(self.camera.frame.animate.restore())
            else:
                for monster in self.grid.monsters[:len(hardcoded_monsters) - 1]:
                    monster.set_time(monster.BOB_END)
                self.wait(1)

        # Highlight the empty column
        lane3 = SurroundingRectangle(
            self.grid.get_col(n - 2)[hardcoded_monsters[-1][1] + 1:],
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        self.play(FadeIn(lane3))
        self.wait(2)

        # Show the same thing on the left side
        lane4 = SurroundingRectangle(
            self.grid.get_col(hardcoded_monsters[-1][0] - 1)[hardcoded_monsters[-1][1] + 1:],
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        self.grid.monsters.generate_target()
        self.grid.monsters.target[:len(hardcoded_monsters) - 1].shift(
            LEFT * (self.grid.monsters[0].get_x() - self.grid.get_col(0).get_x())
        )
        self.play(
            FadeOut(lane3),
            self.turbo.animate.match_x(self.grid.monsters.target[0]),
            MoveToTarget(self.grid.monsters)
        )
        self.play(FadeIn(lane4))

        # Show that there are more columns than there are monsters
        brace1 = Brace(lane1, UP).align_to(self.grid.get_row(hardcoded_monsters[-1][1]).get_top(), DOWN)
        brace2 = Brace(lane2, UP).align_to(self.grid.get_row(hardcoded_monsters[-1][1]).get_top(), DOWN)
        label = Group(Tex(R"\# \text{cols} > \#"), DummyMonster()).arrange(buff=0.1).scale(0.8).next_to(brace1, UP, buff=0.2)
        label1 = Group(BackgroundRectangle(label, buff=0.15).round_corners(0.2), label)
        label2 = label1.copy().match_x(brace2)
        self.play(
            GrowFromEdge(brace1, DOWN),
            GrowFromEdge(brace2, DOWN),
            AnimationGroup(FadeIn(label1[0], run_time=2), Write(label1[1][0]), FadeIn(label1[1][1]), lag_ratio=0.3),
            AnimationGroup(FadeIn(label2[0], run_time=2), Write(label2[1][0]), FadeIn(label2[1][1]), lag_ratio=0.3)
        )
        self.wait(2)

        # Set up the initial monster in the lower half again
        original_monster_pos = hardcoded_monsters[-1]
        for i in [0, -1, -2, -3, -4, -5, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3]:
            hardcoded_monsters = [(original_monster_pos[0], original_monster_pos[1] + i)]
            self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=hardcoded_monsters))
            monster = self.grid.get_monster(*hardcoded_monsters[0])
            self.play(self.grid.reveal_monster(*hardcoded_monsters[-1]), run_time=0.001)
            monster.set_time(monster.X_START)
            self.wait(0.1)

        # Turbo tries to get around to the left
        self.camera.frame.save_state()
        turbo.move_speed = 5
        turbo.move_to_col(hardcoded_monsters[0][0])
        self.set_camera_target_position(0, 0, 0, (-0.01, -1.64, 0.02), 4.17, drift_time=3)
        turbo.move_to_row(hardcoded_monsters[0][1] - 1)
        self.wait(0.5)
        turbo.move_speed = 1
        turbo.move(LEFT)
        turbo.move(DOWN)

        # Highlight the lane to the left
        monster_tile = self.grid.get_tile(*hardcoded_monsters[0])
        lane = lane1.copy().match_y(monster_tile).align_to(monster_tile.get_left(), RIGHT)
        self.play(FadeIn(lane))
        self.wait(0.5)

        # Highlight the full lower-left quadrant
        quadrant = lane.copy().stretch_to_fit_height(
            self.grid.get_col(0)[hardcoded_monsters[0][1]:].get_height()
        ).align_to(
            lane, UP
        ).set_opacity(
            0.35
        ).set_fill(
            opacity=0.1, color=YELLOW
        ).set_stroke(
            width=5, color=YELLOW, opacity=1
        ).scale(1.01)
        self.play(ReplacementTransform(lane, quadrant))
        self.wait(1)

        # Show the case where turbo gets blocked
        hardcoded_monsters += [(hardcoded_monsters[0][0] - 1, hardcoded_monsters[0][1] - 1)]
        hardcoded_monsters += [
            (hardcoded_monsters[0][0] + i + 1, num)
            for i, num in enumerate([23, 27, 25, 30, 20, 28, 29, 22, 21, 24])
        ]
        new_grid = TurboGrid(n, get_random_monster_positions(n, hardcoded_monsters=hardcoded_monsters))
        new_grid.match_height(self.grid).move_to(self.grid)
        self.clear()
        self.add(new_grid)

        self.grid = new_grid
        self.turbo = new_grid.turbo

        monster = self.grid.get_monster(*hardcoded_monsters[0])
        monster.set_time(monster.X_START)
        for tile in (
            list(self.grid.get_col(hardcoded_monsters[0][0])[1:-1]) +
            list(self.grid.get_row(hardcoded_monsters[0][1])) +
            [self.grid.get_tile(*hardcoded_monsters[0])]
        ):
            tile.rotate(PI * 0.5).flip(axis=RIGHT)
        self.play(self.turbo.move_to_position(hardcoded_monsters[0][0], hardcoded_monsters[0][1] - 1, run_time=0.001))
        self.wait(1)

        turbo.move(LEFT)
        turbo.move_speed = 100
        turbo.move_to_col(hardcoded_monsters[0][0])
        turbo.move_speed = 3
        turbo.move_to_row(hardcoded_monsters[0][1] - 1)
        turbo.move_speed = 1
        turbo.move(RIGHT)
        turbo.move(DOWN)

        # Highlight the lane to the right
        lane = lane1.copy().match_y(monster_tile).align_to(monster_tile.get_right(), LEFT)
        self.play(FadeIn(lane))
        self.wait(0.5)

        # Highlight the full lower-right quadrant
        quadrant = lane.copy().stretch_to_fit_height(
            self.grid.get_col(0)[hardcoded_monsters[0][1]:].get_height()
        ).align_to(
            lane, UP
        ).set_fill(
            opacity=0.1, color=YELLOW
        ).set_stroke(
            width=5, color=YELLOW, opacity=1
        ).scale(1.01)
        self.play(ReplacementTransform(lane, quadrant))
        self.wait(2)

        # Show the maximum size of the subproblems
        self.wait(2)
        brace = Brace(quadrant, UP, buff=0)
        label = brace.get_tex(R"\le \frac{N}{2}", font_size=30).set_stroke(width=5, color=BLACK, behind=True)
        self.play(AnimationGroup(GrowFromEdge(brace, DOWN), Write(label), lag_ratio=0.6), run_time=2)

        # Brute force the right side
        def brute_force():
            for col in range(hardcoded_monsters[0][0] + 1, n - 1):
                if turbo.try_col(col):
                    return
                turbo.move_to_col(hardcoded_monsters[0][0])
                turbo.move_to_row(hardcoded_monsters[0][1] - 1)
                turbo.move(RIGHT)
                turbo.move(DOWN)
        turbo.move_speed = 10
        brute_force()


class QuadrantExplorerPart2(TurboScene):
    def __init__(self, *args, **kwargs):
        random.seed(1)
        n = perfect_quadrant_explorer_num_rows(5)
        # super().__init__(n, get_monster_staircase(n), *args, **kwargs)
        # super().__init__(n, get_monster_staircase_inverted(n), *args, **kwargs)
        random.seed(2)
        super().__init__(n, get_random_monster_positions(n, free_column=(n - 1) // 2), *args, **kwargs)

    def construct(self):
        # Add the grid
        self.add(self.grid, self.turbo)

        # Turbo tries the middle column
        turbo = TurboController(self)
        turbo.move_speed = 2
        n = self.grid.n

        turbo.move_speed = 10
        turbo.try_col((n - 1) // 2)
        self.wait(2)

        # Reset and run again, finding a monster in the lower half
        self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=[((n - 1) // 2, 19)]))
        turbo.try_col((n - 1) // 2)
        self.wait(1)

        # Highlight the lower half
        lower_half_rect = Rectangle(
            width=self.grid.get_width(),
            height=self.grid.get_col(0)[n // 2:].get_height(),
            fill_opacity=0.4,
            fill_color=YELLOW,
            stroke_width=0
        ).match_x(self.grid).align_to(self.grid.get_col(0)[n // 2:], UP)
        self.play(FadeIn(lower_half_rect))
        self.play(FadeOut(lower_half_rect))

        # Try getting around the monster on the left
        turbo.move_to_col((n - 1) // 2)
        turbo.move_to_row(turbo.last_monster_pos[1] - 1)
        turbo.move_speed = 2
        turbo.move(LEFT)
        turbo.move(DOWN)
        self.wait(1)

        # Highlight the lower-left quadrant
        def get_quadrants(last_monster_pos=turbo.last_monster_pos):
            rectangle_points = [
                [
                    self.grid.get_tile(
                        0,
                        0
                    ).get_corner(UL),
                    self.grid.get_tile(
                        last_monster_pos[0] - 1,
                        last_monster_pos[1] - 1
                    ).get_corner(DR)
                ],
                [
                    self.grid.get_tile(
                        last_monster_pos[0] + 1,
                        0
                    ).get_corner(UL),
                    self.grid.get_tile(
                        n - 2,
                        last_monster_pos[1] - 1
                    ).get_corner(DR)
                ],
                [
                    self.grid.get_tile(
                        0,
                        last_monster_pos[1]
                    ).get_corner(UL),
                    self.grid.get_tile(
                        last_monster_pos[0] - 1,
                        n - 2
                    ).get_corner(DR)
                ],
                [
                    self.grid.get_tile(
                        last_monster_pos[0] + 1,
                        last_monster_pos[1]
                    ).get_corner(UL),
                    self.grid.get_tile(
                        n - 2,
                        n - 2
                    ).get_corner(DR)
                ]
            ]
            return VGroup(*[
                Rectangle(
                    width=pts[1][0] - pts[0][0],
                    height=pts[1][1] - pts[0][1],
                    fill_opacity=0.4,
                    fill_color=YELLOW,
                    stroke_width=0
                ).align_to(pts[0], UL)
                for pts in rectangle_points
            ]).match_z(self.grid.tiles)
        quadrants = get_quadrants()
        self.play(FadeIn(quadrants[2]))
        self.wait(1)

        # Reset to a version where turbo gets blocked on the left
        original_monster_pos = turbo.last_monster_pos
        self.reset_grid(monster_positions=[original_monster_pos, (original_monster_pos[0] - 1, original_monster_pos[1] - 1)])

        monster = self.grid.get_monster(*original_monster_pos)
        monster.set_time(monster.X_START)
        for tile in (
            list(self.grid.get_col(original_monster_pos[0])[1:-1]) +
            list(self.grid.get_row(original_monster_pos[1])) +
            [self.grid.get_tile(*original_monster_pos)]
        ):
            tile.rotate(PI * 0.5).flip(axis=RIGHT)
        self.play(self.turbo.move_to_position(original_monster_pos[0], original_monster_pos[1] - 1, run_time=0.001))
        self.wait(0.5)

        turbo.move(LEFT)
        turbo.move_speed = 100
        turbo.move_to_col(original_monster_pos[0])
        turbo.move_to_row(original_monster_pos[1] - 1)
        turbo.move_speed = 1
        turbo.move(RIGHT)
        turbo.move(DOWN)

        # Highlight the lower-right quadrant
        self.play(FadeIn(quadrants[3]))
        self.wait(2)

        # Size the whole board as N, then shrink it to the lower-right subproblem
        if False:
            # Box in the whole grid as size N rows, with the brace on the left, shifting the camera over briefly to fit it
            box = SurroundingRectangle(
                self.grid.tiles,
                fill_opacity=0,
                stroke_width=4,
                stroke_color=YELLOW,
                buff=0
            ).match_z(self.grid.tiles)
            brace = Brace(box, LEFT, buff=0).set_z_index(1000)
            label = brace.get_tex("N", font_size=56).shift(LEFT * 0.06).set_stroke(width=5, color=BLACK, behind=True).set_z_index(1000)
            self.camera.frame.save_state()
            self.play(
                FadeOut(quadrants[3]),
                FadeIn(box),
                AnimationGroup(GrowFromEdge(brace, RIGHT), Write(label), lag_ratio=0.1),
                self.camera.frame.animate.scale(1.12, about_point=self.grid.get_right())
            )
            self.wait(1)

            # Shrink the box down to the lower-right subproblem, labeled at most N/2
            quadrant_box = SurroundingRectangle(
                Group(
                    self.grid.get_tile(original_monster_pos[0] + 1, original_monster_pos[1]),
                    self.grid.get_tile(n - 2, n - 1)
                ),
                fill_opacity=0,
                stroke_width=4,
                stroke_color=YELLOW,
                buff=0
            ).match_z(self.grid.tiles)
            new_brace = Brace(quadrant_box, LEFT, buff=0).set_z_index(1000)
            new_label = new_brace.get_tex(R"\le \frac{N}{2}", font_size=42).set_stroke(width=5, color=BLACK, behind=True).set_z_index(1000)
            self.play(
                ReplacementTransform(box, quadrant_box),
                ReplacementTransform(brace, new_brace),
                TransformMatchingShapes(label, new_label, run_time=1),
                self.camera.frame.animate.restore()
            )
            self.wait(2)

            # Hide a monster in every column of the subproblem along a diagonal wall running down and to the right of the initial monster to the bottom of the board
            if False:
                wall = get_partial_monster_staircase(original_monster_pos[0] + 1, n - 2, original_monster_pos[1] + 1, n - 2)
                for monster_pos in wall:
                    new_monster = Monster(self.grid, *monster_pos).set_z_index(200)
                    self.grid.monsters.add(new_monster)
                    self.grid.monster_positions.append(monster_pos)
                    self.grid.get_tile(*monster_pos).set_has_monster(True)
                    self.add(new_monster)

                # Brute force the subproblem, which now costs a life for every column of the wall
                def brute_force():
                    for col in range(original_monster_pos[0] + 1, n - 1):
                        if turbo.try_col(col):
                            return
                        turbo.move_to_col(original_monster_pos[0])
                        turbo.move_to_row(original_monster_pos[1] - 1)
                        turbo.move(RIGHT)
                        turbo.move(DOWN)
                turbo.move_speed = 10
                brute_force()

            # Hide a monster in every column of the subproblem but one near the end
            blocking_rows = [23, 27, 25, 30, 20, 28, 29, 22, 21, 24, 26]
            for i, row in enumerate(blocking_rows):
                monster_pos = (original_monster_pos[0] + 1 + i, row)
                new_monster = Monster(self.grid, *monster_pos).set_z_index(200)
                self.grid.monsters.add(new_monster)
                self.grid.monster_positions.append(monster_pos)
                self.grid.get_tile(*monster_pos).set_has_monster(True)
                self.add(new_monster)

            # Brute force the subproblem
            def brute_force():
                for col in range(original_monster_pos[0] + 1, n - 1):
                    if turbo.try_col(col):
                        return
                    turbo.move_to_col(original_monster_pos[0])
                    turbo.move_to_row(original_monster_pos[1] - 1)
                    turbo.move(RIGHT)
                    turbo.move(DOWN)
            turbo.move_speed = 10
            brute_force()

        # Move the initial monster above the halfway point
        for i in range(7):
            hardcoded_monsters = [(original_monster_pos[0], original_monster_pos[1] - i)]
            self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=hardcoded_monsters))
            monster = self.grid.get_monster(*hardcoded_monsters[0])
            monster.set_time(monster.X_START)
            for tile in (
                list(self.grid.get_col(hardcoded_monsters[0][0])[1:-1]) +
                list(self.grid.get_row(hardcoded_monsters[0][1])) +
                [self.grid.get_tile(*hardcoded_monsters[0])]
            ):
                tile.rotate(PI * 0.5).flip(axis=RIGHT)
            self.wait(0.2)

        # Show the key property
        half_row_1 = self.grid.get_row(hardcoded_monsters[0][1])[:hardcoded_monsters[0][0]]
        brace1 = Brace(
            half_row_1, DOWN
        ).align_to(
            half_row_1.get_top(), UP
        )
        half_row_2 = self.grid.get_row(hardcoded_monsters[0][1])[hardcoded_monsters[0][0] + 1:]
        brace2 = Brace(
            half_row_2, DOWN
        ).align_to(
            half_row_2.get_top(), UP
        )
        label = Group(Tex(R"\# \text{cols} > \#"), DummyMonster()).arrange(buff=0.1).scale(0.8).next_to(brace1, DOWN, buff=0.2)
        label1 = Group(BackgroundRectangle(label, buff=0.15).round_corners(0.2), label)
        label2 = label1.copy().match_x(brace2)
        quadrants = get_quadrants(last_monster_pos=hardcoded_monsters[0])
        self.play(
            FadeIn(quadrants[0]),
            FadeIn(quadrants[1]),
            GrowFromEdge(brace1, UP),
            GrowFromEdge(brace2, UP),
            AnimationGroup(FadeIn(label1[0], run_time=2), Write(label1[1][0]), FadeIn(label1[1][1]), lag_ratio=0.3),
            AnimationGroup(FadeIn(label2[0], run_time=2), Write(label2[1][0]), FadeIn(label2[1][1]), lag_ratio=0.3)
        )
        self.wait(2)

        # Show the monster positions and the free column
        free_column_1 = 4
        free_column_2 = 25
        lane1 = quadrants[0].copy().surround(self.grid.get_col(free_column_1)[:hardcoded_monsters[0][1]], buff=0)
        lane2 = quadrants[1].copy().surround(self.grid.get_col(free_column_2)[:hardcoded_monsters[0][1]], buff=0)
        self.play(
            ReplacementTransform(quadrants[0], lane1),
            ReplacementTransform(quadrants[1], lane2),
            AnimationGroup(
                *[
                    monster.animate_set_time(monster.BOB_END)
                    for monster in self.grid.monsters if monster.position[1] < hardcoded_monsters[0][1]
                ],
                lag_ratio=0.3
            )
        )
        self.wait(1)

        # Focus back on the quadrants
        self.play(
            FadeOut(Group(brace1, label1, brace2, label2, lane1, lane2)),
            AnimationGroup(
                *[
                    monster.animate_set_time(monster.BOB_START)
                    for monster in self.grid.monsters[::-1] if monster.position[1] < hardcoded_monsters[0][1]
                ],
                lag_ratio=0.1
            ),
            self.camera.frame.animate(run_time=3).reorient(0, 0, 0, (0.01, 1.79, 0.00), 4.16)
        )
        self.wait(2)

        # Pretend turbo gets to the middle row
        self.play(self.turbo.move_to_position(10, hardcoded_monsters[0][1], path_arc=-PI * 0.3, run_time=2))
        self.wait(1)

        # Turbo paces back and forth as he contemplates getting to the bottom
        self.camera.frame.save_state()
        self.set_camera_target_position(0, 0, 0, (0.03, -1.47, 0.00), 4.47, drift_time=3)
        turbo.move_speed = 5
        turbo.move_to_col(hardcoded_monsters[0][0] - 1)
        turbo.move_to_col(0)
        turbo.move_to_col(hardcoded_monsters[0][0] - 1)
        self.wait(1)

        # Reset
        self.play(
            self.camera.frame.animate(run_time=2).restore(),
            self.turbo.move_to_position(0, 0, path_arc=PI * 0.3, run_time=3)
        )

        # Turbo finds a monster
        turbo.move_speed = 7
        turbo.move_to_col(3)
        turbo.move_to_row(hardcoded_monsters[0][1])

        # Pretend turbo gets to the middle row again
        self.play(self.turbo.move_to_position(10, hardcoded_monsters[0][1], path_arc=-PI * 0.3, run_time=2))

        # Turbo uses the free column to get to the bottom
        self.camera.frame.save_state()
        self.set_camera_target_position(0, 0, 0, (0.03, -1.47, 0.00), 4.47, drift_time=3)
        turbo.move_speed = 5
        turbo.move_to_col(turbo.last_monster_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)

        # Show the case where no monster is found
        self.play(
            self.camera.frame.animate(run_time=2).restore(),
            self.turbo.move_to_position(0, 0, path_arc=PI * 0.3, run_time=2),
            self.turbo.time_tracker.animate.set_value(self.turbo.RIGHT_START)
        )
        self.wait(1)
        self.reset_grid(monster_positions=hardcoded_monsters + [(3, 7)])
        self.play(self.grid.reveal_monster(*hardcoded_monsters[0]), run_time=0.001)
        monster = self.grid.get_monster(*hardcoded_monsters[0])
        monster.set_time(monster.X_START)
        self.grid.save_state()
        self.wait(1)

        turbo.move_speed = 10
        free_col = 11
        turbo.move_to_col(free_col)
        turbo.move_to_row(hardcoded_monsters[0][1])
        self.wait(0.5)

        # Do a comprehensive sweep to find a monster
        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(0):
                    break
            else:
                if not turbo.move_to_col(hardcoded_monsters[0][0] - 1):
                    break

        # Use it to get to the bottom
        turbo.move_to_col(free_col)
        self.set_camera_target_position(0, 0, 0, (0.03, -1.47, 0.00), 4.47, drift_time=2)
        turbo.move_to_row(hardcoded_monsters[0][1])
        turbo.move_to_col(turbo.last_monster_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)

        # Show the case where no monster is found in the upper left at all
        monster = self.grid.get_monster(*turbo.last_monster_pos)
        monster.set_time(monster.BOB_START)
        self.play(
            self.camera.frame.animate(run_time=2).restore(),
            self.grid.animate(run_time=3).restore(),
            self.turbo.move_to_position(0, 0, path_arc=PI * 0.3, run_time=2.3),
            self.turbo.time_tracker.animate.set_value(self.turbo.RIGHT_START)
        )
        self.reset_grid(
            monster_positions=hardcoded_monsters + [(25, hardcoded_monsters[0][1] - 1)] + get_partial_monster_staircase(
                0, hardcoded_monsters[0][0] - 1, hardcoded_monsters[0][1] + 1, n - 2
            )
        )
        monster = self.grid.get_monster(*hardcoded_monsters[0])
        self.play(
            self.grid.reveal_monster(*hardcoded_monsters[0]),
            monster.animate_set_time(monster.X_START),
            run_time=0.001
        )

        turbo.move_to_col(free_col)
        turbo.move_to_row(hardcoded_monsters[0][1])
        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(0):
                    break
            else:
                if not turbo.move_to_col(hardcoded_monsters[0][0] - 1):
                    break
        self.wait(2)

        # Show the lower section being blocked off
        self.play(
            self.camera.frame.animate.reorient(0, 0, 0, (0.03, -1.47, 0.00), 4.47),
            AnimationGroup(*[
                monster.animate_set_time(monster.BOB_END)
                for monster in self.grid.monsters[2:]
            ], lag_ratio=0.3),
            run_time=2
        )
        self.wait(1)

        # Focus back on the upper quadrants
        self.play(
            self.camera.frame.animate.restore(),
            AnimationGroup(*[
                FadeOut(monster)
                for monster in self.grid.monsters[2:][::-1]
            ]),
            run_time=2
        )
        self.wait(1)

        # Turbo finds the monster in the upper-right instead, and uses it to get to the bottom
        turbo.move_speed = 1
        turbo.move(UP)
        turbo.move(RIGHT)
        turbo.move(RIGHT)
        self.wait(1)

        free_col = 27
        turbo.move_speed = 10
        turbo.move_to_col(free_col)
        turbo.move_to_row(hardcoded_monsters[0][1])

        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(hardcoded_monsters[0][0] + 1):
                    break
            else:
                if not turbo.move_to_col(n - 2):
                    break
        turbo.move_to_col(free_col)
        self.set_camera_target_position(0, 0, 0, (0.03, -1.47, 0.00), 4.47, drift_time=2)
        turbo.move_to_row(hardcoded_monsters[0][1])
        turbo.move_to_col(turbo.last_monster_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)


class QuadrantExplorerPart3(TurboScene):
    def __init__(self, *args, **kwargs):
        random.seed(1)
        n = perfect_quadrant_explorer_num_rows(5)
        # super().__init__(n, get_monster_staircase(n), *args, **kwargs)
        # super().__init__(n, get_monster_staircase_inverted(n), *args, **kwargs)
        random.seed(2)
        super().__init__(n, [], *args, **kwargs)

    def construct(self):
        # Add the grid
        turbo = TurboController(self)
        turbo.move_speed = 10
        n = self.grid.n
        hardcoded_monsters = [((n - 1) // 2, 12)]
        hardcoded_monsters += [
            (0, 4),
            (1, 5),
            (2, 3),
            (3, 7),
            (4, 9),
            (5, 6),
            (6, 8),
            (7, 11)
        ]
        self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=hardcoded_monsters))
        monster = self.grid.get_monster(*hardcoded_monsters[0])
        self.play(
            self.grid.reveal_monster(*hardcoded_monsters[0]),
            monster.animate_set_time(monster.X_START),
            run_time=0.001
        )

        # Highlight the lower half
        lower_half_rect = Rectangle(
            width=self.grid.get_width(),
            height=self.grid.get_col(0)[n // 2:].get_height(),
            fill_opacity=0.4,
            fill_color=YELLOW,
            stroke_width=0
        ).match_x(self.grid).align_to(self.grid.get_col(0)[n // 2:], UP)
        self.play(FadeIn(lower_half_rect))
        self.play(lower_half_rect.animate.set_color(RED))
        self.play(FadeOut(lower_half_rect))
        self.wait(2)

        # Show the most adversarial case for the upper-left quadrant, a diagonal wall of monsters all the way down to the row of the initial monster
        if False:
            original_positions = list(self.grid.monster_positions)
            wall = get_partial_monster_staircase(0, hardcoded_monsters[0][0] - 1, 1, hardcoded_monsters[0][1] - 1)
            self.reset_grid(monster_positions=get_random_monster_positions(n, hardcoded_monsters=[hardcoded_monsters[0]] + wall))
            monster = self.grid.get_monster(*hardcoded_monsters[0])
            self.play(
                self.grid.reveal_monster(*hardcoded_monsters[0]),
                monster.animate_set_time(monster.X_START),
                run_time=0.001
            )
            wall_monsters = list(self.grid.monsters[1:len(wall) + 1])
            self.play(
                AnimationGroup(*[monster.animate_set_time(monster.BOB_END) for monster in wall_monsters], lag_ratio=0.1)
            )
            self.wait(1)
            self.play(
                AnimationGroup(*[monster.animate_set_time(monster.BOB_START) for monster in wall_monsters[::-1]], lag_ratio=0.1)
            )
            self.wait(1)

            # Brute force the upper-left quadrant, which now costs a life for every column of the wall
            def brute_force():
                for col in range(hardcoded_monsters[0][0] - 1):
                    turbo.move_to_col(col)
                    if turbo.move_to_row(hardcoded_monsters[0][1]):
                        return
            brute_force()
            self.wait(2)

            # Get underneath one of the monsters and go to the bottom
            turbo.move_to_col(wall[-1][0])
            turbo.move_to_row(n - 1)
            self.wait(1)

        # Try to brute force the upper-left quadrant
        def brute_force():
            for col in range(hardcoded_monsters[0][0] - 1):
                turbo.move_to_col(col)
                if turbo.move_to_row(hardcoded_monsters[0][1]):
                    return
        brute_force()
        self.wait(2)

        # Get underneath one of the monsters and go to the bottom
        turbo.move_to_col(3)
        turbo.move_to_row(n - 1)
        self.wait(1)

        # Do the case where no monster is found
        hardcoded_monsters = [((n - 1) // 2, 12), (7, 3)]
        self.reset_grid(monster_positions=hardcoded_monsters)
        monster = self.grid.get_monster(*hardcoded_monsters[0])
        self.play(
            self.grid.reveal_monster(*hardcoded_monsters[0]),
            monster.animate_set_time(monster.X_START),
            run_time=0.001
        )
        self.wait(1)
        turbo.move_to_col(3)
        turbo.move_to_row(hardcoded_monsters[0][1])
        self.wait(0.5)

        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(0):
                    break
            else:
                if not turbo.move_to_col(hardcoded_monsters[0][0] - 1):
                    break
        turbo.move_to_col(3)
        turbo.move_to_row(hardcoded_monsters[0][1])
        turbo.move_to_col(turbo.last_monster_pos[0])
        turbo.move_to_row(n - 1)

        # Show the case where no monster is found in the upper left at all
        self.reset_grid(
            monster_positions=[hardcoded_monsters[0]] + [(25, hardcoded_monsters[0][1] - 1)] + get_partial_monster_staircase_inverted(
                0, hardcoded_monsters[0][0] - 1, hardcoded_monsters[0][1] + 1, n - 2
            )
        )
        monster = self.grid.get_monster(*hardcoded_monsters[0])
        self.play(
            self.grid.reveal_monster(*hardcoded_monsters[0]),
            monster.animate_set_time(monster.X_START),
            run_time=0.001
        )

        turbo.move_to_col(3)
        turbo.move_to_row(hardcoded_monsters[0][1])
        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(0):
                    break
            else:
                if not turbo.move_to_col(hardcoded_monsters[0][0] - 1):
                    break

        # Reveal the diagonal wall of monsters blocking off the lower section, then fade it away
        if False:
            # Show the lower section being blocked off
            self.play(
                AnimationGroup(*[
                    monster.animate_set_time(monster.BOB_END)
                    for monster in self.grid.monsters[2:]
                ], lag_ratio=0.3),
                run_time=2
            )
            self.wait(1)

            # Focus back on the upper quadrants
            self.play(
                AnimationGroup(*[
                    FadeOut(monster)
                    for monster in self.grid.monsters[2:][::-1]
                ]),
                run_time=2
            )
            self.wait(1)

        # Turbo finds the monster in the upper-right instead, and uses it to get to the bottom
        turbo.move_speed = 4
        turbo.move(UP)
        turbo.move(RIGHT)
        turbo.move(RIGHT)

        free_col = 27
        turbo.move_speed = 10
        turbo.move_to_col(free_col)
        turbo.move_to_row(hardcoded_monsters[0][1])

        for row in range(hardcoded_monsters[0][1], 0, -1):
            if not turbo.move_to_row(row):
                break
            if row % 2 == 0:
                if not turbo.move_to_col(hardcoded_monsters[0][0] + 1):
                    break
            else:
                if not turbo.move_to_col(n - 2):
                    break
        turbo.move_to_col(free_col)
        turbo.move_to_row(hardcoded_monsters[0][1])
        turbo.move_to_col(turbo.last_monster_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)


class BinarySearchIntroduction(TurboScene):
    def __init__(self, *args, **kwargs):
        random.seed(1)
        n = perfect_quadrant_explorer_num_rows(5)
        random.seed(2)
        super().__init__(n, [], *args, **kwargs)

    def construct(self):
        # Add the grid
        self.add(self.grid, self.turbo)
        turbo = TurboController(self)
        n = self.grid.n
        mid_col = (n - 1) // 2

        # Fade in the first monster just below the halfway point, from above
        half_row = n // 2
        monster1_pos = (mid_col, half_row)
        self.reset_grid(monster_positions=[monster1_pos])
        monster1 = self.grid.get_monster(*monster1_pos)
        monster1.set_time(monster1.BOB_END)
        self.play(FadeIn(monster1, shift=DOWN * 3), run_time=2)
        self.wait(0.5)

        # Fade in a second monster up and to the left
        monster2_pos = (mid_col - 1, half_row - 1)
        quadrant_cols = list(range(monster1_pos[0] + 1, n - 1))
        quadrant_rows = list(range(monster1_pos[1] + 1, n - 1))
        random.shuffle(quadrant_rows)
        quadrant_monsters = list(zip(quadrant_cols[:-1], quadrant_rows))
        self.reset_grid(monster_positions=[monster1_pos, monster2_pos] + quadrant_monsters)
        monster1 = self.grid.get_monster(*monster1_pos)
        monster1.set_time(monster1.BOB_END)
        monster2 = self.grid.get_monster(*monster2_pos)
        monster2.set_time(monster1.BOB_END)
        self.play(FadeIn(monster2, shift=IN * 0.3))
        self.wait(0.5)

        # Show that turbo doesn't know the monsters are there yet
        self.play(
            monster1.animate.set_opacity(0.7),
            monster2.animate.set_opacity(0.7)
        )
        self.wait(1)

        # Turbo tries the middle column, and finds the first monster
        turbo.move_speed = 10
        turbo.try_col(mid_col)

        # Turbo tries to get around to the left, and finds the second monster
        turbo.move_to_col(mid_col)
        turbo.move_to_row(monster1_pos[1] - 1)
        turbo.move_speed = 2
        turbo.move(LEFT)

        # Turbo reaches the free lane to the right instead
        turbo.move_speed = 10
        turbo.move_to_col(mid_col)
        turbo.move_to_row(monster1_pos[1] - 1)
        turbo.move(RIGHT)
        turbo.move(DOWN)

        # Highlight the whole grid as size N
        box = SurroundingRectangle(
            self.grid.tiles,
            fill_opacity=0,
            stroke_width=4,
            stroke_color=YELLOW,
            buff=0
        ).match_z(self.grid.tiles)
        brace = Brace(box, LEFT, buff=0).set_z_index(1000)
        label = brace.get_tex("N").set_stroke(width=5, color=BLACK, behind=True).set_z_index(1000)
        self.play(
            FadeIn(box),
            AnimationGroup(GrowFromEdge(brace, RIGHT), Write(label), lag_ratio=0.1)
        )

        # Shrink the highlight down to the bottom-right quadrant, sized N/2
        quadrant_box = SurroundingRectangle(
            Group(*[
                self.grid.get_tile(i, j)
                for i in range(monster1_pos[0] + 1, n - 1)
                for j in range(monster1_pos[1], n)
            ]),
            fill_opacity=0,
            stroke_width=4,
            stroke_color=YELLOW,
            buff=0
        ).match_z(self.grid.tiles)
        new_brace = Brace(quadrant_box, LEFT, buff=0).set_z_index(1000)
        new_label = new_brace.get_tex(R"\approx \frac{N}{2}", font_size=35).set_stroke(width=5, color=BLACK, behind=True).set_z_index(1000)
        self.play(
            ReplacementTransform(box, quadrant_box),
            ReplacementTransform(brace, new_brace),
            TransformMatchingShapes(label, new_label, run_time=1)
        )
        self.wait(2)

        # Show the most adversarial case for the subproblem, a diagonal wall of monsters all the way down to the bottom of the board
        if False:
            wall = get_partial_monster_staircase(monster1_pos[0] + 1, n - 2, monster1_pos[1] + 1, n - 2)
            self.reset_grid(monster_positions=[monster1_pos, monster2_pos] + wall)
            self.add(quadrant_box, new_brace, new_label)
            known_tiles = []
            for pos in [monster1_pos, monster2_pos]:
                monster = self.grid.get_monster(*pos)
                monster.set_time(monster.X_START)
                known_tiles += (
                    list(self.grid.get_col(pos[0])[1:-1]) +
                    list(self.grid.get_row(pos[1])) +
                    [self.grid.get_tile(*pos)]
                )
            for tile in dict.fromkeys(known_tiles):
                tile.rotate(PI * 0.5).flip(axis=RIGHT)
            self.play(self.turbo.move_to_position(monster1_pos[0] + 1, monster1_pos[1], run_time=0.001))
            wall_monsters = list(self.grid.monsters[2:])
            self.play(
                AnimationGroup(*[monster.animate_set_time(monster.BOB_END) for monster in wall_monsters], lag_ratio=0.1)
            )
            self.wait(1)
            self.play(
                AnimationGroup(*[monster.animate_set_time(monster.BOB_START) for monster in wall_monsters[::-1]], lag_ratio=0.1)
            )
            self.wait(1)

            # Brute force the subproblem, which now costs a life for every column of the wall
            def brute_force():
                for col in quadrant_cols:
                    if turbo.try_col(col):
                        return
                    turbo.move_to_col(mid_col)
                    turbo.move_to_row(monster1_pos[1] - 1)
                    turbo.move(RIGHT)
                    turbo.move(DOWN)
            turbo.move_speed = 10
            brute_force()
            self.wait(2)

        # Brute force the subproblem, placing monsters to force the most attempts
        def brute_force():
            for col in quadrant_cols:
                if turbo.try_col(col):
                    return
                turbo.move_to_col(mid_col)
                turbo.move_to_row(monster1_pos[1] - 1)
                turbo.move(RIGHT)
                turbo.move(DOWN)
        turbo.move_speed = 10
        brute_force()
        self.wait(2)

        # Reset to the two known monsters, with turbo on the free lane
        def reveal_known_monsters(positions):
            tiles = []
            for pos in positions:
                monster = self.grid.get_monster(*pos)
                monster.set_time(monster.X_START)
                tiles += (
                    list(self.grid.get_col(pos[0])[1:-1]) +
                    list(self.grid.get_row(pos[1])) +
                    [self.grid.get_tile(*pos)]
                )
            for tile in dict.fromkeys(tiles):
                tile.rotate(PI * 0.5).flip(axis=RIGHT)
        sub_min_col = monster1_pos[0] + 1
        sub_max_col = n - 2
        sub_min_row = monster1_pos[1]
        sub_mid_col = sub_min_col + (sub_max_col - sub_min_col) // 2
        monster3_row = dict(quadrant_monsters)[sub_mid_col]
        monster3_pos = (sub_mid_col, monster3_row)

        def get_sub_quadrants(last_monster_pos):
            rectangle_points = [
                [
                    self.grid.get_tile(sub_min_col, sub_min_row).get_corner(UL),
                    self.grid.get_tile(last_monster_pos[0] - 1, last_monster_pos[1] - 1).get_corner(DR)
                ],
                [
                    self.grid.get_tile(last_monster_pos[0] + 1, sub_min_row).get_corner(UL),
                    self.grid.get_tile(sub_max_col, last_monster_pos[1] - 1).get_corner(DR)
                ],
                [
                    self.grid.get_tile(sub_min_col, last_monster_pos[1]).get_corner(UL),
                    self.grid.get_tile(last_monster_pos[0] - 1, n - 1).get_corner(DR)
                ],
                [
                    self.grid.get_tile(last_monster_pos[0] + 1, last_monster_pos[1]).get_corner(UL),
                    self.grid.get_tile(sub_max_col, n - 1).get_corner(DR)
                ]
            ]
            return VGroup(*[
                Rectangle(
                    width=pts[1][0] - pts[0][0],
                    height=pts[1][1] - pts[0][1],
                    fill_opacity=0.4,
                    fill_color=YELLOW,
                    stroke_width=4,
                    stroke_color=BLACK
                ).align_to(pts[0], UL)
                for pts in rectangle_points
            ]).match_z(self.grid.tiles)
        self.reset_grid(monster_positions=[monster1_pos, monster2_pos, monster3_pos])
        self.add(quadrant_box, new_brace, new_label)
        reveal_known_monsters([monster1_pos, monster2_pos])
        self.play(self.turbo.move_to_position(monster1_pos[0] + 1, monster1_pos[1], run_time=0.001))
        self.wait(1)

        # Try the middle column of the subproblem, and find a monster
        turbo.move_speed = 2
        turbo.try_col(sub_mid_col)
        split_quadrants = get_sub_quadrants(monster3_pos)
        split_braces = VGroup(*[Brace(rect, LEFT, buff=0) for rect in split_quadrants]).set_z_index(1000)
        split_labels = VGroup(*[
            brace.get_tex(R"\approx \frac{N}{4}", font_size=35).set_stroke(width=5, color=BLACK, behind=True)
            for brace in split_braces
        ]).set_z_index(1000)
        label_copies = [new_label.copy() for _ in range(3)]
        sub_quadrants = get_sub_quadrants(monster3_pos)
        self.play(
            FadeOut(quadrant_box),
            ReplacementTransform(new_brace.set_z_index(1000), split_braces[0]),
            *[TransformFromCopy(new_brace.set_z_index(1000), split_braces[i]) for i in range(1, 4)],
            ReplacementTransform(new_label.set_z_index(1000), split_labels[0]),
            *[ReplacementTransform(label_copies[i - 1].set_z_index(1000), split_labels[i]) for i in range(1, 4)],
            FadeIn(sub_quadrants)
        )
        self.wait(2)
        self.play(FadeOut(split_braces), FadeOut(split_labels))
        self.wait(1)

        # Move the monster above/below the halfway point
        sub_half_row = sub_min_row + (n - 1 - sub_min_row) // 2
        target_row = sub_half_row - 1
        rects = sub_quadrants

        def reveal_monster3_at(row, rects):
            pos = (sub_mid_col, row)
            self.reset_grid(monster_positions=[monster1_pos, monster2_pos, pos])
            reveal_known_monsters([monster1_pos, monster2_pos, pos])
            self.remove(rects)
            new_rects = get_sub_quadrants(pos)
            self.add(new_rects)
            self.wait(0.2)
            return pos, new_rects

        monster3_pos, rects = reveal_monster3_at(target_row, rects)
        for _ in range(3):
            monster3_pos, rects = reveal_monster3_at(monster3_pos[1] - 1, rects)
        self.wait(0.3)
        for _ in range(6):
            monster3_pos, rects = reveal_monster3_at(monster3_pos[1] + 1, rects)
        self.wait(0.3)
        for _ in range(3):
            monster3_pos, rects = reveal_monster3_at(monster3_pos[1] - 1, rects)
        self.wait(1)

        # Show the key property for the two sparser cases
        half_row_1 = self.grid.get_row(monster3_pos[1])[sub_min_col:monster3_pos[0]]
        brace1 = Brace(half_row_1, DOWN).align_to(half_row_1.get_top(), UP)
        half_row_2 = self.grid.get_row(monster3_pos[1])[monster3_pos[0] + 1:sub_max_col + 1]
        brace2 = Brace(half_row_2, DOWN).align_to(half_row_2.get_top(), UP)
        label = Group(Tex(R"\# \text{cols} > \#"), DummyMonster()).arrange(buff=0.1).scale(0.4).next_to(brace1, DOWN, buff=0.2)
        label1 = Group(BackgroundRectangle(label, buff=0.15).round_corners(0.1), label)
        label2 = label1.copy().match_x(brace2)
        final_quadrants = get_sub_quadrants(monster3_pos)
        self.play(
            FadeOut(rects[2:]),
            GrowFromEdge(brace1, UP),
            GrowFromEdge(brace2, UP),
            AnimationGroup(FadeIn(label1[0], run_time=2), Write(label1[1][0]), FadeIn(label1[1][1]), lag_ratio=0.3),
            AnimationGroup(FadeIn(label2[0], run_time=2), Write(label2[1][0]), FadeIn(label2[1][1]), lag_ratio=0.3)
        )
        self.wait(2)

        # Zoom in on the smaller subcase
        turbo.move_speed = 10
        turbo.move_to_col(monster1_pos[0])
        self.set_camera_target_position(0, 0, 0, (1.77, -0.61, 0.00), 2.47, drift_time=2)
        turbo.move_to_row(monster1_pos[1] - 1)
        turbo.move(RIGHT)
        turbo.move(DOWN)
        self.play(
            FadeOut(Group(label1, label2, brace1, brace2)),
            rects[:2].animate.set_fill(opacity=0).set_stroke(width=7, color=YELLOW)
        )
        self.wait(1)

        # Show the edge case
        turbo.move_to_col((monster1_pos[0] + monster3_pos[0]) // 2)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)
        for row in range(monster3_pos[1] - 1, monster1_pos[1] - 1, -1):
            if row % 2 == 0:
                turbo.move_to_col(monster3_pos[0] - 1)
            else:
                turbo.move_to_col(monster1_pos[0] + 1)
            turbo.move_to_row(row)
        self.wait(1)
        turbo.move_speed = 2
        turbo.move(RIGHT)
        turbo.move(RIGHT)

        turbo.move_speed = 10
        turbo.move_to_col(2 * monster3_pos[0] - (monster1_pos[0] + monster3_pos[0]) // 2)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)
        for row in range(monster3_pos[1] - 1, monster1_pos[1] - 1, -1):
            if row % 2 == 0:
                turbo.move_to_col(monster3_pos[0] + 1)
            else:
                turbo.move_to_col(n - 2)
            turbo.move_to_row(row)
        self.wait(1)
        self.play(self.camera.frame.animate.reorient(0, 0, 0, (0.00, -0.53, 0.00), 4.08), run_time=2)

        # Reveal the monsters in the rows for the two subproblems
        left_side_monsters = [
            (random.randint(0, mid_col - 1), row)
            for row in range(monster1_pos[1] + 1, monster3_pos[1])
        ]
        left_monsters = Group(*[Monster(self.grid, *pos) for pos in left_side_monsters]).set_z_index(200)
        self.grid.monsters.add(*left_monsters)
        self.grid.monster_positions += left_side_monsters
        self.add(left_monsters)
        self.play(
            AnimationGroup(
                *[monster.animate_set_time(monster.BOB_END) for monster in left_monsters],
                lag_ratio=0.3
            )
        )
        self.wait(1)
        self.play(
            AnimationGroup(
                *[monster.animate_set_time(monster.BOB_START) for monster in left_monsters[::-1]],
                lag_ratio=0.1
            )
        )
        self.wait(1)

        # Highlight the open lane underneath the initial monster
        monster1_lane = SurroundingRectangle(
            self.grid.get_col(monster1_pos[0])[monster1_pos[1] + 1:],
            fill_opacity=0.4,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        self.play(FadeIn(monster1_lane))
        self.wait(1)

        # Reveal the connecting path, and take it to the bottom, with the camera following
        self.camera.frame.save_state()
        turbo.move_speed = 10
        turbo.move_to_col(sub_min_col)
        start_tile = self.grid.get_tile(sub_min_col, monster1_pos[1] + 1)
        end_tile = self.grid.get_tile(monster1_pos[0], n - 1)
        aspect = self.camera.frame.get_width() / self.camera.frame.get_height()
        follow_center = (start_tile.get_center() + end_tile.get_center()) / 2
        follow_height = max(
            abs(end_tile.get_y() - start_tile.get_y()) + start_tile.get_height() * 4,
            start_tile.get_width() / aspect
        )
        self.set_camera_target_position(0, 0, 0, follow_center, follow_height, drift_time=1.5)
        turbo.move_to_row(monster1_pos[1] + 1)
        turbo.move_to_col(monster1_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)

        # Reset to the edge case, and try a single probe of the left subcase instead
        self.play(self.camera.frame.animate.restore())
        left_subcase_mid_col = sub_min_col + (monster3_pos[0] - 1 - sub_min_col) // 2
        self.reset_grid(monster_positions=[monster1_pos, monster2_pos, monster3_pos])
        self.add(monster1_lane)
        self.add(rects[:2])
        reveal_known_monsters([monster1_pos, monster2_pos, monster3_pos])
        self.play(self.turbo.move_to_position(sub_min_col, sub_min_row, run_time=0.001))
        self.wait(1)
        turbo.move_speed = 4
        turbo.move_to_col(left_subcase_mid_col)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)

        # It comes up empty too, so just take the known lane to the bottom
        self.set_camera_target_position(0, 0, 0, follow_center, follow_height, drift_time=1)
        turbo.move_speed = 10
        turbo.move_to_col(monster1_pos[0])
        turbo.move_to_row(n - 1)
        self.wait(1)

        # Reset and push the initial monster further above the halfway point
        self.play(self.camera.frame.animate.reorient(0, 0, 0, (0, 0, 0), 8))
        self.reset_grid(monster_positions=[monster1_pos])
        reveal_known_monsters([monster1_pos])
        self.wait(0.5)
        for i in range(1, 5):
            monster1_pos = (mid_col, half_row - i)
            self.reset_grid(monster_positions=[monster1_pos])
            reveal_known_monsters([monster1_pos])
            self.wait(0.2)
        monster1_pos = (mid_col, half_row - 5)
        ul_min_col, ul_max_col = 0, mid_col - 1
        ul_min_row, ul_max_row = 0, monster1_pos[1] - 1
        ul_mid_col = ul_min_col + (ul_max_col - ul_min_col) // 2
        ul_half_row = ul_min_row + (ul_max_row - ul_min_row) // 2
        monster3_pos = (ul_mid_col, ul_half_row - 1)
        self.reset_grid(monster_positions=[monster1_pos, monster3_pos])
        reveal_known_monsters([monster1_pos])
        self.wait(0.2)
        self.wait(1)

        # Zoom the camera in on the top-left quadrant of the overall board
        ul_corners = [
            self.grid.get_tile(ul_min_col, ul_min_row).get_corner(UL),
            self.grid.get_tile(ul_max_col, ul_max_row).get_corner(DR)
        ]
        ul_quadrant = Rectangle(
            width=ul_corners[1][0] - ul_corners[0][0],
            height=ul_corners[1][1] - ul_corners[0][1],
            fill_opacity=0,
            stroke_width=7,
            stroke_color=YELLOW
        ).align_to(ul_corners[0], UL).match_z(self.grid.tiles)
        self.play(FadeIn(ul_quadrant))
        aspect = self.camera.frame.get_width() / self.camera.frame.get_height()
        zoom_height = max(ul_quadrant.get_height(), ul_quadrant.get_width() / aspect) * 1.3
        self.set_camera_target_position(0, 0, 0, ul_quadrant.get_center(), zoom_height, drift_time=2)
        self.wait(1)

        # Try the middle column of the top-left quadrant, finding another monster
        turbo.move_speed = 2
        turbo.try_col(ul_mid_col)
        self.wait(1)

        # Try the middle column of that quadrant, finding no monsters
        subsub_min_col = ul_min_col
        subsub_max_col = monster3_pos[0] - 1
        subsub_min_row = ul_min_row
        subsub_max_row = monster3_pos[1] - 1
        subsub_mid_col = subsub_min_col + (subsub_max_col - subsub_min_col) // 2
        turbo.move_speed = 2
        turbo.move_to_col(subsub_mid_col)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)

        # Do a comprehensive sweep of the top-left subcase of the top-left subcase
        turbo.move_speed = 10
        turbo.move_to_col((subsub_min_col + monster3_pos[0]) // 2)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)
        for row in range(monster3_pos[1] - 1, subsub_min_row - 1, -1):
            if row % 2 == 0:
                turbo.move_to_col(monster3_pos[0] - 1)
            else:
                turbo.move_to_col(subsub_min_col)
            turbo.move_to_row(row)
        self.wait(1)
        turbo.move_speed = 2
        turbo.move(RIGHT)
        turbo.move(RIGHT)

        # Then a sweep of the top-right subcase of the top-left subcase
        turbo.move_speed = 10
        turbo.move_to_col(2 * monster3_pos[0] - (subsub_min_col + monster3_pos[0]) // 2)
        turbo.move_to_row(monster3_pos[1])
        self.wait(1)
        for row in range(monster3_pos[1] - 1, subsub_min_row - 1, -1):
            if row % 2 == 0:
                turbo.move_to_col(monster3_pos[0] + 1)
            else:
                turbo.move_to_col(ul_max_col)
            turbo.move_to_row(row)
        self.wait(1)

        # Turbo struggles to get around the monsters
        self.set_camera_target_position(0, 0, 0, (0, 0, 0), 8)
        turbo.move_to_row(monster3_pos[1])
        for _ in range(3):
            turbo.move_to_col(monster1_pos[0])
            turbo.move_to_row(monster1_pos[1] - 1)
            turbo.move_to_row(monster3_pos[1])
            turbo.move_to_col(monster3_pos[0] + 1)
            turbo.move(UP)
            turbo.move(LEFT)
            turbo.move(LEFT)
            turbo.move(DOWN)
            turbo.move_to_col(0)
            turbo.move_to_col(monster3_pos[0] - 1)
            turbo.move(UP)
            turbo.move(RIGHT)
            turbo.move(RIGHT)
            turbo.move(DOWN)
        self.wait(1)
        turbo.move_speed = 2
        turbo.move(UP)
        turbo.move(LEFT)
        turbo.move(LEFT)
        turbo.move(DOWN)

        # Highlight the two known-free squares beside the monster
        left_square = SurroundingRectangle(
            self.grid.get_tile(monster3_pos[0] - 1, monster3_pos[1]),
            fill_opacity=0.3,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        right_square = SurroundingRectangle(
            self.grid.get_tile(monster3_pos[0] + 1, monster3_pos[1]),
            fill_opacity=0.3,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles)
        self.play(FadeIn(left_square), FadeIn(right_square))
        self.wait(1)

        # Try to get around the monster on the left, and run into a monster there
        monster4_pos = (monster3_pos[0] - 1, monster3_pos[1] + 1)
        monster4 = Monster(self.grid, *monster4_pos)
        self.grid.monsters.add(monster4)
        self.grid.monster_positions.append(monster4_pos)
        self.grid.get_tile(*monster4_pos).set_has_monster(True)
        self.add(monster4)
        turbo.move_speed = 2
        turbo.move(DOWN)
        self.wait(1)

        # Get around on the right instead, and go underneath the monster
        turbo.move_speed = 10
        turbo.move_to_col(monster3_pos[0] + 1)
        turbo.move_to_row(monster3_pos[1])
        turbo.move_speed = 2
        turbo.move(DOWN)
        turbo.move(LEFT)
        self.wait(1)

        # Take the lane to the bottom, with the camera following along
        turbo.move_speed = 5
        start_tile = self.grid.get_tile(monster3_pos[0], monster3_pos[1] + 1)
        end_tile = self.grid.get_tile(monster3_pos[0], n - 1)
        self.set_camera_target_position(0, 0, 0, (-1.50, -2.66, 0.02), 2.70, drift_time=3)
        turbo.move_to_row(n - 1)
        self.wait(2)


class BinarySearchExample(TurboScene):
    def __init__(self, key_monsters, decoy_monsters, *args, **kwargs):
        n = perfect_quadrant_explorer_num_rows(6)
        super().__init__(n, list(key_monsters) + list(decoy_monsters), *args, **kwargs)

    def construct(self):
        # Add the grid, and run the full strategy on this board's hand-placed monsters
        self.add(self.grid, self.turbo)
        turbo = TurboController(self)
        turbo.move_speed = 10
        n = self.grid.n

        # Surround the full board with a yellow box, which will follow the current subproblem
        self.subproblem_box = SurroundingRectangle(
            self.grid.tiles,
            fill_opacity=0,
            stroke_width=2.5,
            stroke_color=YELLOW,
            buff=0
        ).match_z(self.grid.tiles)
        self.box_extent = (0, n - 2, 0, n - 1)
        self.play(FadeIn(self.subproblem_box))

        self.reach_bottom(turbo, n)

        # Let the finished board sit, with turbo safely at the bottom
        self.wait(3)

    def show_subproblem(self, c_lo, c_hi, r_top, r_bot):
        # Slide the yellow box over to surround the given subproblem
        extent = (c_lo, c_hi, r_top, r_bot)
        if extent == self.box_extent:
            return
        new_box = SurroundingRectangle(
            Group(self.grid.get_tile(c_lo, r_top), self.grid.get_tile(c_hi, r_bot)),
            fill_opacity=0,
            stroke_width=2.5,
            stroke_color=YELLOW,
            buff=0
        ).match_z(self.grid.tiles)
        self.play(Transform(self.subproblem_box, new_box), run_time=0.75)
        self.box_extent = extent

    def reach_bottom(self, turbo, n):
        # Top-level entry point: the whole board is one big subproblem, starting from the top-left corner
        self.solve(turbo, n, 0, n - 2, 0, n - 1, [])

    def retrace(self, turbo, path):
        # Walk a known-safe path from the start, after a collision has sent turbo back there
        for kind, value in path:
            if kind == "col":
                turbo.move_to_col(value)
            elif kind == "row":
                turbo.move_to_row(value)
            else:
                turbo.move(value)

    def solve(self, turbo, n, c_lo, c_hi, r_top, r_bot, path):
        # Get turbo from the top row of a subproblem to its bottom row, returning a monster found along the way (if any)
        if r_top == r_bot:
            return None, path

        # Box in this subproblem, then try the middle column
        self.show_subproblem(c_lo, c_hi, r_top, r_bot)
        c_mid = c_lo + (c_hi - c_lo) // 2
        turbo.move_to_col(c_mid)
        if turbo.move_to_row(r_bot):
            return None, path + [("col", c_mid), ("row", r_bot)]

        # Found a monster, so see whether it's in the upper or lower half of the subproblem
        c, r = [int(x) for x in turbo.last_monster_pos]
        r_last = min(r_bot, n - 2)
        if r - 1 - r_top < r_last - r:
            return self.solve_upper(turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r)
        return self.solve_lower(turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r)

    def solve_lower(self, turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r):
        # Go right up to the monster, and try to pass it on the left
        above = path + [("col", c), ("row", r - 1)]
        self.retrace(turbo, above)
        if turbo.move(LEFT):
            turbo.move(DOWN)
            _, sub_path = self.solve(turbo, n, c_lo, c - 1, r, r_bot, above + [("move", LEFT), ("move", DOWN)])
            return (c, r), sub_path

        # Blocked on the left, which guarantees a way around on the right
        self.retrace(turbo, above)
        turbo.move(RIGHT)
        turbo.move(DOWN)
        _, sub_path = self.solve(turbo, n, c + 1, c_hi, r, r_bot, above + [("move", RIGHT), ("move", DOWN)])
        return (c, r), sub_path

    def solve_upper(self, turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r):
        # Solve the upper-left quadrant, then the upper-right, looking for any monster whose lane we can use
        for i, (q_lo, q_hi) in enumerate([(c_lo, c - 1), (c + 1, c_hi)]):
            if i == 0:
                self.retrace(turbo, path)
            else:
                turbo.move_to_row(r_top)
            found, q_path = self.solve(turbo, n, q_lo, q_hi, r_top, r - 1, path)

            # Nothing turned up on the way down, so comprehensively sweep the quadrant
            if found is None:
                found = self.sweep_quadrant(turbo, q_lo, q_hi, r_top, r - 1)
                if found is not None:
                    self.retrace(turbo, q_path)

            # Step into the monster's row, slide over to the found monster's column, and take its lane down
            if found is not None:
                turbo.move(DOWN)
                turbo.move_to_col(found[0])
                turbo.move_to_row(r_bot)
                return (c, r), q_path + [("move", DOWN), ("col", found[0]), ("row", r_bot)]

        # Eerie silence -- both quadrants are empty, so go back to the square above the monster
        turbo.move_to_row(r_top)
        turbo.move_to_col(c)
        turbo.move_to_row(r - 1)
        above = path + [("col", c), ("row", r - 1)]

        # Try to get around on the left, and underneath
        turbo.move(LEFT)
        turbo.move(DOWN)
        if turbo.move(DOWN):
            turbo.move(RIGHT)
            turbo.move_to_row(r_bot)
            return (c, r), above + [("move", LEFT), ("move", DOWN), ("move", DOWN), ("move", RIGHT), ("row", r_bot)]

        # Blocked on the left, which guarantees a way around on the right
        self.retrace(turbo, above)
        turbo.move(RIGHT)
        turbo.move(DOWN)
        turbo.move(DOWN)
        turbo.move(LEFT)
        turbo.move_to_row(r_bot)
        return (c, r), above + [("move", RIGHT), ("move", DOWN), ("move", DOWN), ("move", LEFT), ("row", r_bot)]

    def sweep_quadrant(self, turbo, c_lo, c_hi, r_top, r_bot):
        # Zigzag up through every row of the quadrant until a monster turns up
        if not turbo.move_to_col(c_lo):
            return tuple(int(x) for x in turbo.last_monster_pos)
        heading_right = True
        for row in range(r_bot, r_top, -1):
            if not turbo.move_to_col(c_hi if heading_right else c_lo):
                return tuple(int(x) for x in turbo.last_monster_pos)
            heading_right = not heading_right
            if row - 1 > r_top and not turbo.move(UP):
                return tuple(int(x) for x in turbo.last_monster_pos)
        return None


class BinarySearchExample1(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # Worst case: five lower-half levels, each with the left pass blocked, so every level costs two attempts
        super().__init__([
            (31, 34), (30, 33), (47, 50), (46, 49), (55, 57), (54, 56), (59, 60), (58, 59),
            (61, 62), (60, 61),
        ], [
            (35, 1), (11, 2), (12, 3), (9, 4), (1, 5), (44, 6), (49, 7), (41, 8),
            (0, 9), (37, 10), (5, 11), (45, 12), (23, 13), (33, 14), (38, 15), (13, 16),
            (21, 17), (22, 18), (10, 19), (28, 20), (26, 21), (16, 22), (34, 23), (17, 24),
            (3, 25), (6, 26), (2, 27), (7, 28), (18, 29), (40, 30), (62, 31), (52, 32),
            (57, 35), (51, 36), (29, 37), (25, 38), (15, 39), (48, 40), (36, 41), (4, 42),
            (20, 43), (42, 44), (32, 45), (8, 46), (27, 47), (56, 48), (24, 51), (19, 52),
            (43, 53), (53, 54), (14, 55), (50, 58),
        ], *args, **kwargs)


class BinarySearchExample2(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # Lower-half chain where some left passes succeed and some get blocked, sending turbo right
        super().__init__([
            (31, 36), (15, 50), (14, 49), (23, 57), (19, 60), (18, 59), (21, 62), (20, 61),
        ], [
            (1, 1), (49, 2), (52, 3), (48, 4), (3, 5), (54, 6), (7, 7), (40, 8),
            (51, 9), (50, 10), (30, 11), (10, 12), (61, 13), (37, 14), (45, 15), (17, 16),
            (5, 17), (33, 18), (36, 19), (56, 20), (46, 21), (35, 22), (13, 23), (39, 24),
            (55, 25), (27, 26), (28, 27), (11, 28), (44, 29), (22, 30), (26, 31), (38, 32),
            (43, 33), (9, 34), (4, 35), (0, 37), (59, 38), (34, 39), (42, 40), (53, 41),
            (12, 42), (47, 43), (8, 44), (25, 45), (62, 46), (32, 47), (29, 48), (60, 51),
            (2, 52), (16, 53), (41, 54), (58, 55), (6, 56), (24, 58),
        ], *args, **kwargs)


class BinarySearchExample3(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # Upper-half chain: recursion spirals into the upper-left, then an empty upper-left, an upper-right, and an eerie silence
        super().__init__([
            (31, 31), (15, 15), (7, 7), (3, 3), (5, 1), (4, 2),
        ], [
            (48, 4), (35, 5), (12, 6), (44, 8), (14, 9), (42, 10), (32, 11), (30, 12),
            (16, 13), (20, 14), (47, 16), (28, 17), (29, 18), (23, 19), (57, 20), (6, 21),
            (46, 22), (62, 23), (50, 24), (43, 25), (54, 26), (61, 27), (39, 28), (9, 29),
            (8, 30), (34, 32), (36, 33), (10, 34), (21, 35), (58, 36), (53, 37), (24, 38),
            (13, 39), (33, 40), (0, 41), (59, 42), (18, 43), (27, 44), (2, 45), (22, 46),
            (1, 47), (25, 48), (38, 49), (26, 50), (11, 51), (52, 52), (51, 53), (55, 54),
            (41, 55), (17, 56), (37, 57), (60, 58), (49, 59), (45, 60), (19, 61), (40, 62),
        ], *args, **kwargs)


class BinarySearchExample4(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # Lower-half levels, then an upper-half level where the sweep of the upper-left turns up a monster
        super().__init__([
            (31, 37), (15, 53), (7, 58), (6, 57), (11, 60), (8, 59),
        ], [
            (34, 1), (44, 2), (12, 3), (48, 4), (14, 5), (29, 6), (54, 7), (61, 8),
            (49, 9), (20, 10), (10, 11), (30, 12), (58, 13), (47, 14), (27, 15), (3, 16),
            (41, 17), (62, 18), (50, 19), (57, 20), (21, 21), (60, 22), (1, 23), (32, 24),
            (45, 25), (4, 26), (36, 27), (18, 28), (59, 29), (52, 30), (9, 31), (23, 32),
            (13, 33), (39, 34), (16, 35), (55, 36), (26, 38), (51, 39), (37, 40), (2, 41),
            (53, 42), (25, 43), (42, 44), (28, 45), (35, 46), (46, 47), (33, 48), (5, 49),
            (43, 50), (17, 51), (38, 52), (24, 54), (22, 55), (0, 56), (19, 61), (40, 62),
        ], *args, **kwargs)


class BinarySearchExample5(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # An upper-half level, then a lower-half level, then a spiral through empty upper-lefts into the upper-right and an eerie silence
        super().__init__([
            (31, 30), (15, 15), (14, 14), (23, 22), (27, 18), (29, 16), (28, 17),
        ], [
            (60, 1), (30, 2), (42, 3), (59, 4), (3, 5), (43, 6), (37, 7), (61, 8),
            (5, 9), (46, 10), (56, 11), (10, 12), (34, 13), (47, 19), (39, 20), (24, 21),
            (62, 23), (0, 24), (17, 25), (25, 26), (49, 27), (32, 28), (55, 29), (48, 31),
            (8, 32), (1, 33), (21, 34), (11, 35), (6, 36), (18, 37), (44, 38), (45, 39),
            (57, 40), (26, 41), (40, 42), (54, 43), (13, 44), (2, 45), (51, 46), (12, 47),
            (52, 48), (53, 49), (19, 50), (33, 51), (4, 52), (36, 53), (35, 54), (20, 55),
            (58, 56), (22, 57), (50, 58), (7, 59), (16, 60), (41, 61), (38, 62),
        ], *args, **kwargs)


class BinarySearchExample6(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # A full diagonal wall from the upper-left to the bottom-right with a single hole in column 46
        n = perfect_quadrant_explorer_num_rows(6)
        hole = 46
        wall = [(row - 1 if row <= hole else row, row) for row in range(1, n - 1)]
        super().__init__(wall, [], *args, **kwargs)
        self.final_hole = hole
        self.start_hole = 31
        self.hole_spots = [14, 56]

    def construct(self):
        # Build the wall one monster at a time, starting with the hole in the middle column
        self.add(self.grid, self.turbo)
        monsters = self.grid.monsters
        for row, monster in enumerate(monsters, start=1):
            col = row - 1 if row <= self.start_hole else row
            monster.match_x(self.grid.get_tile(col, row))
        self.play(
            AnimationGroup(*[monster.animate_set_time(monster.BOB_END) for monster in monsters], lag_ratio=0.1),
            run_time=1.5
        )

        # Highlight the free column
        self.lane = SurroundingRectangle(
            self.grid.get_col(self.start_hole),
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles).set_z_index(1)
        self.play(FadeIn(self.lane))
        self.wait(1)

        # Step the hole over to a series of random spots one column at a time, with the wall and the highlight snapping to match
        hole = self.start_hole
        for spot in self.hole_spots:
            self.move_hole(hole, spot)
            hole = spot

        # Settle on the final position of the hole
        self.move_hole(hole, self.final_hole)

        # Fade the monsters to faint, since turbo doesn't know they're there, keeping the free column highlighted
        self.play(AnimationGroup(*[monster.animate.set_opacity(0.7) for monster in monsters[::-1]]))

        super().construct()

    def move_hole(self, old_hole, new_hole, step_time=0.06):
        # Step the hole across one column at a time with no in-between motion, each monster it passes hopping into its new cell as the highlight snaps over its column
        count = abs(new_hole - old_hole)
        direction = 1 if new_hole > old_hole else -1

        def update(lane, alpha):
            hole = old_hole + direction * min(int(alpha * count) + 1, count)
            for row in range(min(old_hole, new_hole) + 1, max(old_hole, new_hole) + 1):
                col = row - 1 if row <= hole else row
                self.grid.monsters[row - 1].match_x(self.grid.get_tile(col, row))
            lane.match_x(self.grid.get_col(hole))
        self.play(UpdateFromAlphaFunc(self.lane, update, run_time=count * step_time, rate_func=linear))


class BetterBinarySearch(BinarySearchExample):
    def __init__(self, *args, **kwargs):
        # Lower-half chain down the right: the left pass is blocked at the top, two outside passes succeed, then the next outside pass is blocked
        super().__init__([
            (31, 34), (30, 33), (47, 50), (55, 57), (59, 60), (60, 59),
        ], [
            (52, 1), (9, 2), (22, 3), (48, 4), (2, 5), (27, 6), (18, 7), (40, 8),
            (58, 9), (19, 10), (36, 11), (50, 12), (25, 13), (29, 14), (37, 15), (20, 16),
            (28, 17), (33, 18), (45, 19), (62, 20), (17, 21), (32, 22), (56, 23), (6, 24),
            (41, 25), (3, 26), (57, 27), (4, 28), (1, 29), (10, 30), (13, 31), (23, 32),
            (51, 35), (38, 36), (43, 37), (49, 38), (54, 39), (46, 40), (21, 41), (44, 42),
            (16, 43), (7, 44), (11, 45), (0, 46), (12, 47), (15, 48), (14, 49), (26, 51),
            (42, 52), (35, 53), (53, 54), (61, 55), (24, 56), (39, 58), (34, 61), (5, 62),
        ], *args, **kwargs)

    def reach_bottom(self, turbo, n):
        # The whole board has no parent, so it has no outside; just start on the left
        self.solve(turbo, n, 0, n - 2, 0, n - 1, [], None)

    def solve(self, turbo, n, c_lo, c_hi, r_top, r_bot, path, side=None):
        # Same as before, except we remember which side of its parent this subproblem is on
        if r_top == r_bot:
            return None, path

        self.show_subproblem(c_lo, c_hi, r_top, r_bot)
        c_mid = c_lo + (c_hi - c_lo) // 2
        turbo.move_to_col(c_mid)
        if turbo.move_to_row(r_bot):
            return None, path + [("col", c_mid), ("row", r_bot)]

        c, r = [int(x) for x in turbo.last_monster_pos]
        r_last = min(r_bot, n - 2)
        if r - 1 - r_top < r_last - r:
            return self.solve_upper(turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r)
        return self.solve_lower(turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r, side)

    def solve_lower(self, turbo, n, c_lo, c_hi, r_top, r_bot, path, c, r, side=None):
        # Go right up to the monster, and try to pass it on the outside: left for a left subproblem, right for a right one
        above = path + [("col", c), ("row", r - 1)]
        self.retrace(turbo, above)
        outside = RIGHT if side == "right" else LEFT

        # If this pass is blocked, it reveals a free route: along the blocker's row to the parent's middle column, then straight down to the bottom
        step = 1 if side == "left" else -1
        c_parent = c_hi + 1 if side == "left" else c_lo - 1
        free_route = None
        if side is not None:
            cells = [(col, r - 1) for col in range(c, c_parent + step, step)]
            cells += [(c_parent, row) for row in range(r, r_bot + 1)]
            free_route = self.highlight_path(cells)

        # Fade the route in as soon as turbo hits the blocker
        if turbo.move(outside, hit_animations=None if free_route is None else lambda: [FadeIn(free_route)]):
            turbo.move(DOWN)
            if side == "right":
                sub_lo, sub_hi, sub_side = c + 1, c_hi, "right"
            else:
                sub_lo, sub_hi, sub_side = c_lo, c - 1, "left"
            _, sub_path = self.solve(turbo, n, sub_lo, sub_hi, r, r_bot, above + [("move", outside), ("move", DOWN)], sub_side)
            return (c, r), sub_path

        # Blocked on the outside, which guarantees a way around on the inside
        self.retrace(turbo, above)
        if side is None:
            turbo.move(RIGHT)
            turbo.move(DOWN)
            _, sub_path = self.solve(turbo, n, c + 1, c_hi, r, r_bot, above + [("move", RIGHT), ("move", DOWN)], "right")
            return (c, r), sub_path

        # Follow the revealed route
        turbo.move_to_col(c_parent)
        turbo.move_to_row(r_bot)
        return (c, r), above + [("col", c_parent), ("row", r_bot)]

    def highlight_path(self, cells):
        # Split the path into straight runs, so no cell is covered twice, and highlight each one
        runs = [[cells[0]]]
        for cell in cells[1:]:
            run = runs[-1]
            if len(run) > 1 and (cell[0] - run[-1][0], cell[1] - run[-1][1]) != (run[-1][0] - run[-2][0], run[-1][1] - run[-2][1]):
                runs.append([cell])
            else:
                run.append(cell)
        return VGroup(*[
            SurroundingRectangle(
                Group(*[self.grid.get_tile(*cell) for cell in run]),
                fill_opacity=0.5,
                fill_color=YELLOW,
                stroke_width=0,
                buff=0
            ).match_z(self.grid.tiles)
            for run in runs
        ])


class BetterBinarySearchExploit(BetterBinarySearch):
    def __init__(self, *args, **kwargs):
        # The left pass is blocked at the top, then the outside (right) pass of the very first subproblem is blocked too, revealing a free route right away
        BinarySearchExample.__init__(self, [
            (31, 34), (30, 33), (47, 50), (48, 49),
        ], [
            (43, 1), (21, 2), (8, 3), (33, 4), (16, 5), (53, 6), (58, 7), (19, 8),
            (55, 9), (57, 10), (49, 11), (12, 12), (24, 13), (7, 14), (6, 15), (29, 16),
            (5, 17), (37, 18), (50, 19), (25, 20), (36, 21), (40, 22), (44, 23), (51, 24),
            (20, 25), (3, 26), (22, 27), (60, 28), (17, 29), (62, 30), (1, 31), (28, 32),
            (59, 35), (41, 36), (2, 37), (38, 38), (14, 39), (9, 40), (4, 41), (27, 42),
            (39, 43), (23, 44), (45, 45), (0, 46), (15, 47), (35, 48), (52, 51), (11, 52),
            (34, 53), (56, 54), (54, 55), (13, 56), (32, 57), (18, 58), (42, 59), (61, 60),
            (46, 61), (26, 62),
        ], *args, **kwargs)


class LifeCountImprovement(InteractiveScene):
    def construct(self):
        # Show the naive binary search count, and the improved one
        naive_count = Tex(R"2 \log_2 N", font_size=55)
        arrow = Arrow(ORIGIN, RIGHT)
        improved_count = Tex(R"\log_2 N", font_size=55)
        VGroup(naive_count, arrow, improved_count).arrange().to_corner(UL, buff=0.7)
        self.play(
            AnimationGroup(
                FadeIn(naive_count, shift=RIGHT * 0.2),
                GrowArrow(arrow),
                FadeIn(improved_count, shift=RIGHT * 0.3),
                lag_ratio=0.1
            )
        )


class InformationIdea(InteractiveScene):
    def construct(self):
        # Connect the log_2 N expression with the idea of information
        log_expression = Tex(R"\log_2 N", font_size=80)
        self.add(log_expression)
        self.wait(1)
        connection = Tex(R"\log_2 N \to \text{Information?}", font_size=70)
        self.play(
            AnimationGroup(
                TransformMatchingShapes(log_expression, connection[R"\log_2 N"], run_time=1.2),
                FadeIn(connection[R"\to \text{Information?}"], shift=LEFT * 1.5, time_span=(0.2, 1.2))
            )
        )


class InformationProofIdea(BetterBinarySearch, BinarySearchExample6):
    def __init__(self, *args, **kwargs):
        # The same diagonal wall as BinarySearchExample6, on a board half as big, with the hole starting in the middle column
        n = perfect_quadrant_explorer_num_rows(5)
        hole = 9
        wall = [(row - 1 if row <= hole else row, row) for row in range(1, n - 1)]
        TurboScene.__init__(self, n, wall, *args, **kwargs)
        self.final_hole = hole
        self.start_hole = 19
        self.hole_spots = [2, 29]

    def construct(self):
        # Build the wall one monster at a time, starting with the hole in the middle column
        self.add(self.grid, self.turbo)
        monsters = self.grid.monsters
        for row, monster in enumerate(monsters, start=1):
            col = row - 1 if row <= self.start_hole else row
            monster.match_x(self.grid.get_tile(col, row))
        self.play(
            AnimationGroup(*[monster.animate_set_time(monster.BOB_END) for monster in monsters], lag_ratio=0.1),
            run_time=1.5
        )

        # Highlight the free column
        self.lane = SurroundingRectangle(
            self.grid.get_col(self.start_hole),
            fill_opacity=0.5,
            fill_color=YELLOW,
            stroke_width=0,
            buff=0
        ).match_z(self.grid.tiles).set_z_index(1)
        self.play(FadeIn(self.lane))

        # Number the columns above the board, starting out invisible, with the free column's number highlighted
        self.make_column_labels()
        self.add(self.column_labels)
        self.set_active_label(self.start_hole)

        # Step the hole over to a series of random spots one column at a time, fading the numbers in as it starts to move
        hole = self.start_hole
        for i, spot in enumerate(self.hole_spots):
            self.move_hole(hole, spot, fade_in_labels=(i == 0))
            hole = spot

        # Settle on the final position of the hole
        self.move_hole(hole, self.final_hole)

        # Fade the monsters to faint, since turbo doesn't know they're there, keeping the free column highlighted
        self.play(AnimationGroup(*[monster.animate.set_opacity(0.7) for monster in monsters[::-1]]))

        BinarySearchExample.construct(self)

    def make_column_labels(self):
        # A row of numbers 1, 2, 3, then dots, then N - 1, sized so that even a two digit number fits within its column, with N - 1 shrunk to fit over the last column
        grid = self.grid
        num_cols = grid.n - 1
        last = num_cols - 1
        tile_width = grid.get_tile(1, 1).get_width()
        unit = 0.75 * tile_width / Tex("00").get_width()
        top = grid.tiles.get_top()[1]
        y = top + 0.5 * tile_width

        self.label_base = {}
        self.label_alt = {}
        self.column_labels = VGroup()

        for col in range(num_cols):
            x = grid.get_tile(col, 0).get_center()[0]
            if col < 3:
                label = Tex(str(col + 1)).scale(unit).move_to([x, y, 0])
            elif col == last:
                label = Tex("N - 1").set_width(1.02 * tile_width).move_to([x, y, 0])
            else:
                label = Tex(R"\cdot").scale(unit).set_stroke(width=3).move_to([x, y, 0])
                number = Tex(str(col + 1)).scale(unit).set_color(YELLOW).move_to([x, y, 0])
                self.label_alt[col] = number
                self.column_labels.add(number)
            self.label_base[col] = label
            self.column_labels.add(label)

        self.label_alpha = 0.0
        self.active_label = None
        self.refresh_labels()

    def refresh_label(self, col):
        # A label shows white, unless it's the active one, which shows yellow (swapping the dot for the actual number)
        if col not in self.label_base:
            return
        active = col == self.active_label
        if col in self.label_alt:
            self.label_base[col].set_opacity(0 if active else self.label_alpha)
            self.label_alt[col].set_opacity(self.label_alpha if active else 0)
        else:
            self.label_base[col].set_color(YELLOW if active else WHITE).set_opacity(self.label_alpha)

    def refresh_labels(self):
        for col in self.label_base:
            self.refresh_label(col)

    def set_active_label(self, col):
        if col == self.active_label:
            return
        old = self.active_label
        self.active_label = col
        if old is not None:
            self.refresh_label(old)
        self.refresh_label(col)

    def set_label_alpha(self, alpha):
        self.label_alpha = alpha
        self.refresh_labels()

    def move_hole(self, old_hole, new_hole, step_time=0.06, fade_in_labels=False):
        # Step the hole across one column at a time, with the highlighted number following it
        count = abs(new_hole - old_hole)
        direction = 1 if new_hole > old_hole else -1

        def update(lane, alpha):
            hole = old_hole + direction * min(int(alpha * count) + 1, count)
            for row in range(min(old_hole, new_hole) + 1, max(old_hole, new_hole) + 1):
                col = row - 1 if row <= hole else row
                self.grid.monsters[row - 1].match_x(self.grid.get_tile(col, row))
            lane.match_x(self.grid.get_col(hole))
            if fade_in_labels:
                self.set_label_alpha(smooth(alpha))
            self.set_active_label(hole)
        self.play(UpdateFromAlphaFunc(self.lane, update, run_time=count * step_time, rate_func=linear))


class InductionProofIdea(InteractiveScene):
    def construct(self):
        # Lay out the first board to use nearly the whole frame, leaving room above for the lives and below for the brace, with every board using the same tile size and sitting at the same relative spot in the frame
        num_boards = 8
        self.step_time = 1.2
        board_top = 2.5
        board_bottom = -3.05
        self.tile_size = (board_top - board_bottom) / 3
        self.board_fraction = (board_top - board_bottom) / FRAME_HEIGHT
        self.top_fraction = (FRAME_HEIGHT / 2 - board_top) / FRAME_HEIGHT
        self.corner = np.array([-self.tile_size, board_top, 0])
        self.dummy_grid = TurboGrid(2)
        self.size_state = {"rows": 3.0, "cols": 2.0}
        self.life_value = 1.0
        self.lives = []
        self.size_labels = []

        # The braces are stretched every frame, so that they keep the same on-screen thickness as the camera zooms out
        self.left_template = Brace(Line(DOWN, UP), LEFT, buff=0).center()
        self.bottom_template = Brace(Line(LEFT, RIGHT), DOWN, buff=0).center()
        self.left_thickness = self.left_template.get_width()
        self.bottom_thickness = self.bottom_template.get_height()
        self.left_brace = self.left_template.copy().set_z_index(300)
        self.bottom_brace = self.bottom_template.copy().set_z_index(300)
        self.lives_label = Tex(R"\text{Lives:}").set_z_index(300)
        self.add(self.left_brace, self.bottom_brace, self.lives_label)
        view_controller = Mobject()
        view_controller.add_updater(lambda m: self.refresh_view())
        self.add(view_controller)

        # Start with the 3x2 board and a single life
        n = 3
        tiles = self.make_board(n)
        self.add(*tiles.values())
        self.add_life(visible=True)
        self.left_label = self.make_size_label(str(n), "left", visible=True)
        self.bottom_label = self.make_size_label(str(n - 1), "bottom", visible=True)
        height, center = self.get_camera_target(n)
        self.camera.frame.reorient(0, 0, 0, center, height)
        self.refresh_view()
        self.wait(1)

        # Double the rows between the first and last, with the finish line sliding down and extending to the right as the camera zooms out, the braces grow and the next life slides in, then, halfway through, the rest of the new squares fade in from the corner outwards
        for _ in range(num_boards - 1):
            old_n = n
            n = 2 * (n - 2) + 2
            new_tiles = self.make_board(n)
            updated = {}
            fresh = []
            for (col, row), tile in new_tiles.items():
                if col < old_n - 1 and row <= old_n - 2:
                    updated[(col, row)] = tiles[(col, row)]
                elif col < old_n - 1 and row == n - 1:
                    updated[(col, row)] = tiles[(col, old_n - 1)]
                else:
                    updated[(col, row)] = tile
                    fresh.append((col, row, tile))
            new_finish = sorted([item for item in fresh if item[1] == n - 1], key=lambda item: item[0])
            fresh = [item for item in fresh if item[1] != n - 1]
            fresh.sort(key=lambda item: (item[0] + 0.5) ** 2 + (item[1] + 0.5) ** 2)
            finish_line = Group(*[tiles[(col, old_n - 1)] for col in range(old_n - 1)])
            tiles = updated
            fades = [FadeIn(tile, shift=OUT * 2) for _, _, tile in fresh]
            finish_fades = [FadeIn(tile, shift=DOWN * n / 4 + RIGHT * n / 2) for _, _, tile in new_finish]

            old_labels = (self.left_label, self.bottom_label)
            self.left_label = self.make_size_label(str(n), "left", visible=False)
            self.bottom_label = self.make_size_label(str(n - 1), "bottom", visible=False)
            life = self.add_life(visible=False)
            old_life_value = self.life_value

            def update_state(mob, alpha, old_n=old_n, n=n, old_labels=old_labels, new_labels=(self.left_label, self.bottom_label), life=life, old_life_value=old_life_value):
                self.size_state["rows"] = interpolate(old_n, n, alpha)
                self.size_state["cols"] = interpolate(old_n - 1, n - 1, alpha)
                for label in old_labels:
                    label.set_opacity(1 - alpha)
                for label in new_labels:
                    label.set_opacity(alpha)
                self.life_value = interpolate(old_life_value, old_life_value + 1, alpha)
                life.opacity_tracker.set_value(alpha)

            height, center = self.get_camera_target(n)
            self.play(
                finish_line.animate(run_time=self.step_time).shift(DOWN * (n - old_n) * self.tile_size),
                self.camera.frame.animate(run_time=self.step_time).reorient(0, 0, 0, center, height),
                UpdateFromAlphaFunc(Mobject(), update_state, run_time=self.step_time),
                AnimationGroup(*finish_fades, lag_ratio=min(2.0 / len(finish_fades), 0.5), run_time=self.step_time),
                AnimationGroup(
                    Animation(Mobject(), run_time=0.5 * self.step_time),
                    AnimationGroup(
                        *fades,
                        lag_ratio=min(2.0 / len(fades), 0.3),
                        run_time=0.5 * self.step_time
                    ),
                    lag_ratio=1,
                    run_time=self.step_time
                )
            )
            self.remove(*old_labels)
            self.size_labels = [(label, kind) for label, kind in self.size_labels if label not in old_labels]
            self.wait(0.2)
        self.wait(1)

    def make_board(self, n):
        # The tiles of an empty board with the given number of rows, scaled to the common tile size and pinned by its upper-left corner
        grid = TurboGrid(n, [])
        grid.scale(self.tile_size)
        shift = self.corner - grid.tiles.get_corner(UL)
        shift[2] = 0
        grid.shift(shift)
        return {(col, row): grid.get_tile(col, row) for col in range(n - 1) for row in range(n)}

    def get_camera_target(self, n):
        # The frame that fits the board, with its top edge always at the same relative height
        board_width = (n - 1) * self.tile_size
        height = n * self.tile_size / self.board_fraction
        center = np.array([
            self.corner[0] + board_width / 2,
            self.corner[1] - (0.5 - self.top_fraction) * height,
            0
        ])
        return height, center

    def make_size_label(self, text, kind, visible):
        # A number for one of the braces, which refresh_view keeps at a fixed on-screen size
        label = Tex(text, font_size=40).set_z_index(300)
        label.applied_scale = 1.0
        label.set_opacity(1 if visible else 0)
        self.size_labels.append((label, kind))
        self.add(label)
        return label

    def add_life(self, visible):
        # One more Turbo in the life counter, which refresh_view lines up with the rest
        life = Turbo(self.dummy_grid).set_z_index(300)
        if not visible:
            life.set_opacity(0)
            life.opacity_tracker.set_value(0)
        self.lives.append(life)
        self.add(life)
        return life

    def refresh_view(self):
        # Place the life counter, braces and their numbers at a fixed on-screen size and position, however far the camera has zoomed out
        frame = self.camera.frame
        scale = frame.get_height() / FRAME_HEIGHT
        center_x, center_y = frame.get_center()[:2]

        self.lives_label.set_height(0.32 * scale).move_to([center_x, center_y + 3.62 * scale, 0])
        for i, life in enumerate(self.lives):
            x = (i - (self.life_value - 1) / 2) * 0.7
            life.set_height(0.55 * scale).move_to([center_x + x * scale, center_y + 3.05 * scale, 0])

        left_x, top_y = self.corner[:2]
        height = self.size_state["rows"] * self.tile_size
        width = self.size_state["cols"] * self.tile_size
        bottom_y = top_y - height
        gap = 0.08 * scale
        left_thickness = self.left_thickness * scale
        bottom_thickness = self.bottom_thickness * scale
        self.left_brace.become(self.left_template).stretch(scale, 0).stretch(height / 2, 1).move_to(
            [left_x - gap - left_thickness / 2, top_y - height / 2, 0]
        )
        self.bottom_brace.become(self.bottom_template).stretch(width / 2, 0).stretch(scale, 1).move_to(
            [left_x + width / 2, bottom_y - gap - bottom_thickness / 2, 0]
        )
        for label, kind in self.size_labels:
            label.scale(scale / label.applied_scale)
            label.applied_scale = scale
            if kind == "left":
                label.move_to([left_x - gap - left_thickness - 0.12 * scale - label.get_width() / 2, top_y - height / 2, 0])
            else:
                label.move_to([left_x + width / 2, bottom_y - gap - bottom_thickness - 0.12 * scale - label.get_height() / 2, 0])


class MinLivesScaling(InteractiveScene):
    start_n = 2
    num_steps = 40
    step_time = 0.4
    step_gap = 0.13
    growth_delay = 0.0
    base_tile_size = 1.0
    max_board_height = 5.0
    board_left = -5
    fade_stagger = 0.35
    fade_drop = 1.0
    brace_gap = 0.08
    label_gap = 0.15
    expression_color = YELLOW
    expression_font_size = 60
    stack_buff = 0.4
    stack_gap = 0.6

    def construct(self):
        # Setup
        self.board_time = 0.0
        self.steps_done = 0
        self.active = None
        self.cur_size = self.get_tile_size(self.start_n)
        self.cur_top = self.start_n * self.cur_size / 2
        self.tiles = {}
        for row in range(self.start_n):
            for col in range(self.start_n - 1):
                tile = self.make_tile(col, row, self.start_n)
                tile.scale(self.cur_size).move_to(self.get_tile_center(col, row, self.cur_size, self.cur_top))
                self.tiles[(col, row)] = tile
        self.board = Group(*self.tiles.values())
        self.add(*self.tiles.values())

        self.brace_template = Brace(Line(DOWN, UP), LEFT, buff=0).center()
        self.brace_thickness = self.brace_template.get_width()
        self.brace = self.brace_template.copy().set_z_index(300)
        self.size_label = Tex("N").set_z_index(300)
        self.add(self.brace, self.size_label)
        self.refresh_brace(self.start_n * self.cur_size)

        board_controller = Mobject()
        board_controller.add_updater(lambda m, dt: self.advance_board(dt))
        self.add(board_controller)

        randy = Randolph("pondering", flip_at_start=True)
        randy.set_height(3.2).move_to(RIGHT * 3.4 + DOWN * 1.4)
        randy.look_at(np.array([self.board_left + 2.5, 0, 0]))
        self.add(randy)

        # Randy considers the various options
        n_expr = Tex(R"N", font_size=self.expression_font_size).set_color(self.expression_color)
        sqrt_expr = Tex(R"\sqrt{N}", font_size=self.expression_font_size).set_color(self.expression_color)
        log_expr = Tex(R"\log N", font_size=self.expression_font_size).set_color(self.expression_color)
        stack = Group(n_expr, sqrt_expr, log_expr).arrange(DOWN, buff=self.stack_buff)
        stack.next_to(randy, UP, buff=self.stack_gap).set_x(randy.get_x())
        stack_center = stack.get_center().copy()
        n_final = n_expr.get_center().copy()
        n_expr.align_to(log_expr, DOWN)

        self.play(Blink(randy))
        self.wait(3)
        self.play(Blink(randy))
        self.wait(4.3)
        self.play(Blink(randy))
        self.play(
            FadeIn(n_expr, shift=UP * 0.4, run_time=2),
            randy.animate.look_at(n_expr.get_center())
        )
        self.wait(2)
        self.play(
            AnimationGroup(
                n_expr.animate.move_to(n_final).set_color(WHITE),
                FadeIn(sqrt_expr, shift=UP * 0.6),
                FadeIn(log_expr, shift=UP * 0.3),
                lag_ratio=0.6
            )
        )
        self.play(Blink(randy))

        # It looks down thoughtfully as the expressions fade to white
        self.play(
            randy.change("pondering", randy.get_center() + DOWN * 3 + LEFT * 0.5),
            sqrt_expr.animate.set_color(WHITE),
            log_expr.animate.set_color(WHITE),
        )

        # Keep staring down while the board keeps growing
        self.play(Blink(randy))
        self.wait(5)
        self.play(Blink(randy))
        self.wait(2)

    def get_tile_size(self, n):
        # The tiles keep their size until the board would be too tall, and then shrink to fit
        return min(self.base_tile_size, self.max_board_height / n)

    def get_tile_center(self, col, row, size, top, z=0.0):
        # The center of a tile, where the board is pinned by its left edge and centered vertically
        return np.array([self.board_left + (col + 0.5) * size, top - (row + 0.5) * size, z])

    def make_tile(self, col, row, n):
        # A tile at unit size, with the first and last rows showing their underside like TurboGrid does
        is_finish = row == n - 1
        tile = Tile(parity=(col + row) % 2, finish_line=is_finish)
        if row == 0 or is_finish:
            tile.rotate(PI * 0.5).flip(axis=RIGHT)
        return tile

    def advance_board(self, dt):
        # Move the board's clock forward, finishing any steps that have been skipped over
        self.board_time += dt
        t = max(self.board_time - self.growth_delay, 0)
        period = self.step_time + self.step_gap
        k = min(int(t // period), self.num_steps)
        while self.steps_done < k:
            if self.active is None:
                self.begin_step(self.steps_done)
            self.apply_step(1.0)
            self.end_step()
        if k < self.num_steps:
            if self.active is None:
                self.begin_step(k)
            self.apply_step(min((t - k * period) / self.step_time, 1.0))

    def begin_step(self, k):
        # Make the new tiles for going from n to n + 1: a new interior row, a new column, and a new bit of finish line
        old_n = self.start_n + k
        new_n = old_n + 1
        finish_tiles = [self.tiles[(col, old_n - 1)] for col in range(old_n - 1)]
        keys = [(col, old_n - 1) for col in range(old_n - 1)] + [(old_n - 1, row) for row in range(new_n)]
        keys.sort(key=lambda key: (key[0] + 0.5) ** 2 + (key[1] + 0.5) ** 2)
        fresh = []
        for i, (col, row) in enumerate(keys):
            tile = self.make_tile(col, row, new_n)
            tile.scale(self.cur_size).move_to(self.get_tile_center(col, row, self.cur_size, self.cur_top))
            tile.set_opacity(0)
            delay = self.fade_stagger * i / max(len(keys) - 1, 1)
            fresh.append((tile, col, row, delay))
        self.board.add(*[item[0] for item in fresh])
        self.add(*[item[0] for item in fresh])
        self.active = dict(old_n=old_n, new_n=new_n, finish=finish_tiles, fresh=fresh)

    def apply_step(self, alpha):
        # Put the board in the state a given way through the current step
        a = self.active
        e = smooth(alpha)
        size = interpolate(self.get_tile_size(a["old_n"]), self.get_tile_size(a["new_n"]), e)
        n_eff = a["old_n"] + e
        top = n_eff * size / 2
        self.board.scale(size / self.cur_size, about_point=np.array([self.board_left, self.cur_top, 0]))
        self.board.shift(UP * (top - self.cur_top))
        self.cur_size, self.cur_top = size, top

        for col, tile in enumerate(a["finish"]):
            tile.move_to(self.get_tile_center(col, a["old_n"] - 1 + e, size, top))
        fade_time = 1 - self.fade_stagger
        for tile, col, row, delay in a["fresh"]:
            fade = smooth(float(np.clip((alpha - delay) / fade_time, 0, 1)))
            tile.set_opacity(fade)
            tile.move_to(self.get_tile_center(col, row, size, top, z=(1 - fade) * self.fade_drop * size))
        self.refresh_brace(n_eff * size)

    def end_step(self):
        # The old finish line has moved down a row, and the fresh tiles take the rest of the new positions
        a = self.active
        for col, tile in enumerate(a["finish"]):
            self.tiles[(col, a["old_n"])] = tile
        for tile, col, row, _ in a["fresh"]:
            self.tiles[(col, row)] = tile
        self.active = None
        self.steps_done += 1

    def refresh_brace(self, height):
        # Stretch the brace to the board's current height and keep the N beside it
        center_y = 0
        left = self.board_left - self.brace_gap
        self.brace.become(self.brace_template).stretch(height / 2, 1).move_to(
            [left - self.brace_thickness / 2, center_y, 0]
        )
        self.size_label.move_to(
            [left - self.brace_thickness - self.label_gap - self.size_label.get_width() / 2, center_y, 0]
        )


class RankArrow(VGroup):
    def __init__(
        self,
        tip_x,
        start_y,
        end_y,
        bulge,
        color=YELLOW,
        num_segments=32,
        stroke_width=3,
        tip_length=0.14,
        tip_width=0.12,
        min_opacity=0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        body_x = tip_x - tip_length
        self.p0 = np.array([body_x, start_y, 0.0])
        self.p1 = np.array([body_x - bulge, start_y, 0.0])
        self.p2 = np.array([body_x - bulge, end_y, 0.0])
        self.p3 = np.array([body_x, end_y, 0.0])
        self.arrow_color = color
        self.num_segments = num_segments
        self.arrow_stroke_width = stroke_width
        self.tip_length = tip_length
        self.tip_width = tip_width
        self.min_opacity = min_opacity
        self.body = VMobject()
        self.tip = VMobject()
        self.add(self.body, self.tip)
        self.set_progress(0, 1)

    @staticmethod
    def progress_for_alpha(alpha):
        # The curve's height is smoothstep(progress), so this makes the head's height equal alpha
        alpha = float(np.clip(alpha, 0, 1))
        return 0.5 - math.sin(math.asin(1 - 2 * alpha) / 3)

    def point_at(self, t):
        return (
            (1 - t) ** 3 * self.p0
            + 3 * (1 - t) ** 2 * t * self.p1
            + 3 * (1 - t) * t ** 2 * self.p2
            + t ** 3 * self.p3
        )

    def velocity_at(self, t):
        return (
            3 * (1 - t) ** 2 * (self.p1 - self.p0)
            + 6 * (1 - t) * t * (self.p2 - self.p1)
            + 3 * t ** 2 * (self.p3 - self.p2)
        )

    def get_opacity_at(self, t):
        return self.min_opacity + (1 - self.min_opacity) * t

    def set_progress(self, progress, strength=1):
        progress = float(np.clip(progress, 0, 1))
        if progress < 1e-3 or strength <= 0:
            if self.body.has_points():
                self.body.set_stroke(opacity=0)
            if self.tip.has_points():
                self.tip.set_fill(opacity=0)
            return self
        m = self.num_segments
        ts = progress * np.arange(m + 1) / m
        points = []
        for j in range(m):
            start = self.point_at(ts[j])
            end = self.point_at(ts[j + 1])
            middle = self.point_at(0.5 * (ts[j] + ts[j + 1]))
            points.append(start)
            points.append(2 * middle - 0.5 * (start + end))
        points.append(self.point_at(ts[-1]))
        self.body.set_points(np.array(points))
        point_ts = progress * np.arange(2 * m + 1) / (2 * m)
        opacities = np.array([self.get_opacity_at(t) for t in point_ts]) * strength
        self.body.set_stroke(self.arrow_color, self.arrow_stroke_width, opacity=opacities)
        self.body.set_fill(opacity=0)

        head = self.point_at(progress)
        direction = self.velocity_at(progress)
        direction = direction / max(np.linalg.norm(direction), 1e-8)
        normal = np.array([-direction[1], direction[0], 0.0])
        apex = head + direction * self.tip_length
        corner1 = head + normal * self.tip_width / 2
        corner2 = head - normal * self.tip_width / 2
        self.tip.set_points_as_corners([apex, corner1, corner2, apex])
        self.tip.set_fill(self.arrow_color, opacity=self.get_opacity_at(progress) * strength)
        self.tip.set_stroke(width=0)
        return self


class Rankings(InteractiveScene):
    csv_name = "2024_imo_results.csv"
    highlighted_countries = [
        "Mexico",
        "Belarus",
        "People's Republic of China",
        "Republic of Korea",
    ]
    left_aligned_columns = ["Leader", "Deputy Leader"]
    filtered_out_columns = ["Points", "P1", "P2", "P3", "P4", "P6"]
    arrow_color = YELLOW
    new_rank_color = BLACK
    slash_color = RED
    outline_color = YELLOW
    dimmed_opacity = 0.1
    grey_color = GREY_B
    grey_opacity = 0.6
    num_shown_rows = 30
    chart_height_fraction = 0.78
    arrow_tip_gap = 0.04
    rank_gap_ratio = 0.4
    rank_slide_in = 0.6
    dots_slot = 31.2
    focus_margin = 0.12
    fade_start_slot = 24
    fade_end_slot = 30.5
    tail_gap_slots = 3.5
    side_gutter = 1.0
    text_margin = 0.3
    min_column_gap = 0.12
    flag_height_ratio = 0.7
    flag_aspect_ratio = 1.5
    flags_directory = "flags"
    rect_stroke_width = 1.5
    text_height_ratio = 0.85

    country_codes = {
        "United States of America": "us",
        "People's Republic of China": "cn",
        "Republic of Korea": "kr",
        "India": "in",
        "Belarus": "by",
        "Singapore": "sg",
        "United Kingdom": "gb",
        "Hungary": "hu",
        "Poland": "pl",
        "Türkiye": "tr",
        "Taiwan": "tw",
        "Romania": "ro",
        "Bosnia and Herzegovina": "ba",
        "Italy": "it",
        "Japan": "jp",
        "Israel": "il",
        "Mongolia": "mn",
        "Hong Kong": "hk",
        "Islamic Republic of Iran": "ir",
        "Brazil": "br",
        "France": "fr",
        "Serbia": "rs",
        "Canada": "ca",
        "Mexico": "mx",
        "Austria": "at",
        "Kazakhstan": "kz",
        "Bulgaria": "bg",
        "Greece": "gr",
        "Kyrgyzstan": "kg",
        "Peru": "pe",
        "Germany": "de",
        "New Zealand": "nz",
        "Malaysia": "my",
        "Vietnam": "vn",
        "Croatia": "hr",
        "Slovakia": "sk",
        "Thailand": "th",
        "Armenia": "am",
        "Australia": "au",
        "Ukraine": "ua",
        "Indonesia": "id",
        "Saudi Arabia": "sa",
        "Uzbekistan": "uz",
        "Netherlands": "nl",
        "Georgia": "ge",
        "North Macedonia": "mk",
        "Turkmenistan": "tm",
        "Switzerland": "ch",
        "Czech Republic": "cz",
        "Philippines": "ph",
        "Sweden": "se",
        "Lithuania": "lt",
        "South Africa": "za",
        "Slovenia": "si",
        "Estonia": "ee",
        "Argentina": "ar",
        "Cyprus": "cy",
        "Denmark": "dk",
        "Colombia": "co",
        "Latvia": "lv",
        "Algeria": "dz",
        "Finland": "fi",
        "Norway": "no",
        "Republic of Moldova": "md",
        "Bangladesh": "bd",
        "Costa Rica": "cr",
        "Belgium": "be",
        "Spain": "es",
        "Tajikistan": "tj",
        "Sri Lanka": "lk",
        "Portugal": "pt",
        "Cuba": "cu",
        "Ireland": "ie",
        "Tunisia": "tn",
        "Azerbaijan": "az",
        "Pakistan": "pk",
        "Syria": "sy",
        "Luxembourg": "lu",
        "Macau": "mo",
        "Albania": "al",
        "Iraq": "iq",
        "Kosovo": "xk",
        "Uruguay": "uy",
        "Ecuador": "ec",
        "Dominican Republic": "do",
        "Rwanda": "rw",
        "Trinidad and Tobago": "tt",
        "Iceland": "is",
        "Myanmar": "mm",
        "Nepal": "np",
        "Bolivia": "bo",
        "Uganda": "ug",
        "Paraguay": "py",
        "Ivory Coast": "ci",
        "Puerto Rico": "pr",
        "Chile": "cl",
        "El Salvador": "sv",
        "Nicaragua": "ni",
        "Botswana": "bw",
        "Liechtenstein": "li",
        "Venezuela": "ve",
        "Panama": "pa",
        "Bhutan": "bt",
        "Kenya": "ke",
        "Ghana": "gh",
        "Oman": "om",
        "Honduras": "hn",
        "United Arab Emirates": "ae",
    }

    def get_search_directories(self):
        directories = []
        try:
            directories.append(os.path.dirname(os.path.abspath(__file__)))
        except NameError:
            pass
        directories += [
            os.getcwd(),
            os.path.dirname(manim_config.file_writer.output_directory),
            SPRITES_DIRECTORY,
        ]
        return directories

    def get_flag_path(self, country):
        code = self.country_codes[country]
        directories = self.get_search_directories()
        for directory in directories:
            path = os.path.join(directory, self.flags_directory, code + ".png")
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(
            f"Could not find {self.flags_directory}/{code}.png for {country}; looked in: "
            + ", ".join(directories)
        )

    def load_results(self):
        directories = self.get_search_directories()
        for directory in directories:
            path = os.path.join(directory, self.csv_name)
            if os.path.isfile(path):
                with open(path, newline="", encoding="utf-8-sig") as f:
                    rows = [row for row in csv.reader(f) if row]
                return rows[0], rows[1:]
        raise FileNotFoundError(
            f"Could not find {self.csv_name}; looked in: " + ", ".join(directories)
        )

    def construct(self):
        header, data = self.load_results()
        n = len(data)
        num_cols = len(header)
        col = {name: i for i, name in enumerate(header)}
        left_aligned = {col[name] for name in self.left_aligned_columns}
        filtered_out = {col[name] for name in self.filtered_out_columns}
        rank_col = col["Rank"]

        num_shown = min(self.num_shown_rows, n)
        chart_height = FRAME_HEIGHT * self.chart_height_fraction
        top_y = chart_height / 2
        rect_left = -FRAME_WIDTH / 2 + self.side_gutter
        rect_right = FRAME_WIDTH / 2 - self.side_gutter
        rect_width = rect_right - rect_left
        rect_center_x = (rect_left + rect_right) / 2
        slot_height = chart_height / (num_shown + 1)
        frame = self.camera.frame

        def slot_y(slot):
            return top_y - (slot + 0.5) * slot_height

        def slot_of(y):
            return (top_y - y) / slot_height - 0.5

        def fade_at(slot):
            span = self.fade_end_slot - self.fade_start_slot
            return float(np.clip((self.fade_end_slot - slot) / span, 0, 1))

        # Work out the order when sorting by problem 5
        p5 = [int(row[col["P5"]]) for row in data]
        order = sorted(range(n), key=lambda r: (-p5[r], r))
        new_slot = [0] * n
        for position, r in enumerate(order):
            new_slot[r] = position + 1
        rank5 = [1 + sum(1 for value in p5 if value > p5[r]) for r in range(n)]

        names = [row[col["Country"]] for row in data]
        arrow_rows = [names.index(name) for name in self.highlighted_countries]
        max_slot = max(new_slot[r] for r in arrow_rows)
        target_slot = list(new_slot)
        pinned = [False] * n
        tail_rows = sorted((r for r in arrow_rows if new_slot[r] > num_shown), key=lambda r: new_slot[r])
        for index, r in enumerate(tail_rows):
            target_slot[r] = num_shown + self.tail_gap_slots + index
            pinned[r] = True
        start_opacity = [fade_at(r + 1) for r in range(n)]
        end_opacity = [1.0 if pinned[r] else fade_at(target_slot[r]) for r in range(n)]
        camera_dy = 0.0
        if tail_rows:
            lowest = slot_y(target_slot[tail_rows[-1]]) - slot_height / 2
            camera_dy = min(0.0, lowest - self.focus_margin + FRAME_HEIGHT / 2)

        # Text helpers
        text_cache = {}
        ref_cap = Text("H", font_size=48).get_height()
        ref_full = Text("Hg", font_size=48).get_height()
        text_scale = self.text_height_ratio * slot_height / ref_full
        cap_height = ref_cap * text_scale
        descent = (ref_full - ref_cap) * text_scale
        descenders = set("gjpqy,;çęąșțşţ")

        def make_text(string, color):
            if not string:
                return None
            if string not in text_cache:
                text_cache[string] = Text(string, font_size=48).scale(text_scale)
            return text_cache[string].copy().set_color(color)

        country_col = col["Country"]
        header_cells = [make_text(name, WHITE) for name in header]
        data_cells = [
            [None if c == country_col else make_text(value, BLACK) for c, value in enumerate(row)]
            for row in data
        ]
        flag_height = self.flag_height_ratio * slot_height
        flag_width = flag_height * self.flag_aspect_ratio
        for r, row in enumerate(data):
            flag = ImageMobject(self.get_flag_path(row[country_col]))
            flag.set_width(flag_width, stretch=True)
            flag.set_height(flag_height, stretch=True)
            data_cells[r][country_col] = flag

        def get_number_width():
            return max(data_cells[r][rank_col].get_width() for r in range(n))

        def get_widths():
            result = []
            for c in range(num_cols):
                cells = [header_cells[c]] + [data_cells[r][c] for r in range(n)]
                result.append(max(cell.get_width() for cell in cells if cell is not None))
            number_width = get_number_width()
            result[rank_col] = max(result[rank_col], number_width * (2 + self.rank_gap_ratio))
            return result

        left = rect_left + self.text_margin
        right = rect_right - self.text_margin
        widths = get_widths()
        min_gaps = (num_cols - 1) * self.min_column_gap
        if sum(widths) + min_gaps > right - left:
            fixed = widths[country_col]
            factor = (right - left - min_gaps - fixed) / (sum(widths) - fixed)
            for cell in header_cells + [cell for cells in data_cells for cell in cells]:
                if cell is not None and not isinstance(cell, ImageMobject):
                    cell.scale(factor)
            cap_height *= factor
            descent *= factor
            text_scale *= factor
            text_cache.clear()
            widths = get_widths()

        def column_positions(active):
            active = list(active)
            gap = (right - left - sum(widths[c] for c in active)) / (len(active) - 1)
            positions = {}
            x = left
            for c in active:
                positions[c] = x
                x += widths[c] + gap
            return positions

        def place(cell, string, c, y, positions):
            bottom = y - cap_height / 2
            if any(ch in descenders for ch in string):
                bottom -= descent
            if c in left_aligned:
                cell.move_to([positions[c], bottom, 0], DL)
            else:
                cell.move_to([positions[c] + widths[c] / 2, bottom, 0], DOWN)

        positions_all = column_positions(range(num_cols))

        number_width = get_number_width()
        rank_center = positions_all[rank_col] + widths[rank_col] / 2
        rank_offset = number_width * (1 + self.rank_gap_ratio) / 2
        runs = []
        for c in sorted(filtered_out):
            if runs and runs[-1][-1] == c - 1:
                runs[-1].append(c)
            else:
                runs.append([c])
        column_gap = positions_all[1] - positions_all[0] - widths[0]

        def apply_extras(row):
            for grey_rect in row.grey_rects:
                grey_rect.set_fill(opacity=self.grey_opacity * row.grey_amount * row.level)
            if row.slash is not None:
                row.slash.set_stroke(opacity=row.slash_amount * row.level)
                row.rank5_cell.set_opacity(row.new_amount * row.level)

        def set_row_opacity(row, level):
            row.level = level
            row.set_opacity(level)
            apply_extras(row)

        def make_row(fill_color, cells, strings, slot, new_rank=None):
            rect = Rectangle(width=rect_width, height=slot_height)
            rect.set_fill(fill_color, 1).set_stroke(WHITE, self.rect_stroke_width)
            rect.move_to([rect_center_x, slot_y(slot), 0])
            row = Group(rect)
            row.cells = dict()
            row.grey_rects = []
            row.slash = None
            row.rank5_cell = None
            row.level = 1.0
            row.grey_amount = 0.0
            row.slash_amount = 0.0
            row.new_amount = 0.0
            for c, (cell, string) in enumerate(zip(cells, strings)):
                if cell is None:
                    continue
                if isinstance(cell, ImageMobject):
                    cell.move_to([positions_all[c] + widths[c] / 2, slot_y(slot), 0])
                else:
                    place(cell, string, c, slot_y(slot), positions_all)
                row.add(cell)
                row.cells[c] = cell
            for run in runs:
                run_left = positions_all[run[0]] - column_gap / 2
                run_right = positions_all[run[-1]] + widths[run[-1]] + column_gap / 2
                grey_rect = Rectangle(width=run_right - run_left, height=slot_height)
                grey_rect.set_fill(self.grey_color, 0).set_stroke(width=0)
                grey_rect.move_to([(run_left + run_right) / 2, slot_y(slot), 0])
                row.add(grey_rect)
                row.grey_rects.append(grey_rect)
            if new_rank is not None:
                old_cell = row.cells[rank_col]
                slash = Line(old_cell.get_corner(DL), old_cell.get_corner(UR))
                slash.scale(1.3).set_stroke(self.slash_color, 2.5, 0)
                new_cell = make_text(new_rank, self.new_rank_color)
                place(new_cell, new_rank, rank_col, slot_y(slot), positions_all)
                new_cell.shift(RIGHT * (rank_offset + self.rank_slide_in))
                new_cell.set_opacity(0)
                row.add(slash, new_cell)
                row.slash = slash
                row.rank5_cell = new_cell
            set_row_opacity(row, 1.0)
            return row

        header_row = make_row(BLACK, header_cells, header, 0)
        header_row.set_z_index(1000)
        header_cover = Rectangle(width=FRAME_WIDTH + 1, height=3)
        header_cover.set_fill(rgb_to_color(self.camera.background_rgba[:3]), 1).set_stroke(width=0)
        header_cover.move_to([0, top_y + 0.015 + 1.5, 0]).set_z_index(2500)
        self.add(header_cover)
        rows = []
        for r in range(n):
            fill_color = interpolate_color(TEAL_A, TEAL_E, min(r / (max_slot - 1), 1))
            row = make_row(fill_color, data_cells[r], data[r], r + 1, str(rank5[r]))
            row.set_z_index(abs(target_slot[r] - (r + 1)))
            set_row_opacity(row, start_opacity[r])
            rows.append(row)
        all_rows = [header_row, *rows]
        shown_rows = [header_row] + [row for r, row in enumerate(rows) if start_opacity[r] > 0]
        self.add(*[row for r, row in enumerate(rows) if start_opacity[r] == 0])

        dots = VGroup(*[Dot(radius=slot_height * 0.22) for _ in range(3)])
        dots.arrange(DOWN, buff=slot_height * 0.4)
        dots.move_to([rect_center_x, slot_y(self.dots_slot), 0]).set_z_index(1500)

        # Fade in all of the rows one by one
        self.play(
            LaggedStart(
                *[FadeIn(row) for row in shown_rows],
                FadeIn(dots),
                lag_ratio=0.03,
                run_time=4
            )
        )
        self.wait(1)

        # Grey out every column except problem 5
        def grey_update(_, alpha):
            for row in all_rows:
                row.grey_amount = alpha
                if row.level > 0:
                    apply_extras(row)

        self.play(UpdateFromAlphaFunc(Mobject(), grey_update, run_time=1.5))
        self.wait(1)

        # Sort by problem 5: cross out the old ranks, slide them over and bring in the new ones
        arrows = []
        for i, r in enumerate(arrow_rows):
            y0, y1 = slot_y(r + 1), slot_y(target_slot[r])
            bulge = float(np.clip(0.15 * abs(y1 - y0), 0.25, 0.8))
            arrow = RankArrow(rect_left - self.arrow_tip_gap, y0, y1, bulge, color=self.arrow_color)
            arrow.set_z_index(2000)
            arrows.append(arrow)
        self.add(*arrows)

        def get_pan(dy, run_time):
            pan_state = {"alpha": 0}

            def pan_update(_, alpha):
                delta = alpha - pan_state["alpha"]
                pan_state["alpha"] = alpha
                for mob in (frame, header_row, header_cover):
                    mob.shift(UP * dy * delta)

            return UpdateFromAlphaFunc(Mobject(), pan_update, run_time=run_time)

        dys = [slot_y(target_slot[r]) - slot_y(r + 1) for r in range(n)]
        sort_state = {"alpha": 0, "old": 0, "new": 0}
        last_opacity = list(start_opacity)

        def ramp(alpha, start, end):
            return smooth(float(np.clip((alpha - start) / (end - start), 0, 1)))

        def sort_update(_, alpha):
            delta = alpha - sort_state["alpha"]
            sort_state["alpha"] = alpha
            slash_progress = ramp(alpha, 0.0, 0.2)
            old_progress = ramp(alpha, 0.1, 0.6)
            new_progress = ramp(alpha, 0.3, 0.8)
            old_delta = old_progress - sort_state["old"]
            new_delta = new_progress - sort_state["new"]
            sort_state["old"] = old_progress
            sort_state["new"] = new_progress
            for r, row in enumerate(rows):
                if delta != 0 and dys[r] != 0:
                    row.shift(UP * dys[r] * delta)
                if old_delta != 0:
                    row.cells[rank_col].shift(LEFT * rank_offset * old_delta)
                    row.slash.shift(LEFT * rank_offset * old_delta)
                if new_delta != 0:
                    row.rank5_cell.shift(LEFT * self.rank_slide_in * new_delta)
                if pinned[r]:
                    v = 1.0
                else:
                    v = fade_at(slot_of(slot_y(r + 1) + dys[r] * alpha))
                if v == 0 and last_opacity[r] == 0:
                    continue
                if v != last_opacity[r]:
                    set_row_opacity(row, v)
                    last_opacity[r] = v
                row.slash_amount = slash_progress
                row.new_amount = new_progress
                apply_extras(row)
            for arrow in arrows:
                arrow.set_progress(RankArrow.progress_for_alpha(alpha), 1)
            if delta != 0:
                for mob in (frame, header_row, header_cover):
                    mob.shift(UP * camera_dy * delta)

        self.play(UpdateFromAlphaFunc(Mobject(), sort_update, run_time=5))
        self.wait(1)

        # Highlight each of the countries in turn
        outlines = []
        for r in arrow_rows:
            outline = Rectangle(width=number_width + 0.1, height=slot_height * 0.95)
            outline.set_fill(opacity=0).set_stroke(self.outline_color, 3, 0)
            outline.move_to([rank_center + rank_offset, slot_y(target_slot[r]), 0])
            outline.set_z_index(2100)
            outlines.append(outline)
        self.add(*outlines)

        row_strength = [1.0] * n
        arrow_strength = [1.0] * len(arrows)

        def highlight(i):
            start_rows = list(row_strength)
            start_arrows = list(arrow_strength)
            end_rows = [1.0 if r == arrow_rows[i] else self.dimmed_opacity for r in range(n)]
            end_arrows = [1.0 if j == i else self.dimmed_opacity for j in range(len(arrows))]
            row_strength[:] = end_rows
            arrow_strength[:] = end_arrows

            def update(_, alpha):
                for r, row in enumerate(rows):
                    if end_opacity[r] > 0 and start_rows[r] != end_rows[r]:
                        strength = interpolate(start_rows[r], end_rows[r], alpha)
                        set_row_opacity(row, strength * end_opacity[r])
                for j, arrow in enumerate(arrows):
                    if start_arrows[j] != end_arrows[j]:
                        arrow.set_progress(1, interpolate(start_arrows[j], end_arrows[j], alpha))
                if i > 0:
                    outlines[i - 1].set_stroke(opacity=1 - alpha)
                outlines[i].set_stroke(opacity=alpha)

            return UpdateFromAlphaFunc(Mobject(), update, run_time=1)

        camera_down = camera_dy != 0
        for i in range(len(arrows)):
            wants_down = camera_dy != 0 and pinned[arrow_rows[i]]
            if wants_down != camera_down:
                self.play(get_pan(camera_dy if wants_down else -camera_dy, 1.5))
                camera_down = wants_down
            self.play(highlight(i))
            self.wait(2)


class SubproblemNumRowsSequence(InteractiveScene):
    def construct(self):
        # Show the number of rows in the successive subproblem, starting with 2024, all the way down to 2
        values = [2024]
        while values[-1] > 2:
            values.append(math.ceil(values[-1] / 2))
        chain = VGroup()
        for i, value in enumerate(values):
            chain.add(Tex(str(value), font_size=80))
            if i < len(values) - 1:
                chain.add(Arrow(ORIGIN, DOWN))
        chain.arrange(DOWN).set_height(FRAME_HEIGHT * 0.9).to_edge(RIGHT, buff=1)
        for i in range(0, len(chain), 2):
            if i == 0:
                self.play(FadeIn(chain[i]))
            else:
                self.play(
                    AnimationGroup(
                        GrowArrow(chain[i - 1], run_time=0.6),
                        FadeIn(chain[i], shift=UP * 0.05)
                    ),
                    run_time=2
                )


class TexInteger(Integer):
    _digit_cache = {}
    _digit_drop = None

    @classmethod
    def get_digit_drop(cls):
        # How far each digit's outline dips below the baseline (round digits overshoot), at the default font size
        if cls._digit_drop is None:
            glyphs = Tex("0123456789")
            if len(glyphs) == 10:
                baseline = glyphs[1].get_bottom()[1]
                cls._digit_drop = {str(k): baseline - glyphs[k].get_bottom()[1] for k in range(10)}
            else:
                cls._digit_drop = {str(k): 0.0 for k in range(10)}
        return cls._digit_drop

    def char_to_mob(self, char):
        # Use Tex digits instead of Text, so the number matches the Tex labels around it
        if char not in TexInteger._digit_cache:
            TexInteger._digit_cache[char] = Tex(char)
        return TexInteger._digit_cache[char]

    def set_submobjects_from_number(self, number):
        super().set_submobjects_from_number(number)
        scale = self.get_font_size() / 48
        drop = self.get_digit_drop()
        for char, digit in zip(self.num_string, self.submobjects):
            digit.shift(DOWN * drop.get(char, 0) * scale)

    def get_baseline(self):
        # The shared baseline of the digits, which doesn't wobble with which digits happen to be showing
        scale = self.get_font_size() / 48
        return self.submobjects[0].get_bottom()[1] + self.get_digit_drop().get(self.num_string[0], 0) * scale

    def set_value(self, number):
        left_x = self.get_left()[0]
        baseline = self.get_baseline()
        super().set_value(number)
        self.shift(np.array([left_x - self.get_left()[0], baseline - self.get_baseline(), 0]))
        for digit in self.get_family():
            digit.set_z_index(self.z_index)
        return self


class BinarySearchAnalysis(TurboScene):
    def __init__(self, *args, **kwargs):
        # The 2024-row board is far too big to build as real tiles, so skip TurboScene's grid
        InteractiveScene.__init__(self, *args, **kwargs)
        self.grid = None
        self.turbo = None

    def get_levels(self, n):
        # Worst case: the monster sits just below the halfway row of the middle column, with a blocker up and to its left
        levels = []
        rows, c0, r0 = n, 0, 0
        while rows > 2:
            col = c0 + (rows - 2) // 2
            row = r0 + rows // 2
            levels.append({"rows": rows, "c0": c0, "r0": r0, "monster": (col, row), "blocker": (col - 1, row - 1)})
            rows, c0, r0 = rows - rows // 2, col + 1, row
        levels.append({"rows": rows, "c0": c0, "r0": r0, "monster": None, "blocker": None})
        return levels

    def tile_center(self, col, row):
        # World position of a tile on the full-size board
        return np.array([
            -(self.total_rows - 1) * self.tile_size / 2 + (col + 0.5) * self.tile_size,
            self.total_rows * self.tile_size / 2 - (row + 0.5) * self.tile_size,
            0
        ])

    def level_rect(self, level):
        # Yellow box around the bottom-right subproblem at the given level
        lvl = self.levels[level]
        top_left = self.tile_center(lvl["c0"], lvl["r0"]) + self.tile_size / 2 * np.array([-1, 1, 0])
        return Rectangle(
            width=self.corner[0] - top_left[0],
            height=top_left[1] - self.corner[1],
            fill_opacity=0,
            stroke_width=4,
            stroke_color=YELLOW
        ).move_to((top_left + self.corner) / 2).set_z_index(50)

    def level_brace(self, level, tex, font_size):
        # Build the left brace and label at screen scale, then shrink them onto the subproblem
        rows = self.levels[level]["rows"]
        unit_rect = Rectangle(
            width=self.board_height * (rows - 1) / rows,
            height=self.board_height
        ).move_to(self.corner, aligned_edge=DR)
        brace = Brace(unit_rect, LEFT, buff=0)
        label = brace.get_tex(tex, font_size=font_size).set_stroke(width=5, color=BLACK, behind=True)
        Group(brace, label).scale(rows / self.total_rows, about_point=self.corner)
        Group(brace, label).shift(LEFT * self.schematic_scale * rows * self.tile_size)
        if level >= 1:
            label.shift(LEFT * 0.15 * rows / self.total_rows)
        if rows < self.camera_min_rows:
            label.scale(self.camera_min_rows / rows, about_point=brace.get_tip())
        brace.set_z_index(400)
        label.set_z_index(400)
        return brace, label

    def pair_extent(self, level, size=None):
        # Ends of the monster and blocker pair at the given level, measured along their shared diagonal
        if size is None:
            size = self.get_sprite_size(level)
        monster_pos = self.get_entry(level, "monster")["pos"]
        offset = max(self.tile_size, 0.9 * size)
        blocker_pos = monster_pos + np.array([-offset, offset, 0])
        unit = np.array([1, -1, 0]) / np.sqrt(2)
        reach = size * np.sqrt(2) / 2
        return blocker_pos - unit * reach, monster_pos + unit * reach

    def diagonal_brace(self, start, end, gap, scaled=True):
        # Brace running from start to end on its bottom-left side, built flat and then rotated by the same angle for every brace, either scaled down from a template (so tiny ones keep their shape) or at natural thickness
        start, end = np.array(start, dtype=float), np.array(end, dtype=float)
        vect = end - start
        length = np.linalg.norm(vect)
        unit = vect / length
        normal = np.array([unit[1], -unit[0], 0])
        if scaled:
            brace = Brace(Line(LEFT, RIGHT), DOWN, buff=0)
            brace.scale(length / 2, about_point=ORIGIN)
            brace.shift(DOWN * gap)
        else:
            brace = Brace(Line(LEFT * length / 2, RIGHT * length / 2), DOWN, buff=gap)
        brace.rotate(np.arctan2(unit[1], unit[0]), about_point=ORIGIN)
        brace.shift((start + end) / 2)
        return brace, normal

    def make_underlay(self, tiles):
        # Black panel behind a patch, placed deeper than any flipping tile swings and enlarged to cover the same footprint on screen
        frame = self.camera.frame
        focal = frame.get_focal_distance()
        depth = 1.5 * self.tile_size
        center = frame.get_center().copy()
        center[2] = 0
        panel = Rectangle(
            width=tiles.get_width(), height=tiles.get_height(), fill_color=BLACK, fill_opacity=1, stroke_width=0
        ).move_to(tiles)
        panel.scale((focal + depth) / focal, about_point=center)
        panel.shift(IN * depth)
        return panel.set_z_index(-1).deactivate_depth_test()

    def make_window(self, name, c_lo, c_hi, r_lo, r_hi):
        # Paint a block of real tiles into one textured quad, which is far cheaper than thousands of Tiles
        from PIL import Image
        import tempfile
        import hashlib
        chunk = 64
        textures = [
            Image.open(os.path.join(SPRITES_DIRECTORY, file)).convert("RGBA")
            for file in ("MTilv3-1.png", "MTilv3-3.png", "MTilv2-5.png")
        ]
        pixels = max(int(min(textures[0].width, 32)), 1)
        resample = Image.NEAREST if pixels >= textures[0].width else Image.BOX
        light, dark, finish = [np.array(tex.resize((pixels, pixels), resample)) for tex in textures]
        left = -(self.total_rows - 1) * self.tile_size / 2
        top = self.total_rows * self.tile_size / 2
        paths = {}
        quads = []
        for r0 in range(r_lo // chunk * chunk, r_hi + 1, chunk):
            r1 = min(r0 + chunk - 1, self.total_rows - 1)
            for c0 in range(c_lo // chunk * chunk, c_hi + 1, chunk):
                c1 = min(c0 + chunk - 1, self.total_rows - 2)
                cols = c1 - c0 + 1
                rows = r1 - r0 + 1
                has_finish = r1 == self.total_rows - 1
                key = ((c0 + r0) % 2, cols, rows, has_finish)
                if key not in paths:
                    col_idx, row_idx = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
                    parity = ((col_idx + row_idx) % 2).astype(bool)
                    image = np.where(parity[:, :, None, None, None], light[None, None], dark[None, None])
                    image = image.transpose(0, 2, 1, 3, 4).reshape(rows * pixels, cols * pixels, 4)
                    if has_finish:
                        image[-pixels:, :, :] = np.tile(finish, (1, cols, 1))
                    image = image.astype(np.uint8)
                    digest = hashlib.md5(image.tobytes()).hexdigest()[:12]
                    paths[key] = os.path.join(tempfile.gettempdir(), F"turbo_window_{cols}x{rows}_{digest}.png")
                    Image.fromarray(image).save(paths[key])

                quad = TexturedSurface(Square3D(side_length=1), paths[key], texture_filter="nearest")
                quad.set_shading(0, 0, 0)
                quad.set_width(cols * self.tile_size, stretch=True)
                quad.set_height(rows * self.tile_size, stretch=True)
                quad.move_to(np.array([
                    left + (c0 + cols / 2) * self.tile_size,
                    top - (r0 + rows / 2) * self.tile_size,
                    0
                ]))
                quad.deactivate_depth_test()
                quad.set_opacity(0)
                quad.set_z_index(-2)
                quads.append(quad)
        return quads

    def make_monster(self, level, kind, state, opacity=1):
        # Schematic monster (or blocker) whose size is managed by refresh_view
        monster = Monster(self.dummy_grid, 0, 0)
        monster.set_time(state)
        monster.set_z_index(200)
        monster.set_opacity(opacity)
        col, row = self.levels[level][kind]
        entry = {"sprite": monster, "level": level, "kind": kind, "pos": self.tile_center(col, row), "frozen": False}
        self.sprites.append(entry)
        return monster

    def get_entry(self, level, kind):
        return next(e for e in self.sprites if e["level"] == level and e["kind"] == kind)

    def get_real_amount(self):
        # 0 while the view is zoomed out past real_board_max_rows, ramping to 1 once it has halved
        frame_height = self.camera.frame.get_height()
        rows_in_view = frame_height / (self.tile_size * FRAME_HEIGHT / self.board_height)
        return smooth(float(np.clip(np.log2(self.real_board_max_rows / rows_in_view), 0, 1)))

    def get_sprite_amount(self):
        # 0 with the whole board in view, rising steadily to 1 by the time the first monster's zoom lands
        frame_height = self.camera.frame.get_height()
        rows_in_view = frame_height * self.board_height / (self.tile_size * FRAME_HEIGHT)
        start_rows = self.total_rows
        end_rows = 32 * self.board_height / FRAME_HEIGHT
        return float(np.clip(np.log2(start_rows / rows_in_view) / np.log2(start_rows / end_rows), 0, 1))

    def get_patch_blend(self, start_rows, end_rows):
        # 0 while more than start_rows are in view, easing to 1 as the camera closes in on end_rows
        frame_height = self.camera.frame.get_height()
        rows_in_view = frame_height * self.board_height / (self.tile_size * FRAME_HEIGHT)
        return smooth(float(np.clip(np.log2(start_rows / rows_in_view) / np.log2(start_rows / end_rows), 0, 1)))

    def move_schematic_turbo(self, level, run_time, rate=smooth):
        # Glide the schematic turbo to the upper-left of the given subproblem, walking in place as he goes
        entry = self.get_entry(-1, "turbo")
        lvl = self.levels[level]
        start = entry["pos"].copy()
        end = self.tile_center(lvl["c0"], lvl["r0"])

        def update(mob, alpha):
            entry["pos"] = interpolate(start, end, rate(alpha))
            if alpha >= 1:
                entry["sprite"].time_tracker.set_value(Turbo.RIGHT_START)
            else:
                phase = (alpha * run_time / Turbo.ANIMATION_DURATION) % 1
                entry["sprite"].time_tracker.set_value(Turbo.RIGHT_START + phase * Turbo.LAST_FRAME_OFFSET)
        return UpdateFromAlphaFunc(Mobject(), update, run_time=run_time, rate_func=linear)

    def get_sprite_size(self, level):
        # Blow monsters up when the board is a schematic, shrinking in step with the zoom down to true tile size
        proper = 0.8 * self.tile_size
        schematic = self.schematic_scale * self.levels[level]["rows"] * self.tile_size
        on_screen = self.schematic_scale * self.camera.frame.get_height() * self.board_height / FRAME_HEIGHT
        if self.final_sizes:
            schematic = self.final_base_size * self.final_size_ratio ** level
            on_screen = self.final_base_size * self.camera.frame.get_height() / self.final_height
        return max(proper, min(schematic, on_screen))

    def refresh_view(self):
        # Re-size everything for the current zoom, cross-fading the schematic into the real board
        real = self.get_real_amount()
        sprite_amount = self.get_sprite_amount()
        if self.window_opacity is None or abs(real - self.window_opacity) > 1e-4:
            for window in self.windows:
                window.set_opacity(real)
            self.window_opacity = real
        frame_height = self.camera.frame.get_height()
        for k, lines in enumerate(self.grid_levels):
            spacing = 2 ** k * self.tile_size / frame_height
            alpha = smooth(float(np.clip(np.log2(spacing / self.grid_fade_start) / self.grid_fade_octaves, 0, 1)))
            if abs(alpha - self.grid_alphas[k]) > 1e-3:
                lines.set_stroke(opacity=alpha * self.grid_line_opacity)
                self.grid_alphas[k] = alpha
        for hook in self.view_hooks:
            hook()
        for entry in self.sprites:
            if entry.get("opacity_fn") is not None:
                if entry["kind"] == "turbo":
                    entry["sprite"].opacity_tracker.set_value(entry["opacity_fn"]())
                else:
                    entry["sprite"].set_opacity(entry["opacity_fn"]())
            if entry["frozen"]:
                continue
            if entry["kind"] == "turbo":
                proper = 0.8 * self.tile_size
                schematic = max(proper, self.schematic_scale * frame_height * self.board_height / FRAME_HEIGHT)
                size = (1 - sprite_amount) * schematic + sprite_amount * proper
                center = entry["pos"] + 0.5 * max(size - self.tile_size, 0) * np.array([1, -1, 0])
            else:
                size = self.get_sprite_size(entry["level"])
                center = entry["pos"].copy()
                if entry["kind"] == "blocker":
                    offset = max(self.tile_size, 0.9 * size)
                    monster_pos = self.get_entry(entry["level"], "monster")["pos"]
                    center = monster_pos + np.array([-offset, offset, 0])
                if entry.get("drop_fn") is not None:
                    center = center + entry["drop_fn"]()
            entry["sprite"].set_height(size)
            entry["sprite"].move_to(center)

    def make_grid_levels(self):
        # Split the tile boundaries into levels, where level k holds the lines at multiples of 2^k tiles that no coarser level already draws
        n = self.total_rows
        s = self.tile_size
        left, top = -(n - 1) * s / 2, n * s / 2
        max_level = 10
        levels = []
        for k in range(max_level + 1):
            step = 2 ** k
            col_ids = [i for i in range(n) if i % step == 0 and (k == max_level or i % (2 * step) != 0)]
            row_ids = [j for j in range(n + 1) if j % step == 0 and (k == max_level or j % (2 * step) != 0)]
            starts = np.array([(left + s * i, top, 0) for i in col_ids] + [(left, top - s * j, 0) for j in row_ids])
            ends = np.array([(left + s * i, -top, 0) for i in col_ids] + [(-left, top - s * j, 0) for j in row_ids])
            mids = (starts + ends) / 2
            num_lines = len(starts)
            points = np.empty((3 + 4 * (num_lines - 1), 3))
            points[0:3] = [starts[0], mids[0], ends[0]]
            base = 3 + 4 * np.arange(num_lines - 1)
            points[base] = ends[:-1]
            points[base + 1] = starts[1:]
            points[base + 2] = mids[1:]
            points[base + 3] = ends[1:]
            lines = VMobject()
            lines.set_points(points)
            width = max(self.grid_line_width + self.grid_width_step * (k - max_level / 2), 0.2)
            lines.set_fill(opacity=0).set_stroke(BLACK, width, opacity=0)
            levels.append(lines.set_z_index(-3))
        return levels

    def zoom_to(self, anchor, frame_height, end_center=None, **kwargs):
        # Zoom the camera exponentially about a fixed point (or about whichever point lands it on end_center)
        frame = self.camera.frame
        start_height = frame.get_height()
        start_center = frame.get_center().copy()
        anchor = np.array(anchor, dtype=float)
        if end_center is not None:
            ratio = frame_height / start_height
            anchor = (np.array(end_center, dtype=float) - start_center * ratio) / (1 - ratio)

        def update(f, alpha):
            height = start_height * (frame_height / start_height) ** smooth(alpha)
            f.set_height(height)
            f.move_to(anchor + (start_center - anchor) * (height / start_height))
        kwargs.setdefault("rate_func", linear)
        return UpdateFromAlphaFunc(self.camera.frame, update, **kwargs)

    def zoom_rate(self, frame_height):
        # Rate function that follows the camera's height, so anything animated alongside the zoom stays locked to it
        start = self.camera.frame.get_height()
        if abs(frame_height - start) < 1e-9:
            return smooth

        def rate(t):
            height = start * (frame_height / start) ** smooth(t)
            return (start - height) / (start - frame_height)
        return rate

    def make_patch(self, n, monster_positions, local_tile, world_tile):
        # A real, interactive TurboGrid shrunk down to sit exactly on top of the full board
        patch = TurboGrid(n, monster_positions)
        patch.scale(self.tile_size)
        offset = self.tile_center(*world_tile) - patch.get_tile(*local_tile).get_center()
        return patch.shift(offset)

    def construct(self):
        # Setup
        self.total_rows = n = 2024
        self.real_board_max_rows = 250
        self.window_pixel_budget = 16_000_000
        self.board_height = FRAME_HEIGHT * 0.9
        self.tile_size = s = self.board_height / n
        self.schematic_scale = 0.03
        self.camera_min_rows = camera_min_rows = 16
        self.corner = np.array([(n - 1) * s / 2, -self.board_height / 2, 0])
        self.levels = self.get_levels(n)
        self.sprites = []
        self.windows = []
        self.window_opacity = None
        self.final_sizes = False
        self.final_height = 4.30
        self.final_base_size = 0.12
        self.final_size_ratio = 0.75
        self.dummy_grid = TurboGrid(2)
        self.base_center = self.camera.frame.get_center().copy()
        self.camera.frame.save_state()
        m0_col, m0_row = self.levels[0]["monster"]
        m0_center = self.tile_center(m0_col, m0_row)

        view_rows = self.real_board_max_rows / 0.9
        view_cols = view_rows * FRAME_WIDTH / FRAME_HEIGHT
        zoom_fraction = (view_rows - 32) / (n / 0.9 - 32)
        shift_cols = abs(self.base_center[0] - m0_center[0]) / s * zoom_fraction
        shift_rows = abs(self.base_center[1] - m0_center[1]) / s * zoom_fraction
        half_cols = int(np.ceil(1.1 * (view_cols / 2 + shift_cols))) + 2
        half_rows = int(np.ceil(1.1 * (view_rows / 2 + shift_rows))) + 2
        self.windows.extend(self.make_window(
            "first_monster",
            max(0, m0_col - half_cols), min(n - 2, m0_col + half_cols),
            max(0, m0_row - half_rows), min(n - 1, m0_row + half_rows)
        ))
        rel = self.base_center - self.corner
        fade_scale = self.real_board_max_rows / n
        left_tiles = (FRAME_WIDTH / 2 - rel[0]) * fade_scale / s
        top_tiles = (FRAME_HEIGHT / 2 + rel[1]) * fade_scale / s
        self.windows.extend(self.make_window(
            "bottom_right",
            max(0, n - 2 - int(np.ceil(1.1 * left_tiles)) - 2), n - 2,
            max(0, n - 1 - int(np.ceil(1.1 * top_tiles)) - 2), n - 1
        ))

        board = Rectangle(
            width=(n - 1) * s, height=n * s, fill_color="#1A7D1F", fill_opacity=1, stroke_color=WHITE, stroke_width=2
        ).set_z_index(-4)
        self.grid_line_width = 0.8
        self.grid_width_step = 0.1
        self.grid_line_opacity = 0.6
        self.grid_fade_start = 1 / 1000
        self.grid_fade_octaves = 4
        self.grid_levels = self.make_grid_levels()
        self.grid_alphas = [-1.0] * len(self.grid_levels)
        monsters = [self.make_monster(i, "monster", Monster.BOB_END) for i in range(len(self.levels) - 1)]
        blockers = [self.make_monster(i, "blocker", Monster.BOB_END, opacity=0) for i in range(len(self.levels) - 1)]
        schematic_turbo = Turbo(self.dummy_grid).set_z_index(250)
        self.sprites.append({"sprite": schematic_turbo, "level": -1, "kind": "turbo", "pos": self.tile_center(0, 0), "frozen": False})
        self.view_hooks = []
        view_controller = Mobject()
        view_controller.add_updater(lambda m: self.refresh_view())
        self.add(*self.windows, view_controller)
        self.refresh_view()

        self.add(board, *self.grid_levels, schematic_turbo)
        self.wait(1)

        # Add the first monster
        m0_entry = self.get_entry(0, "monster")
        m0_entry["frozen"] = True
        self.play(FadeIn(monsters[0], shift=DOWN * 0.5), run_time=1)
        m0_entry["frozen"] = False
        self.wait(0.5)

        # Highlight the whole board as size N
        box0 = self.level_rect(0)
        brace0, label0 = self.level_brace(0, "N", 64)
        self.play(FadeIn(box0), AnimationGroup(GrowFromEdge(brace0, RIGHT), Write(label0), lag_ratio=0.1))

        # Copy the highlight down to the bottom-right subproblem, sized N/2, keeping the original
        box1 = self.level_rect(1)
        brace1, label1 = self.level_brace(1, R"\approx \frac{N}{2}", 56)
        self.play(
            TransformFromCopy(box0, box1, run_time=1.5),
            TransformFromCopy(brace0, brace1, run_time=1.5),
            TransformMatchingShapes(label0.copy(), label1, run_time=1.5),
            self.move_schematic_turbo(1, 1.5)
        )
        self.wait(3)

        # Swap the N and N/2 for actual row counts, then drop the original N highlight
        num0 = self.level_brace(0, str(self.levels[0]["rows"]), 64)[1]
        num1 = self.level_brace(1, str(self.levels[1]["rows"]), 56)[1]
        self.play(FadeOut(label0), FadeOut(label1), FadeIn(num0), FadeIn(num1))
        self.wait(2)

        # Subdivide down the diagonal, zooming into each new subproblem, adding its monster, and counting as we go
        last = self.levels[-1]
        final_patch = self.make_patch(2, [], (0, 0), (last["c0"], last["r0"]))
        final_patch.turbo.opacity_tracker.set_value(0)
        final_alpha = [0.0]
        def final_turbo_hook(): return final_patch.turbo.opacity_tracker.set_value(final_alpha[0])
        base_rows = camera_min_rows * self.board_height / FRAME_HEIGHT
        def final_out_blend(): return self.get_patch_blend(2 * base_rows, base_rows)
        def final_out_hook(): return final_patch.turbo.opacity_tracker.set_value(final_out_blend())
        turbo_entry = self.get_entry(-1, "turbo")
        box, brace, label = box1, brace1, num1
        for level in range(1, len(self.levels)):
            is_last = level == len(self.levels) - 1
            target_height = FRAME_HEIGHT * max(self.levels[level]["rows"], camera_min_rows) / n
            zoom_factor = self.camera.frame.get_height() / target_height
            zooming = zoom_factor > 1 + 1e-6
            run_time = 1.5 + 0.5 * np.log2(zoom_factor) if zooming else 1.5
            rate = self.zoom_rate(target_height)
            drop = [0.0]
            drop_anims = []
            if not is_last:
                entry = self.get_entry(level, "monster")
                entry["sprite"].set_opacity(0)
                entry["opacity_fn"] = lambda: drop[0]
                entry["drop_fn"] = lambda e=entry: UP * 4 * self.get_sprite_size(e["level"]) * (1 - drop[0])
                self.add(entry["sprite"])
                drop_anims.append(UpdateFromAlphaFunc(Mobject(), lambda m, a: drop.__setitem__(0, smooth(a)), run_time=run_time, rate_func=linear))
            if level == 1:
                self.play(FadeOut(Group(box0, brace0, num0)), self.zoom_to(self.corner, target_height, run_time=run_time), *drop_anims)
            else:
                new_box = self.level_rect(level)
                new_brace, new_label = self.level_brace(level, str(self.levels[level]["rows"]), 56)
                anims = [
                    ReplacementTransform(box, new_box, run_time=1, rate_func=rate),
                    ReplacementTransform(brace, new_brace, run_time=1, rate_func=rate),
                    ReplacementTransform(label, new_label, run_time=1, rate_func=rate),
                    self.move_schematic_turbo(level, run_time, rate)
                ]
                if zooming:
                    anims.append(self.zoom_to(self.corner, target_height, run_time=run_time))
                if is_last:
                    turbo_entry["opacity_fn"] = lambda: 1 - final_alpha[0]
                    self.view_hooks.append(final_turbo_hook)
                    anims.append(UpdateFromAlphaFunc(Mobject(), lambda m, a: final_alpha.__setitem__(0, smooth(a)), run_time=run_time, rate_func=linear))
                    anims.append(FadeIn(final_patch, rate_func=lambda t: final_alpha[0], run_time=run_time))
                self.play(*anims, *drop_anims)
                box, brace, label = new_box, new_brace, new_label
                if is_last:
                    final_alpha[0] = 1.0
                    self.view_hooks.remove(final_turbo_hook)
                    final_patch.turbo.opacity_tracker.set_value(1)
                    final_patch.turbo.set_opacity(1)
                    final_underlay = self.make_underlay(final_patch.tiles)
                    self.add(final_underlay)
                    turbo_entry["opacity_fn"] = None
                    turbo_entry["sprite"].opacity_tracker.set_value(0)
            if not is_last:
                entry["opacity_fn"] = None
                entry["drop_fn"] = None
                entry["sprite"].set_opacity(1)
        self.wait(1)

        # Turbo solves the final two-row board on his very first attempt
        self.grid = final_patch
        self.turbo = final_patch.turbo
        turbo = TurboController(self)
        turbo.move_speed = 1
        self.wait(1)
        turbo.try_col(0)
        self.wait(2)

        # Zoom all the way out to the full board, fading the base case away as we go
        self.remove(final_underlay)
        zoom_out_time = 8
        self.view_hooks.append(final_out_hook)
        self.play(
            FadeOut(Group(box, brace, label), run_time=2),
            FadeOut(final_patch, rate_func=lambda t: 1 - final_out_blend(), run_time=zoom_out_time),
            self.zoom_to(self.corner, FRAME_HEIGHT, end_center=self.base_center, run_time=zoom_out_time)
        )
        self.view_hooks.remove(final_out_hook)
        self.camera.frame.restore()
        self.refresh_view()

        # Zoom in on the first monster, with the schematic cross-fading into the real board
        patch_n = 48
        local_monster = (patch_n // 2 - 1, patch_n // 2)
        patch = self.make_patch(
            patch_n,
            [local_monster, (local_monster[0] - 1, local_monster[1] - 1)],
            local_monster,
            (m0_col, m0_row)
        )
        patch.turbo.opacity_tracker.set_value(0)
        first_zoom_height = 16 * s
        start_position = (local_monster[0], local_monster[1] - int(np.ceil(first_zoom_height / s / 2)) - 1)
        patch.turbo.start_position = start_position
        patch.turbo.current_position = list(start_position)
        patch.turbo.match_x(patch.get_tile(*start_position)).match_y(patch.get_tile(*start_position))
        first_zoom_time = 8
        patch_start_rows = 0.9 * (patch_n - 1 - 4) * FRAME_HEIGHT / FRAME_WIDTH
        patch_end_rows = first_zoom_height * self.board_height / (s * FRAME_HEIGHT)
        def first_blend(): return self.get_patch_blend(patch_start_rows, patch_end_rows)
        def first_turbo_hook(): return patch.turbo.opacity_tracker.set_value(first_blend())
        patch.get_monster(*local_monster).set_opacity(0)
        patch.remove(patch.turbo)
        self.play(
            FadeIn(patch, rate_func=lambda t: first_blend(), run_time=first_zoom_time),
            self.zoom_to(m0_center, first_zoom_height, end_center=m0_center, run_time=first_zoom_time)
        )
        patch.add(patch.turbo)
        patch.turbo.opacity_tracker.set_value(1)
        patch.turbo.set_opacity(1)
        m0_entry["opacity_fn"] = None
        m0_entry["sprite"].set_opacity(0)
        patch.get_monster(*local_monster).set_opacity(1).set_time(Monster.BOB_END)
        patch_underlay = self.make_underlay(patch.tiles)
        self.add(patch_underlay)
        self.grid = patch
        self.turbo = patch.turbo
        self.wait(1)

        # Turbo tries the middle column and finds the first monster
        turbo = TurboController(self)
        turbo.move_speed = 10
        turbo.try_col(local_monster[0])
        self.wait(1)

        # Turbo tries to get around to the left, and finds the blocker
        turbo.move_to_col(local_monster[0])
        turbo.move_to_row(local_monster[1] - 1)
        turbo.move_speed = 2
        turbo.move(LEFT)
        self.wait(1)

        # Turbo reaches the free lane to the right instead
        turbo.move_speed = 10
        turbo.move_to_col(local_monster[0])
        turbo.move_to_row(local_monster[1] - 1)
        turbo.move(RIGHT)
        turbo.move(DOWN)
        self.wait(1)

        # Zoom out to the whole board, adding blocking monsters to the upper-left of each remaining monster
        self.remove(patch_underlay)
        b0_entry = self.get_entry(0, "blocker")
        self.final_sizes = True
        for entry in (m0_entry, b0_entry):
            entry["sprite"].set_opacity(0)
            entry["opacity_fn"] = lambda: 1 - first_blend()
        self.add(b0_entry["sprite"])
        self.view_hooks.append(first_turbo_hook)
        zoom_out_time = 4
        remaining = [self.get_entry(i, "blocker") for i in range(1, len(blockers))]
        drop_time = 1
        lag = 0.1
        drop_duration = drop_time / (1 + lag * (len(remaining) - 1))
        drop_alpha = [0.0] * len(remaining)
        for k, entry in enumerate(remaining):
            entry["sprite"].set_opacity(0)
            entry["opacity_fn"] = (lambda k: lambda: drop_alpha[k])(k)
            entry["drop_fn"] = (lambda e, k: lambda: UP * 4 * self.get_sprite_size(e["level"]) * (1 - drop_alpha[k]))(entry, k)
            self.add(entry["sprite"])
        pair_braces = []
        pair_labels = []
        final_sizes = []
        for level in range(len(blockers)):
            final_size = max(0.8 * self.tile_size, self.final_base_size * self.final_size_ratio ** level)
            pair_start, pair_end = self.pair_extent(level, final_size)
            brace, normal = self.diagonal_brace(pair_start, pair_end, gap=0.85 * final_size)
            font_size = 36 * self.final_size_ratio ** level
            label = Tex("2", font_size=font_size).set_backstroke(BLACK, 5 * font_size / 36)
            label.next_to(brace.get_tip(), normal, buff=0.1 * np.linalg.norm(pair_end - pair_start))
            brace.set_z_index(400)
            label.set_z_index(400)
            pair_braces.append(brace)
            pair_labels.append(label)
            final_sizes.append(final_size)
        brace_targets = [brace.copy() for brace in pair_braces]
        label_targets = [label.copy() for label in pair_labels]
        target_mids = [(self.pair_extent(level, final_sizes[level])[0] + self.pair_extent(level, final_sizes[level])[1]) / 2 for level in range(len(blockers))]
        for brace, label in zip(pair_braces, pair_labels):
            brace.set_opacity(0)
            label.set_opacity(0)
            self.add(brace, label)

        def update_drops_and_braces(mob, alpha):
            elapsed = alpha * zoom_out_time - (zoom_out_time - drop_time)
            for k in range(len(remaining)):
                drop_alpha[k] = smooth(float(np.clip((elapsed - k * lag * drop_duration) / drop_duration, 0, 1)))
            for level in range(len(blockers)):
                start = max(level - 1, 0) * lag * drop_duration
                grow = smooth(float(np.clip((elapsed - start) / drop_duration, 0, 1)))
                size = self.get_sprite_size(level)
                offset = max(self.tile_size, 0.9 * size)
                monster_pos = self.get_entry(level, "monster")["pos"]
                mid = monster_pos + np.array([-offset / 2, offset / 2, 0])
                for mob, target in ((pair_braces[level], brace_targets[level]), (pair_labels[level], label_targets[level])):
                    mob.become(target)
                    mob.scale(max(grow, 1e-4), about_point=target.get_center())
                    mob.scale(size / final_sizes[level], about_point=target_mids[level])
                    mob.shift(mid - target_mids[level])
                    mob.set_opacity(grow)

        big_start = self.pair_extent(0, final_sizes[0])[0]
        big_end = self.pair_extent(len(blockers) - 1, final_sizes[-1])[1]
        big_normal = np.array([big_end[1] - big_start[1], big_start[0] - big_end[0], 0])
        big_normal = big_normal / np.linalg.norm(big_normal)
        reach = max(np.dot(np.concatenate([m.get_all_points() for m in (*pair_braces, *pair_labels)]) - big_start, big_normal))
        big_brace, normal = self.diagonal_brace(big_start, big_end, gap=reach + 0.03, scaled=False)
        big_brace.set_z_index(400)
        big_size = 44
        brace_ten = Tex("10", font_size=big_size).set_backstroke(BLACK, 5).set_z_index(400)
        brace_ten.next_to(big_brace.get_tip(), normal, buff=0.15)

        self.play(
            FadeOut(patch, rate_func=lambda t: 1 - first_blend(), run_time=zoom_out_time),
            self.zoom_to(m0_center, 4.30, end_center=(0.27, -1.88, 0.00), run_time=zoom_out_time),
            UpdateFromAlphaFunc(Mobject(), update_drops_and_braces, run_time=zoom_out_time, rate_func=linear),
            GrowFromCenter(big_brace, time_span=(zoom_out_time - drop_time, zoom_out_time)),
            Write(brace_ten, time_span=(zoom_out_time - drop_time, zoom_out_time))
        )
        self.view_hooks.remove(first_turbo_hook)
        for entry in (m0_entry, b0_entry, *remaining):
            entry["opacity_fn"] = None
            entry["drop_fn"] = None
            entry["sprite"].set_opacity(1)
        self.refresh_view()

        self.wait(2)

        # Write out the total lives as 2 times 10 equals 20 at the bottom as the camera shifts up to make room, with the 2 formed from copies of the small 2s and the 10 from the brace's label
        equation_size = 36
        total_label = Tex(R"\text{Total lives}", font_size=equation_size)
        lives_equals = Tex("=", font_size=equation_size)
        two = Tex("2", font_size=equation_size)
        dot = Tex(R"\cdot", font_size=equation_size)
        equation_ten = Tex("10", font_size=equation_size)
        equals_twenty = Tex("= 20", font_size=equation_size)
        equation = Group(total_label, lives_equals, two, dot, equation_ten, equals_twenty).arrange(RIGHT, buff=0.15)
        total_label.shift(UP * (two.get_bottom()[1] - total_label[0].get_bottom()[1]))
        frame = self.camera.frame
        end_bottom = frame.get_center()[1] - 0.3 - frame.get_height() * 1.1 / 2
        equation.move_to([0, end_bottom + 0.3 + equation.get_height() / 2, 0])
        for mob in (total_label, lives_equals, two, dot, equation_ten, equals_twenty):
            mob.set_backstroke(BLACK, 5).set_z_index(400)
        self.play(
            frame.animate(run_time=1.2).set_x(0).scale(1.1).shift(DOWN * 0.3),
            Write(total_label, time_span=(0.3, 1.5)),
            Write(lives_equals, time_span=(0.3, 1.5)),
            TransformFromCopy(Group(*pair_labels), two, time_span=(0.3, 1.5)),
            TransformFromCopy(brace_ten, equation_ten, time_span=(0.3, 1.5)),
            AnimationGroup(FadeIn(dot), FadeIn(equals_twenty), lag_ratio=0.3, time_span=(0.3, 1.5))
        )
        self.wait(2)

        # Turn both 10s into approximately log_2 N, fading out the first equals sign, the dot and the equals 20 as the centered total lives slides over to the approximately 2 log_2 N
        final_total = total_label.copy()
        final_two = Tex("2", font_size=equation_size)
        equation_log = Tex(R"\log_2 N", font_size=equation_size)
        approx = Tex(R"\approx", font_size=equation_size)
        final_equation = Group(final_total, approx, final_two, equation_log).arrange(RIGHT, buff=0.15)
        final_equation.move_to(equation)
        equation_log.shift(UP * (final_two.get_bottom()[1] - equation_log[-1].get_bottom()[1]))
        final_total.shift(UP * (final_two.get_bottom()[1] - final_total[0].get_bottom()[1]))
        approx.match_y(final_two)
        final_equation.shift(UP * (two.get_bottom()[1] - final_two.get_bottom()[1]))
        brace_log = Tex(R"\approx \log_2 N", font_size=big_size)
        brace_log.next_to(big_brace.get_tip(), normal, buff=0.15)
        for mob in (final_two, equation_log, approx, brace_log):
            mob.set_backstroke(BLACK, 5).set_z_index(400)
        self.play(
            total_label.animate.move_to(final_total),
            two.animate.move_to(final_two),
            FadeOut(lives_equals),
            FadeOut(dot),
            FadeOut(equals_twenty),
            FadeOut(equation_ten),
            FadeIn(approx),
            FadeIn(equation_log),
            FadeOut(brace_ten),
            FadeIn(brace_log)
        )
        self.wait(3)