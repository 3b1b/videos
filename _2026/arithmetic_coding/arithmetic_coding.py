import math
from functools import lru_cache
import bisect
import decimal
from fractions import Fraction

from manim_imports_ext import *
from _2026.cross_entropy.distribution import DynamicInterval
from _2026.cross_entropy.distribution import StackedProbDistribution
from _2026.cross_entropy.next_char import CHAR_ALPHABET
from _2026.cross_entropy.next_char import get_next_char_distribution
from _2026.cross_entropy.next_char import total_information


def get_random_distribution(length):
    dist = np.random.random(30)
    dist /= sum(dist)
    return dist


@lru_cache(maxsize=None)
def cached_next_char_distribution(context, alphabet=CHAR_ALPHABET):
    if alphabet == CHAR_ALPHABET:
        return np.array(get_next_char_distribution(context), dtype=float)
    return np.array(get_next_char_distribution(context, alphabet), dtype=float)


class RenormalizeAnimation(MoveToTarget):
    def begin(self):
        self.mobject.is_renormalizing = True
        self.mobject.ids_in_transform = {id(mob) for mob in self.mobject.get_family()}
        super().begin()

    def finish(self):
        super().finish()
        self.mobject.is_renormalizing = False
        self.mobject.ids_in_transform = set()
        self.mobject.target = None


def move_tracker_through_zoom(diagram, tracker, end_value, run_time, rate_func=smooth):
    def screen_x(unit_interval, value):
        return unit_interval.n2p(value)[0]

    start_x = screen_x(diagram.unit_interval, tracker.get_value())
    end_x = screen_x(diagram.target.unit_interval, end_value)

    def update(mob, alpha):
        x = interpolate(start_x, end_x, alpha)
        x0 = screen_x(diagram.unit_interval, 0)
        x1 = screen_x(diagram.unit_interval, 1)
        mob.set_value((x - x0) / (x1 - x0))

    return UpdateFromAlphaFunc(tracker, update, run_time=run_time, rate_func=rate_func)


class ArithmeticCodingDiagram(Group):
    def __init__(
        self,
        width=12,
        buff_to_bars=0.25,
        show_decimal_labels=True,
        interval_subdivisions=10,
        char_alphabet=CHAR_ALPHABET,
        label_to_bar_height_ratio=0.5,
        context=" ",
    ):
        self.layers = VGroup()
        self.branches = VGroup()
        self.layer_by_prefix = dict()
        self.min_branch_width = 0
        self.n_visible_rows = None
        self.is_renormalizing = False
        self.ids_in_transform = set()
        self.intervals_hidden = False
        self.intervals = VGroup()
        self.view_half_width = FRAME_WIDTH / 2 + 1
        self.full_width = width
        self.show_decimal_labels = show_decimal_labels
        self.interval_subdivisions = interval_subdivisions
        self.char_alphabet = char_alphabet
        self.label_to_bar_height_ratio = label_to_bar_height_ratio
        self.context = context

        self.unit_interval = DynamicInterval(width=width)
        self.intervals.add(self.unit_interval)
        self.interval_keys = {(1, 0)}  # Of the form (step_size, lower_bound_int)

        self.curr_text = ""  # Start with a neutral context
        self.char_labels_template = Text(char_alphabet)
        self.layers.add(self.get_new_layer(buff=SMALL_BUFF))

        super().__init__(self.intervals, Point(), self.branches, self.layers)

    def get_distribution(self, prefix):
        return cached_next_char_distribution(self.context + prefix, self.char_alphabet).copy()

    def set_char_alphabet(self, char_alphabet):
        self.char_alphabet = char_alphabet
        self.char_labels_template = Text(char_alphabet)
        for prefix, layer in list(self.layer_by_prefix.items()):
            if getattr(layer, "is_branch", False):
                del self.layer_by_prefix[prefix]
        self.branches.set_submobjects([])

        new_layers = []
        for index, old_layer in enumerate(self.layers):
            prefix = old_layer.prefix
            if index == 0:
                mob_above = self.unit_interval[0]
            else:
                mob_above = new_layers[-1].bars[char_alphabet.index(prefix[-1])]
            new_layer = self.make_layer(prefix, mob_above)
            new_layer.shift((old_layer.bars.get_y() - new_layer.bars.get_y()) * UP)
            new_layer.highlight_state = "default"
            new_layer.is_faded = getattr(old_layer, "is_faded", False)
            self.update_bar_strokes(new_layer)
            new_layers.append(new_layer)
        self.layers.set_submobjects(new_layers)
        return self

    def get_text_range(self, text):
        low, high = 0.0, 1.0
        for i, char in enumerate(text):
            dist = self.get_distribution(text[:i])
            cdf = np.cumsum(dist) / dist.sum()
            index = self.char_alphabet.index(char)
            a = cdf[index - 1] if index > 0 else 0.0
            b = cdf[index]
            low, high = low + (high - low) * a, low + (high - low) * b
        return low, high

    def get_new_layer(self, buff=0.1):
        if len(self.layers) == 0:
            mob_above = self.unit_interval[0]
        else:
            mob_above = self.get_letter_bar(self.curr_text[-1])
        return self.make_layer(self.curr_text, mob_above, buff=buff)

    def make_layer(self, prefix, mob_above, buff=0.1, build_width=None):
        distribution = self.get_distribution(prefix)
        target_width = mob_above.get_width()
        layer = StackedProbDistribution(
            distribution,
            labels=self.char_labels_template.copy(),
            width=build_width or target_width,
            label_height_ratio=self.label_to_bar_height_ratio
        )
        if build_width is not None:
            layer.stretch(target_width / layer.bars.get_width(), 0)
            layer.reposition_labels()
        layer.next_to(mob_above, DOWN, buff=buff)
        layer.shift((mob_above.get_left()[0] - layer.bars.get_left()[0]) * RIGHT)

        layer.prefix = prefix
        layer.default_bar_style = [
            (bar.get_fill_color(), bar.get_fill_opacity())
            for bar in layer.bars
        ]
        first_bar = layer.bars[0]
        layer.default_stroke_style = (
            first_bar.get_stroke_color(),
            float(first_bar.get_stroke_width()),
            float(first_bar.get_stroke_opacity()),
        )
        self.layer_by_prefix[prefix] = layer
        return layer

    def make_branch_layer(self, prefix, parent_bar, buff=0.1):
        layer = self.make_layer(prefix, parent_bar, buff=buff, build_width=self.full_width)
        self.update_bar_strokes(layer)
        layer.highlight_state = "default"
        layer.is_branch = True
        layer.is_visible = False
        return layer

    def update_visible_path(self, value):
        x = self.unit_interval.n2p(value)[0]
        n_rows = len(self.layers) if self.n_visible_rows is None else self.n_visible_rows
        path = {""}
        prefix = ""
        layer = self.layer_by_prefix[""]
        while True:
            index = int(np.clip(layer.x_value_to_index(x), 0, len(layer.bars) - 1))
            child_prefix = prefix + self.char_alphabet[index]
            if len(child_prefix) >= n_rows:
                break
            child = self.layer_by_prefix.get(child_prefix)
            if child is None:
                bar = layer.bars[index]
                if bar.get_width() <= self.min_branch_width:
                    break
                child = self.make_branch_layer(child_prefix, bar)
            self.set_layer_visibility(child, True)
            if self.is_renormalizing and id(child.bars) not in self.ids_in_transform:
                self.fit_layer_to_parent(child)
            path.add(child_prefix)
            prefix, layer = child_prefix, child

        for other_prefix, other_layer in self.layer_by_prefix.items():
            if other_prefix not in path:
                self.set_layer_visibility(other_layer, False)

    def show_all_layers(self):
        for prefix in sorted(self.layer_by_prefix, key=len):
            if prefix:
                self.set_layer_visibility(self.layer_by_prefix[prefix], True)

    def set_layer_visibility(self, layer, visible):
        if getattr(layer, "is_visible", True) == visible:
            return
        is_branch = getattr(layer, "is_branch", False)
        if visible:
            if is_branch:
                self.branches.add(layer)
            else:
                layer.set_submobjects(layer.stashed_submobjects)
            self.fit_layer_to_parent(layer)
        else:
            self.reset_layer_style(layer)
            layer.highlight_state = "default"
            if is_branch:
                self.branches.remove(layer)
            else:
                layer.stashed_submobjects = list(layer.submobjects)
                layer.set_submobjects([])
        layer.is_visible = visible

    def fit_layer_to_parent(self, layer):
        parent = self.layer_by_prefix[layer.prefix[:-1]]
        bar = parent.bars[self.char_alphabet.index(layer.prefix[-1])]
        return self.align_layer_to_bar(layer, bar)

    def align_layer_to_bar(self, layer, bar, update_strokes=True):
        layer.stretch(bar.get_width() / layer.bars.get_width(), 0)
        layer.shift((bar.get_left()[0] - layer.bars.get_left()[0]) * RIGHT)
        layer.reposition_labels()
        if update_strokes:
            self.update_bar_strokes(layer)
        return layer

    def update_bar_strokes(self, layer, min_width=0.05, sliver_stroke_width=1.0):
        stroke_color, stroke_width, stroke_opacity = layer.default_stroke_style
        for bar in layer.bars:
            alpha = clip(bar.get_width() / min_width, 0, 1)
            bar.set_stroke(
                color=interpolate_color(bar.get_fill_color(), stroke_color, alpha),
                width=interpolate(sliver_stroke_width, stroke_width, alpha),
                opacity=interpolate(bar.get_fill_opacity(), stroke_opacity, alpha),
            )
        return layer

    def get_sweep_range(self, mob, buff=0.01):
        view = self.target if getattr(self, "target", None) is not None else self
        view_mob = view.get_family()[self.get_family().index(mob)]
        low = view.unit_interval.p2n(view_mob.get_left() + buff * RIGHT)
        high = view.unit_interval.p2n(view_mob.get_right() + buff * LEFT)
        return low, high

    def get_letter_bar(self, char, layer_index=-1):
        index = self.char_alphabet.index(char)
        return self.layers[layer_index].bars[index]

    def get_letter_label(self, char, layer_index=-1):
        index = self.char_alphabet.index(char)
        return self.layers[layer_index].labels[index]

    def add_interval(self, scale, lower_bound_int):
        step = self.interval_subdivisions**(scale)
        interval_key = (step, lower_bound_int)
        if interval_key in self.interval_keys:
            return
        low = lower_bound_int * step
        high = (lower_bound_int + 1) * step
        interval = DynamicInterval(
            x_range=(low, high),
            width=get_norm(self.unit_interval.n2p(high) - self.unit_interval.n2p(low)),
            subdivisions=self.interval_subdivisions,
            include_numbers=self.show_decimal_labels,
            include_endpoint_numbers=False,
            number_font_size=24 + scale * 2,
        )
        interval.shift(self.unit_interval.n2p(low) - interval.n2p(low))
        self.intervals.add(interval)
        self.interval_keys.add(interval_key)

    def populate_intervals(self, x_min, x_max):
        log_val = np.log(x_max - x_min) / np.log(self.interval_subdivisions)
        min_scale = int(np.ceil(np.round(log_val, 1)))

        for scale in range(-1, min_scale - 1, -1):
            step = self.interval_subdivisions**(scale)
            for lower_bound_int in range(int(x_min / step) - 1, int(x_max / step) + 1):
                self.add_interval(scale, lower_bound_int)
        return self

    def populate_visible_intervals(self, x_left, x_right):
        min_width = self.unit_interval.width_fade_range[0]
        unit_width = x_right - x_left
        v_left = (-self.view_half_width - x_left) / unit_width
        v_right = (self.view_half_width - x_left) / unit_width
        scale = -1
        while self.interval_subdivisions**scale * unit_width > min_width:
            step = self.interval_subdivisions**(scale)
            i_low = max(math.floor(v_left / step) - 1, 0)
            i_high = min(math.floor(v_right / step) + 1, round(1 / step) - 1)
            for lower_bound_int in range(i_low, i_high + 1):
                self.add_interval(scale, lower_bound_int)
            scale -= 1
        return self

    def get_conditional_probability(self, char, layer_index=-1):
        idx = self.char_alphabet.index(char)
        return self.layers[layer_index].distribution[idx]

    def get_absolute_information(self, text):
        result = 0
        for layer, char in zip(self.layers, text):
            result += -math.log2(layer.distribution[self.char_alphabet.index(char)])
        return result

    def get_text_interval(self, text):
        low, high = 0.0, 1.0
        for i, char in enumerate(text):
            dist = self.get_distribution(text[:i])
            dist = dist / dist.sum()
            cumulative = np.cumsum(dist)
            index = self.char_alphabet.index(char)
            low, high = (
                low + (high - low) * (cumulative[index] - dist[index]),
                low + (high - low) * cumulative[index],
            )
        return low, high

    @staticmethod
    def get_binary_code(low, high, max_bits=60, contain_interval=False):
        for n_bits in range(1, max_bits + 1):
            k = math.ceil(low * 2**n_bits)
            end = (k + 1) / 2**n_bits if contain_interval else k / 2**n_bits
            if end <= high if contain_interval else end < high:
                return format(k, f"0{n_bits}b")
        raise ValueError("Interval too small to encode")

    def show_text_path(self, text):
        path = {""}
        for i in range(1, len(text) + 1):
            prefix = text[:i]
            if prefix not in self.layer_by_prefix:
                parent = self.layer_by_prefix[text[:i - 1]]
                self.make_branch_layer(prefix, parent.bars[self.char_alphabet.index(text[i - 1])])
            self.set_layer_visibility(self.layer_by_prefix[prefix], True)
            path.add(prefix)
        for prefix, layer in self.layer_by_prefix.items():
            if prefix not in path:
                self.set_layer_visibility(layer, False)
        return [self.layer_by_prefix[prefix] for prefix in sorted(path, key=len)]

    @staticmethod
    def get_binary_digits(value, n_bits):
        value = clip(value, 0, 1 - 1e-12)
        bits = ""
        for _ in range(n_bits):
            value *= 2
            bit = int(value)
            bits += str(bit)
            value -= bit
        return bits

    def get_layer_chain(self, value):
        x = self.unit_interval.n2p(value)[0]
        chain = []
        prefix = ""
        while prefix in self.layer_by_prefix:
            layer = self.layer_by_prefix[prefix]
            if not getattr(layer, "is_visible", True):
                break
            index = int(np.clip(layer.x_value_to_index(x), 0, len(layer.bars) - 1))
            chain.append((layer, index))
            prefix += self.char_alphabet[index]
        return chain, prefix

    def decode_value(self, value, low, high, prefix="", n_chars=1):
        result = ""
        for _ in range(n_chars):
            dist = self.get_distribution(prefix + result)
            dist = dist / dist.sum()
            cumulative = np.cumsum(dist)
            alpha = (value - low) / (high - low) if high > low else 0
            index = int(min(np.searchsorted(cumulative, alpha, side="right"), len(dist) - 1))
            low, high = (
                low + (high - low) * (cumulative[index] - dist[index]),
                low + (high - low) * cumulative[index],
            )
            result += self.char_alphabet[index]
        return result

    def get_word_at_value(self, value, n_chars=None):
        if n_chars is None:
            n_chars = len(self.layers)
        chain, prefix = self.get_layer_chain(value)
        prefix = prefix[:n_chars]
        if len(prefix) < n_chars:
            parent, index = chain[-1]
            bar = parent.bars[index]
            low, high = (self.unit_interval.p2n(point) for point in (bar.get_left(), bar.get_right()))
            prefix += self.decode_value(value, low, high, prefix, n_chars - len(prefix))
        return prefix

    def reset_layer_style(self, layer):
        for bar, (color, opacity) in zip(layer.bars, layer.default_bar_style):
            bar.set_fill(color, opacity)

    def hide_intervals(self):
        self.intervals_hidden = True
        self.intervals.suspend_updating()
        return self.intervals.animate.set_opacity(0)

    def fade_out_layers(self, layers=None):
        if layers is None:
            layers = self.layers
        for layer in layers:
            layer.is_faded = True
        return VGroup(*layers).animate.set_opacity(0)

    def restyle_layer(self, layer, value, unit_interval=None, other_bar_opacity=0.35, center=None):
        if unit_interval is None:
            unit_interval = self.unit_interval
        layer.set_opacity(1)
        self.reset_layer_style(layer)
        layer.reposition_labels()
        x = unit_interval.n2p(value)[0]
        index = int(np.clip(layer.x_value_to_index(x), 0, len(layer.bars) - 1))
        layer.highlight(index, other_bar_opacity=other_bar_opacity)
        if center is not None:
            bar = layer.bars[index]
            if bar.get_left()[0] <= center[0] <= bar.get_right()[0]:
                layer[1][index].match_x(center)
        self.update_bar_strokes(layer)
        return index

    def restore_layer(self, layer, value, other_bar_opacity=0.35, center=None, **kwargs):
        if isinstance(layer, int):
            layer = self.layers[layer]
        layer.is_faded = False
        restyled = layer.copy()
        layer.highlight_state = self.restyle_layer(
            restyled, value, other_bar_opacity=other_bar_opacity, center=center
        )
        return Transform(layer, restyled, **kwargs)

    def restore_layers_in_target(self, layers, value, other_bar_opacity=0.35, center=None):
        target_of = dict(zip(map(id, self.get_family()), self.target.get_family()))
        for layer in layers:
            layer.is_faded = False
            layer.highlight_state = self.restyle_layer(
                target_of[id(layer)], value, self.target.unit_interval,
                other_bar_opacity=other_bar_opacity, center=center,
            )

    def highlight_value(self, value, color=None, other_bar_opacity=0.35):
        chain, _ = self.get_layer_chain(value)
        chain_indices = {id(layer): index for layer, index in chain}
        for layer in self.layer_by_prefix.values():
            if not getattr(layer, "is_visible", True) or getattr(layer, "is_faded", False):
                continue
            new_state = chain_indices.get(id(layer), "default")
            if new_state == "default" and getattr(layer, "highlight_state", None) == "default":
                continue
            self.reset_layer_style(layer)
            if new_state != "default":
                if color is None:
                    layer.highlight(new_state, other_bar_opacity=other_bar_opacity)
                else:
                    layer.highlight(new_state, color, other_bar_opacity=other_bar_opacity)
                self.update_bar_strokes(layer)
            layer.highlight_state = new_state

    # Animations
    def renormalize_animation(
        self,
        x_min,
        x_max,
        run_time=3,
        center=ORIGIN,
        center_curr_text=False,
        center_text=None,
        center_on_text_bar=False,
        stretch_factor=None,
        fade_thin_strokes=False,
        point_func=None,
        **kwargs
    ):
        if point_func is None:
            point_func = self.intervals[0].n2p
        x_mid = (x_min + x_max) / 2
        p_left, p_mid, p_right = [point_func(x) for x in (x_min, x_mid, x_max)]

        if stretch_factor is None:
            stretch_factor = self.full_width / get_norm(p_right - p_left)
        x_shift = (center - p_mid)[0] * RIGHT

        if not self.intervals_hidden:
            self.populate_intervals(x_min, x_max)
            self.populate_visible_intervals(*(
                (self.unit_interval.n2p(value)[0] + x_shift[0]) * stretch_factor
                for value in (0, 1)
            ))
            for interval in self.intervals:
                interval.update_opacity_from_width()

        self.generate_target()
        for interval in self.target.intervals:
            interval.shift(x_shift)
            interval.stretch(stretch_factor, 0, about_point=ORIGIN)
        for layer in [*self.target.layers, *self.target.branches]:
            if not getattr(layer, "is_visible", True):
                continue
            layer.shift(x_shift)
            layer.stretch(stretch_factor, 0, about_point=ORIGIN)
            layer.reposition_labels()
            if fade_thin_strokes:
                self.update_bar_strokes(layer)

        target_of = dict(zip(map(id, self.get_family()), self.target.get_family()))
        for prefix in sorted(self.layer_by_prefix, key=len):
            if not prefix:
                continue
            layer = self.layer_by_prefix[prefix]
            parent = self.layer_by_prefix.get(prefix[:-1])
            if parent is None or not getattr(layer, "is_visible", True) or not getattr(parent, "is_visible", True):
                continue
            parent_bar = parent.bars[self.char_alphabet.index(prefix[-1])]
            if id(layer) not in target_of or id(parent_bar) not in target_of:
                continue
            self.align_layer_to_bar(
                target_of[id(layer)], target_of[id(parent_bar)],
                update_strokes=fade_thin_strokes,
            )

        if center_curr_text:
            center_text = self.curr_text
        if center_text is not None:
            path = []
            for i, char in enumerate(center_text):
                layer = self.layer_by_prefix.get(center_text[:i])
                if layer is None or not getattr(layer, "is_visible", True) or id(layer) not in target_of:
                    continue
                target_layer = target_of[id(layer)]
                index = self.char_alphabet.index(char)
                path.append((target_layer, index))
            if path:
                deepest_layer, deepest_index = path[-1]
                if center_on_text_bar:
                    label_x = deepest_layer.bars[deepest_index].get_center()[0]
                else:
                    label_x = center[0]
                for target_layer, index in path:
                    bar = target_layer.bars[index]
                    if bar.get_left()[0] <= label_x <= bar.get_right()[0]:
                        target_layer[1][index].set_x(label_x)

        for layer in [*self.target.layers, *self.target.branches]:
            if getattr(layer, "is_faded", False):
                layer.set_opacity(0)
        if self.intervals_hidden:
            self.target.intervals.set_opacity(0)

        return RenormalizeAnimation(self, run_time=run_time, **kwargs)

    def highlight_letter(
        self,
        char,
        color=None,
        layer_index=-1,
        other_bar_opacity=0.35,
        add_to_text=False
    ):
        index = self.char_alphabet.index(char)
        animation = self.layers[layer_index].animate.highlight(
            index,
            color,
            other_bar_opacity=other_bar_opacity
        )

        if add_to_text:
            self.curr_text += char

        return animation

    def zoom_in_on_letter(self, char, layer_index=-1, add_to_text=True, **kwargs):
        if add_to_text:
            idx = layer_index % len(self.layers)
            if idx >= len(self.curr_text) or self.curr_text[idx] != char:
                self.curr_text = self.curr_text[:idx] + char
        return self.zoom_in_on_letter_range((char, char), layer_index=layer_index, **kwargs)

    def zoom_in_on_letter_range(self, letter_range, layer_index=-1, **kwargs):
        char1, char2 = letter_range
        bar1 = self.get_letter_bar(char1, layer_index)
        bar2 = self.get_letter_bar(char2, layer_index)
        x_min = self.unit_interval.p2n(bar1.get_left())
        x_max = self.unit_interval.p2n(bar2.get_right())
        if x_min > x_max:
            raise ValueError("Second letter in range must be alphabetically after first letter")
        return self.renormalize_animation(x_min, x_max, center_curr_text=True, **kwargs)

    def fade_in_new_layer(self, char=None, buff=0):
        layer = self.get_new_layer()
        self.layers.add(layer)
        return FadeIn(layer)


class IntroduceCharacterModel(InteractiveScene):

    def construct(self):
        # Show a few example distributions
        frame = self.frame
        input_phrase = "compression is "
        # input_phrase = "mathematics"
        n_initial_letters = 1
        char_labels = CHAR_ALPHABET.replace(" ", "_")
        distribution = get_next_char_distribution(input_phrase[:n_initial_letters])
        bar_chart = self.get_bar_chart(distribution, char_labels)

        out_arrow = Line(3 * UP, 3 * RIGHT, path_arc=-90 * DEG, stroke_width=8, buff=0)
        out_arrow.add_tip(width=0.5, length=0.5)
        out_arrow.set_color(GREY_B)
        out_arrow.shift(bar_chart.get_bottom() - out_arrow.get_end() + 5 * UP)
        model = ImageMobject(Path(
            self.file_writer.get_output_file_rootname().parent.parent,
            "Mitchell Animations", "LanguageModel-Vectorized", "LanguageModel-VectorStatic.png"
        ))
        model.set_width(5)
        model.rotate(-2 * DEG)
        model.next_to(out_arrow.get_start(), LEFT)
        in_arrow = Vector(RIGHT, thickness=5)
        in_arrow.next_to(model, LEFT)
        in_arrow.scale(1.1, about_edge=LEFT)

        def get_in_text(s, font_size=72):
            result = Text(f"“{s}”", font_size=font_size)
            result.next_to(in_arrow, LEFT, buff=0.15)
            result.shift(0.05 * UP)
            return result

        def get_bar_chart(in_text):
            return self.get_bar_chart(
                distribution=get_next_char_distribution(in_text),
                labels=char_labels
            )

        in_text_mob = get_in_text(input_phrase[:n_initial_letters])

        frame.reorient(0, 0, 0, (-5.60, 2.73, 0.00), 12.89)
        frame.save_state()
        self.add(model, in_text_mob, in_arrow, out_arrow, bar_chart)
        self.wait(0.5)
        for n in range(n_initial_letters + 1, len(input_phrase) + 1):
            in_text_mob.set_submobjects(get_in_text(input_phrase[:n]))
            new_chart = get_bar_chart(input_phrase[:n])
            self.play(ReplacementTransform(bar_chart, new_chart), run_time=0.25)
            bar_chart = new_chart
            self.wait(0.5)

        # Highlight distribution and limited vocabulary
        wide_char_rect = SurroundingRectangle(bar_chart.labels, buff=0.05)
        wide_char_rect.set_stroke(YELLOW, 2)
        char_rects = VGroup(
            wide_char_rect.copy().set_width(label.get_width() + 0.1, stretch=True).match_x(label)
            for label in bar_chart.labels
        )
        alphabet_rects = char_rects[:26]
        punc_rects = char_rects[26:]

        in_rect = SurroundingRectangle(in_text_mob)
        out_rect = SurroundingRectangle(bar_chart)
        in_rect.set_stroke(TEAL, 3)
        out_rect.set_stroke(TEAL, 3)
        out_arrow.set_z_index(1)

        self.play(ShowCreation(in_rect))
        self.wait()
        self.play(
            frame.animate(time_span=(0.5, 5)).to_default_state().set_y(-1),
            ReplacementTransform(in_rect, out_rect, run_time=3)
        )
        self.wait()
        self.play(
            FadeOut(out_rect),
            ShowCreation(alphabet_rects, lag_ratio=0.05, run_time=3),
        )
        self.wait()
        self.play(
            FadeOut(alphabet_rects, lag_ratio=0.01),
            ShowCreation(punc_rects, lag_ratio=0.1),
        )
        self.wait()
        self.play(
            frame.animate(run_time=3).restore(),
            FadeOut(punc_rects, time_span=(1, 2)),
        )

        # Show blank space input
        for n in range(len(input_phrase), -1, -1):
            in_text_mob.set_submobjects(get_in_text(input_phrase[:n]))
            new_chart = get_bar_chart(input_phrase[:n] or " ")
            self.play(ReplacementTransform(bar_chart, new_chart), run_time=0.1)
            bar_chart = new_chart
            self.wait(0.1)
        self.wait()

        self.play(
            frame.animate.reorient(0, 0, 0, (-1.69, 1.39, 0.00), 9.99),
            LaggedStart(*(
                bar.animate(rate_func=there_and_back).set_fill(YELLOW)
                for bar in bar_chart.bars
            ), lag_ratio=0.25),
            LaggedStart(*(
                FadeIn(rect, rate_func=there_and_back)
                for rect in char_rects
            ), lag_ratio=0.25),
            run_time=7
        )

        # Transition to horizontal stack
        diagram = ArithmeticCodingDiagram()
        layer = diagram.layers[0]
        new_dec_labels = self.get_stacked_distribution_dec_labels(layer)

        for bar in bar_chart.bars:
            og = bar.copy()
            bar.rotate(90 * DEG)
            bar.replace(og, stretch=True)

        kw = dict(run_time=3, lag_ratio=0.05)
        self.play(
            LaggedStart(
                (FadeTransform(dec1, dec2)
                 for dec1, dec2 in zip(bar_chart.dec_labels, new_dec_labels)),
                group_type=Group,
                **kw
            ),
            ReplacementTransform(bar_chart.bars, layer.bars, **kw),
            ReplacementTransform(bar_chart.labels, layer.labels, **kw),
            LaggedStartMap(FadeOut, Group(in_text_mob, in_arrow, model, out_arrow), shift=UP, time_span=(1, 3)),
            frame.animate(run_time=3).to_default_state().set_y(-1),
        )
        self.add(layer)
        self.wait()

    def get_bar_chart(
        self,
        distribution,
        labels,
        bar_colors=(BLUE_E, TEAL),
        spacing=0.15,
        bar_width=0.25,
        unit_height=15,
        max_height=5,
        label_font_size=36,
        dec_font_size=16,
        bottom=2 * DOWN
    ):
        bars = VGroup(
            Rectangle(width=bar_width, height=prob * unit_height)
            for prob in distribution
        )
        bars.arrange(RIGHT, buff=spacing, aligned_edge=DOWN)
        bars.set_fill(bar_colors, 1, gradient_direction=RIGHT)
        bars.set_stroke(WHITE, 1)
        bars.set_max_height(max_height, stretch=True)
        bars.center()

        dec_labels = VGroup(
            DecimalNumber(100 * prob, font_size=dec_font_size, unit="%", num_decimal_places=1)
            for prob in distribution
        )
        dec_labels.set_fill(GREY_B)
        char_labels = Text(labels, font_size=label_font_size)
        char_labels.next_to(bars, DOWN, SMALL_BUFF)

        for bar, char, dec in zip(bars, char_labels, dec_labels):
            char.match_x(bar)
            dec.next_to(bar, UP, SMALL_BUFF)

        result = VGroup(bars, char_labels, dec_labels)
        result.labels = char_labels
        result.dec_labels = dec_labels
        result.bars = bars
        result.move_to(bottom, DOWN)
        return result

    def get_stacked_distribution_dec_labels(self, layer, font_size=12, num_decimal_places=2):
        dec_labels = VGroup(
            DecimalNumber(x, font_size=font_size, num_decimal_places=num_decimal_places)
            for x in layer.distribution
        )
        dec_labels.set_fill(GREY_B)
        for dec, bar in zip(dec_labels, layer.bars):
            dec.next_to(bar, DOWN, buff=SMALL_BUFF)
            if dec.get_width() > bar.get_width():
                dec.set_opacity(0)
        return dec_labels

    def get_stacked_distribution_pct_labels(self, layer, font_size=12, num_decimal_places=2):
        pct_labels = VGroup(
            DecimalNumber(x * 100, font_size=font_size, num_decimal_places=num_decimal_places, unit=R"\%")
            for x in layer.distribution
        )
        pct_labels.set_fill(GREY_B)
        for pct, bar in zip(pct_labels, layer.bars):
            pct.next_to(bar, DOWN, buff=SMALL_BUFF)
            if pct.get_width() > bar.get_width():
                pct.set_opacity(0)
        return pct_labels

    def old_animations(self):
        for group in bar_chart:
            for mob in group:
                mob.save_state()
                mob.scale(0)
                mob.set_opacity(0)
                mob.move_to(model.get_right())

        frame.reorient(0, 0, 0, (-3.64, 2.97, 0.00), 11.64)
        self.add(model, in_text, in_arrow, out_arrow)
        kw = dict(lag_ratio=0.02, path_arc=-45 * DEG, run_time=2)
        self.play(*(
            LaggedStartMap(Restore, group, **kw)
            for group in bar_chart
        ))
        self.wait()


class ArithmeticCodingExplanation(IntroduceCharacterModel):
    def show_model_producing_layer(self, diagram):
        frame = self.frame
        layer = diagram.get_new_layer()
        diagram.layers.add(layer)
        target = layer.copy()
        layer.set_opacity(0)

        end_frame = frame.copy().match_y(diagram)
        model_group = self.get_decoding_model_group(diagram.curr_text, layer.distribution)
        model_group.set_width(12)
        if model_group.get_height() > 3.5:
            model_group.set_height(3.5)
        model_group.next_to(target, DOWN, buff=0.75)
        model_group.set_x(end_frame.get_x())
        in_text, in_arrow, model, out_arrow, chart = model_group

        frame_top = end_frame.get_top()[1]
        frame_bottom = min(end_frame.get_bottom()[1], model_group.get_bottom()[1] - 0.4)
        self.play(
            frame.animate.set_height(frame_top - frame_bottom).set_y((frame_top + frame_bottom) / 2),
            FadeIn(model),
            GrowArrow(in_arrow),
            FadeIn(in_text),
        )
        self.play(
            GrowArrow(out_arrow),
            LaggedStart(*(GrowFromEdge(bar, DOWN) for bar in chart.bars), lag_ratio=0.02),
            FadeIn(chart.labels, lag_ratio=0.02),
            FadeIn(chart.dec_labels, lag_ratio=0.02),
            run_time=1.5,
        )
        self.wait()

        for bar in chart.bars:
            original = bar.copy()
            bar.rotate(90 * DEG)
            bar.replace(original, stretch=True)
        kw = dict(run_time=2, lag_ratio=0.02)
        self.play(
            ReplacementTransform(chart.bars, target.bars, **kw),
            ReplacementTransform(chart.labels, target.labels, **kw),
            FadeOut(chart.dec_labels, run_time=1),
            FadeOut(Group(in_text, in_arrow, model, out_arrow), shift=DOWN, run_time=1),
            frame.animate(run_time=2).set_height(end_frame.get_height()).move_to(end_frame),
        )
        self.remove(target.bars, target.labels)
        layer.become(target)
        self.add(layer)

    def get_decoding_model_group(self, prefix, distribution):
        chart = self.get_bar_chart(distribution, CHAR_ALPHABET.replace(" ", "_"))
        model = ImageMobject(Path(
            self.file_writer.get_output_file_rootname().parent.parent,
            "Mitchell Animations", "LanguageModel-Vectorized", "LanguageModel-VectorStatic.png"
        ))
        model.set_width(0.8 * chart.get_height())
        model.rotate(-2 * DEG)
        model.next_to(chart, LEFT, buff=2)
        out_arrow = Arrow(model.get_right(), chart.get_left(), buff=0.3, thickness=5)
        out_arrow.set_color(GREY_B)
        in_arrow = Vector(1.1 * RIGHT, thickness=5)
        in_arrow.next_to(model, LEFT)
        in_text = Text(f"“{prefix}”", font_size=72)
        in_text.next_to(in_arrow, LEFT, buff=0.15)
        return Group(in_text, in_arrow, model, out_arrow, chart)

    interval_width = 12

    def construct(self):
        # Add diagram
        frame = self.frame
        diagram = ArithmeticCodingDiagram()
        layer = diagram.layers[0]
        dec_labels = self.get_stacked_distribution_dec_labels(layer)

        frame.set_y(-1)
        self.add(layer, dec_labels)

        # Show full width
        over_brace = Brace(layer, UP)
        over_brace.refresh_bounding_box()
        over_brace.save_state()
        over_brace.stretch(1e-4, 0, about_edge=LEFT)

        width_label = DecimalNumber(0.00)

        def update_width_label(label):
            label.set_value(over_brace.get_width() / layer.get_width())
            label.next_to(over_brace, UP, buff=0.35)
            label.set_opacity(clip(over_brace.get_width() / 5, 0, 1))

        new_dec_rects = VGroup(
            SurroundingRectangle(dec, buff=0.05).set_stroke(YELLOW, 1, opacity=dec.get_opacity())
            for dec in dec_labels
        )

        self.add(layer.bars, Point(), layer.labels)
        self.play(
            layer.bars.animate.set_fill(YELLOW, 0.7).set_anim_args(rate_func=there_and_back, lag_ratio=0.05, run_time=3),
            FadeIn(new_dec_rects, rate_func=there_and_back, lag_ratio=0.05, run_time=3),
        )
        self.wait()
        self.play(
            Restore(over_brace),
            UpdateFromFunc(width_label, update_width_label),
            run_time=2
        )
        self.wait()

        # Show unit interval
        brace_group = VGroup(over_brace, width_label)
        unit_interval = diagram.unit_interval
        self.play(
            Write(unit_interval, lag_ratio=0.01),
            brace_group.animate.next_to(unit_interval[0], UP, MED_LARGE_BUFF),
            frame.animate.set_width(13).scale(1.1).set_y(0),
            run_time=2
        )
        unit_interval.numbers.set_backstroke(BLACK, 3)
        self.play(FadeOut(brace_group), run_time=2)
        self.wait()

        # Show a value over this interval
        x_tracker = ValueTracker()
        get_x = x_tracker.get_value
        x_arrow = Vector(DOWN, thickness=5)
        x_arrow.add_updater(lambda m: m.move_to(unit_interval.n2p(get_x()), DOWN))
        x_arrow.set_z_index(-1)
        x_dec = DecimalNumber(0, num_decimal_places=3)
        x_dec.f_always.set_value(get_x)
        x_dec.always.next_to(x_arrow, UP, SMALL_BUFF)
        layer.add_updater(lambda m: m.highlight(m.float_to_index(get_x())))

        self.add(layer)
        self.play(
            VFadeIn(x_arrow, time_span=(0, 1)),
            VFadeIn(x_dec, time_span=(0, 1)),
            x_tracker.animate.set_value(1),
            run_time=6
        )

        # Highlight "t"
        t_bar, p_bar, q_bar = VGroup(
            diagram.get_letter_bar(char)
            for char in "tpq"
        )

        t_brace = Brace(t_bar, DOWN)
        p_brace = Brace(p_bar, DOWN)
        t_brace_label = DecimalNumber(diagram.get_conditional_probability("t"), font_size=24)
        t_brace_label.next_to(t_brace, DOWN, SMALL_BUFF)
        p_brace_label = DecimalNumber(diagram.get_conditional_probability("p"), font_size=24)
        p_brace_label.next_to(p_brace, DOWN, SMALL_BUFF)

        pre_dec_label = dec_labels[ord("t") - ord("a")]

        self.play(
            frame.animate.scale(1 / 1.1),
            VFadeOut(x_dec),
            x_tracker.animate.set_value(unit_interval.p2n(layer.bars[19].get_center())),
            run_time=2
        )
        self.play(
            x_tracker.animate(rate_func=wiggle, run_time=2).set_value(unit_interval.p2n(layer.bars[19].get_left() + 0.2 * LEFT)),
            GrowFromCenter(t_brace),
            TransformFromCopy(pre_dec_label, t_brace_label),
            FadeOut(dec_labels)
        )
        layer.clear_updaters()
        self.play(FadeOut(x_arrow))
        self.wait()

        # Highlight "p"
        self.add(diagram)
        self.play(
            diagram.highlight_letter("p", other_bar_opacity=0.25),
            ReplacementTransform(t_brace, p_brace),
            ReplacementTransform(t_brace_label, p_brace_label),
        )
        self.wait()

        # Show "q"
        self.play(
            diagram.zoom_in_on_letter_range(("p", "q"), stretch_factor=18),
            UpdateFromFunc(p_brace, lambda m: m.become(Brace(p_bar, DOWN))),
            UpdateFromFunc(p_brace_label, lambda m: m.next_to(p_brace, DOWN, SMALL_BUFF)),
            run_time=1.3
        )

        q_brace = Brace(q_bar, DOWN)
        q_brace_label = DecimalNumber(
            diagram.get_conditional_probability("q"),
            num_decimal_places=3,
            font_size=24,
        )
        q_brace_label.next_to(q_brace, DOWN)

        self.play(
            TransformFromCopy(p_brace, q_brace),
            FadeTransform(p_brace_label.copy(), q_brace_label),
            diagram.highlight_letter("q"),
        )
        self.wait()
        self.add(layer.bars, Point(), layer.labels)
        self.play(
            FadeOut(VGroup(p_brace, q_brace, p_brace_label, q_brace_label)),
            layer.bars.animate.set_fill(opacity=1).set_submobject_colors_by_gradient(BLUE_E, TEAL_E).set_stroke(WHITE, 1),
        )
        self.wait()
        self.play(diagram.renormalize_animation(0, 1), run_time=2)
        self.wait()

        # Cycle through some letters, ask about P("math")
        p_math = Tex("P(``\\text{math}\")?")
        p_math.to_edge(UP, buff=1).fix_in_frame()
        self.play(FadeIn(p_math, UP))
        self.wait()

        # Zoom in on the "m"
        show_model = True
        self.play(diagram.highlight_letter("m"))
        self.play(diagram.zoom_in_on_letter("m"))
        if show_model:
            self.show_model_producing_layer(diagram)
        else:
            self.play(diagram.fade_in_new_layer(), self.camera.frame.animate.match_y(diagram))
        self.wait()

        # Show the domination of the vowels
        pct_labels = self.get_stacked_distribution_pct_labels(diagram.layers[1], font_size=25)

        def get_letter_pct_label(char):
            brace = Brace(diagram.get_letter_bar(char), DOWN, buff=SMALL_BUFF)
            label = pct_labels[diagram.char_alphabet.index(char)].next_to(brace, DOWN, buff=SMALL_BUFF)
            return VGroup(brace, label)

        pct_label = get_letter_pct_label("a")
        self.play(
            GrowFromCenter(pct_label[0]),
            Write(pct_label[1]),
        )
        for letter in "eiou":
            self.wait(0.5)
            new_label = get_letter_pct_label(letter)
            self.play(
                ReplacementTransform(pct_label[0], new_label[0]),
                FadeTransformPieces(pct_label[1], new_label[1]),
            )
            pct_label = new_label
        self.wait(0.5)
        self.play(FadeOut(pct_label))
        self.wait(1)

        # Zoom out to show the full width of the diagram
        self.play(diagram.renormalize_animation(0, 1))
        brace = Brace(diagram.layers[0], DOWN)
        self.play(GrowFromEdge(brace, UP), FadeOut(diagram.layers[1]))

        # Show the width of just the "m"
        new_brace = Brace(diagram.get_letter_bar("m", layer_index=0))
        label = new_brace.get_tex("P(``\\text{m}\")", font_size=35)
        self.play(AnimationGroup(brace.animate.become(new_brace), FadeIn(label), lag_ratio=0.6), run_time=2.5)

        # Bring back the second layer
        self.play(
            AnimationGroup(
                VGroup(brace, label).animate.align_to(diagram.layers[1].get_bottom() + DOWN * 0.1, UP),
                FadeIn(diagram.layers[1]),
                lag_ratio=0.3
            )
        )

        # Renormalize around the "m" again
        renormalize_anim = diagram.zoom_in_on_letter("m", layer_index=0)
        new_brace = Brace(diagram.target.get_letter_bar("m", layer_index=0)).align_to(diagram.layers[1].get_bottom() + DOWN * 0.1, UP)
        new_label = new_brace.get_tex("P(``\\text{m}\")", font_size=35)
        self.play(
            renormalize_anim,
            brace.animate(run_time=3).become(new_brace),
            label.animate(run_time=3).become(new_label)
        )

        # Show the chain rule
        new_brace = Brace(diagram.get_letter_bar("a"), DOWN, buff=SMALL_BUFF)
        new_label = new_brace.get_tex(f"P(``\\text{{m}}\") \\cdot P(``\\text{{a}}\" | ``\\text{{m}}\")", font_size=36, buff=SMALL_BUFF)
        self.play(
            ReplacementTransform(brace, new_brace),
            TransformMatchingShapes(label, new_label),
            run_time=1.7
        )
        brace, label = new_brace, new_label
        self.wait(1)

        # Show the two letter probabilities
        def get_two_letter_prob_label(char):
            brace = Brace(diagram.get_letter_bar(char), DOWN, buff=SMALL_BUFF)
            label = brace.get_tex(f"P(``\\text{{m{char}}}\")", font_size=36, buff=SMALL_BUFF)
            return VGroup(brace, label)
        two_letter_prob_label = get_two_letter_prob_label("a")
        equals = Tex("=").rotate(PI * 0.5).next_to(label, DOWN, buff=0.1)
        self.play(
            FadeOut(brace),
            label.animate.shift(DOWN).fade(0.4),
            FadeIn(two_letter_prob_label)
        )
        self.play(FadeIn(equals))
        self.wait(1)
        self.play(FadeOut(VGroup(equals, label)))
        for letter in "eiou":
            self.wait(0.5)
            new_label = get_two_letter_prob_label(letter)
            self.play(
                ReplacementTransform(two_letter_prob_label[0], new_label[0]),
                FadeTransformPieces(two_letter_prob_label[1], new_label[1]),
            )
            two_letter_prob_label = new_label
        self.wait(0.5)
        self.play(FadeOut(two_letter_prob_label))
        self.wait(1)

        # Zoom in on the "a"
        self.play(diagram.highlight_letter("a"))
        self.play(diagram.zoom_in_on_letter("a"))
        if show_model:
            self.show_model_producing_layer(diagram)
        else:
            self.play(diagram.fade_in_new_layer(), self.camera.frame.animate.match_y(diagram))

        # Show the probabilities for the third layer
        def get_three_letter_prob_label(char):
            brace = Brace(diagram.get_letter_bar(char), DOWN, buff=SMALL_BUFF)
            label = brace.get_tex(f"P(``\\text{{ma{char}}}\")", font_size=36, buff=SMALL_BUFF)
            return VGroup(brace, label)
        three_letter_prob_label = get_three_letter_prob_label("d")
        self.play(FadeIn(three_letter_prob_label))
        for letter in "lnt":
            self.wait(0.5)
            new_label = get_three_letter_prob_label(letter)
            self.play(
                ReplacementTransform(three_letter_prob_label[0], new_label[0]),
                FadeTransformPieces(three_letter_prob_label[1], new_label[1]),
            )
            three_letter_prob_label = new_label
        self.wait(1)

        # Zoom in on the "t"
        self.play(FadeOut(three_letter_prob_label), diagram.highlight_letter("t"))
        self.play(diagram.zoom_in_on_letter("t"))
        if show_model:
            self.show_model_producing_layer(diagram)
        else:
            self.play(diagram.fade_in_new_layer(), self.camera.frame.animate.match_y(diagram))

        # Attach the probability label
        brace = Brace(diagram.get_letter_bar("h"), DOWN, buff=SMALL_BUFF)
        label = brace.get_tex(f"P(``\\text{{math}}\")", font_size=40, buff=SMALL_BUFF)
        self.play(GrowFromEdge(brace, UP, run_time=2), TransformMatchingShapes(p_math.set_z_index(100), label, run_time=2))
        self.wait(2)

        # Zoom in on the "h"
        math_bar = diagram.get_letter_bar("h")
        brace.add_updater(lambda m: m.become(Brace(math_bar, DOWN, buff=SMALL_BUFF)))
        label.add_updater(lambda m: brace.put_at_tip(m, buff=SMALL_BUFF))
        self.play(diagram.highlight_letter("h"))
        self.play(diagram.zoom_in_on_letter("h"))
        brace.clear_updaters()
        label.clear_updaters()

        # Show the slider going over the range again
        h_bar = diagram.get_letter_bar("h")
        h_min, h_max = diagram.get_sweep_range(h_bar)
        x_tracker = ValueTracker(h_min)
        get_x = x_tracker.get_value
        x_arrow = Vector(DOWN, thickness=5)
        x_arrow.add_updater(lambda m: m.move_to(unit_interval.n2p(get_x()), DOWN))
        x_arrow.set_z_index(-1)
        x_dec = DecimalNumber(x_tracker.get_value(), num_decimal_places=7, font_size=17)
        x_dec.f_always.set_value(get_x)
        x_dec.always.next_to(x_arrow, UP, SMALL_BUFF)
        for layer in diagram.layers:
            layer.add_updater(lambda m: m.highlight(m.x_value_to_index(x_arrow.get_x())))

        self.wait(1)
        self.play(
            VFadeIn(x_arrow, time_span=(0, 1)),
            VFadeIn(x_dec, time_span=(0, 1)),
            x_tracker.animate.set_value(h_max),
            run_time=16.25
        )
        self.play(x_tracker.animate.set_value(h_min), run_time=16.25)

        # Track the word as the x value changes
        word_opacity_tracker = ValueTracker(0)

        def get_word_mob(word):
            mob = Text(f"|{word.replace(" ", "_")}|").set_height(0.7)
            mob.to_edge(UP, buff=1.3)
            mob.remove(mob[0], mob[-1])
            mob.set_opacity(word_opacity_tracker.get_value())
            return mob

        word_tracker = always_redraw(
            lambda: get_word_mob(diagram.get_word_at_value(get_x()).replace(" ", "_"))
        )
        self.add(word_tracker)

        t_zoom = diagram.zoom_in_on_letter("t", layer_index=2, run_time=1)
        t_min, t_max = diagram.get_sweep_range(diagram.get_letter_bar("t", layer_index=2))
        self.play(
            FadeOut(VGroup(brace, label)),
            self.camera.frame.animate.shift(UP),
            word_opacity_tracker.animate.set_value(1),
            t_zoom,
            x_tracker.animate(run_time=6).set_value(t_min)
        )

        # Zoom out to the "ma" range
        for layer in diagram.layers:
            layer.clear_updaters()

        def update_diagram_from_tracker(mob):
            diagram.update_visible_path(get_x())
            diagram.highlight_value(get_x())

        highlighter = Mobject()
        highlighter.add_updater(update_diagram_from_tracker)
        self.add(highlighter)

        math_value = unit_interval.p2n(h_bar.get_center())
        a_zoom = diagram.zoom_in_on_letter(
            "a", layer_index=1,
            add_to_text=False,
            fade_thin_strokes=True,
            run_time=3,
        )
        a_min, a_max = diagram.get_sweep_range(diagram.get_letter_bar("a", layer_index=1))
        self.play(a_zoom, move_tracker_through_zoom(diagram, x_tracker, a_max, run_time=4))
        self.play(x_tracker.animate(run_time=3.8).set_value(a_min))

        # Zoom all the way out to the unit interval
        full_zoom = diagram.renormalize_animation(0, 1, fade_thin_strokes=True, run_time=2)
        self.play(full_zoom, move_tracker_through_zoom(diagram, x_tracker, 1, run_time=9))
        self.wait(0.25)

        # Sweep across every possible four letter word
        self.play(x_tracker.animate(run_time=8).set_value(0))
        word_tracker.suspend_updating()
        word_tracker.become(get_word_mob("aaaa"))
        self.wait(0.25)

        if False:
            # Switch to a cased alphabet and a monospace word tracker
            n_base_rows = len(diagram.layers)
            row_tracker = ValueTracker(n_base_rows)
            n_letters = 64
            letter_fade_width = 6
            letter_tracker = ValueTracker(0)
            align_tracker = ValueTracker(1)
            word_lift_tracker = ValueTracker(0.55)
            dots_opacity_tracker = ValueTracker(0)
            start_frame_height = frame.get_height()
            word_x_rel = (word_tracker.get_x() - frame.get_x()) / frame.get_width()
            word_y_rel = (word_tracker.get_y() - frame.get_y()) / frame.get_height()
            word_bottom_rel = (word_tracker.get_bottom()[1] - frame.get_y()) / frame.get_height()

            def get_visible_layers():
                return [
                    layer for layer in diagram.layer_by_prefix.values()
                    if getattr(layer, "is_visible", True) and not getattr(layer, "is_faded", False)
                ]

            def get_deepest_visible_layer():
                return max(get_visible_layers(), key=lambda layer: len(layer.prefix))

            def decode_word(value, n_chars):
                low = Fraction(0)
                width = Fraction(1)
                value = Fraction(value)
                word = ""
                for _ in range(n_chars):
                    cdf = np.cumsum(diagram.get_distribution(word))
                    cdf /= cdf[-1]
                    alpha = float((value - low) / width)
                    index = int(min(np.searchsorted(cdf, alpha, side="right"), len(cdf) - 1))
                    start = Fraction(cdf[index - 1]) if index > 0 else Fraction(0)
                    low += width * start
                    width *= Fraction(cdf[index]) - start
                    word += diagram.char_alphabet[index]
                return word

            def get_long_word():
                word = decode_word(get_x(), n_letters)
                scale = frame.get_height() / start_frame_height
                new_mob = Text(f"|{word}|", font="Consolas").set_height(0.5 * scale)
                new_mob.remove(new_mob[0], new_mob[-1])
                centered_x = frame.get_x() + word_x_rel * frame.get_width()
                left_x = frame.get_left()[0] + 0.3 * scale + new_mob.get_width() / 2
                new_mob.move_to(np.array([
                    interpolate(centered_x, left_x, align_tracker.get_value()),
                    frame.get_y() + word_y_rel * frame.get_height() + word_lift_tracker.get_value() * scale,
                    0,
                ]))
                for index, glyph in enumerate(new_mob):
                    glyph.set_opacity(clip((letter_tracker.get_value() - index) / letter_fade_width, 0, 1))
                return new_mob

            def update_rows(mob):
                row_value = row_tracker.get_value()
                n_rows = int(np.ceil(row_value - 1e-6))
                diagram.n_visible_rows = n_rows
                diagram.update_visible_path(get_x())
                diagram.highlight_value(get_x())
                deepest = get_deepest_visible_layer()
                alpha = row_value - (n_rows - 1)
                if n_rows > n_base_rows and len(deepest.prefix) == n_rows - 1 and alpha < 1:
                    deepest.reposition_labels()
                    diagram.update_bar_strokes(deepest)
                    deepest.highlight_state = "faded"
                    for bar in deepest.bars:
                        bar.set_fill(opacity=alpha * bar.get_fill_opacity())
                        bar.set_stroke(opacity=alpha * bar.get_stroke_opacity())
                    for label in deepest.labels:
                        label.set_fill(opacity=alpha * label.get_fill_opacity())
                for prefix in list(diagram.layer_by_prefix):
                    layer = diagram.layer_by_prefix[prefix]
                    is_hidden = not getattr(layer, "is_visible", True)
                    if getattr(layer, "is_branch", False) and len(prefix) >= n_base_rows and is_hidden:
                        del diagram.layer_by_prefix[prefix]

            highlighter.suspend_updating()
            old_layers = VGroup(*(
                layer.copy()
                for layer in sorted(get_visible_layers(), key=lambda layer: len(layer.prefix))
            ))
            old_main_layers = list(diagram.layers)
            diagram.set_char_alphabet("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,'!?")
            self.remove(*(
                mob
                for layer in old_main_layers
                for part in [layer, *getattr(layer, "stashed_submobjects", [])]
                for mob in part.get_family()
            ))
            self.add(diagram.layers)
            diagram.update_visible_path(get_x())
            diagram.highlight_value(get_x())
            new_layers = sorted(get_visible_layers(), key=lambda layer: len(layer.prefix))

            long_word = get_long_word()
            long_word.add_updater(lambda m: m.become(get_long_word()))
            self.add(old_layers, long_word)
            fade_lag = 0.8 / max(len(new_layers) - 1, 1)
            self.play(
                *(
                    FadeOut(old_layer, time_span=(fade_lag * i, fade_lag * i + 1.2))
                    for i, old_layer in enumerate(old_layers)
                ),
                *(
                    FadeIn(new_layer, time_span=(fade_lag * i, fade_lag * i + 1.2))
                    for i, new_layer in enumerate(new_layers)
                ),
                FadeOut(word_tracker),
                run_time=2,
            )
            self.remove(old_layers, word_tracker)
            word_tracker = long_word
            highlighter.clear_updaters()
            highlighter.add_updater(update_rows)
            highlighter.resume_updating()
            self.wait()

            # Add infinitely many layers
            dots = Tex(R"\vdots", font_size=60)

            def update_dots(mob):
                mob.next_to(get_deepest_visible_layer(), DOWN, buff=0.2)
                mob.set_x(unit_interval.n2p(get_x())[0])
                mob.set_fill(opacity=dots_opacity_tracker.get_value())

            dots.add_updater(update_dots)
            self.add(dots)

            new_height = 1.1 * start_frame_height
            diagram_top = max(unit_interval.get_top()[1], x_arrow.get_top()[1])
            new_y = diagram_top + 0.3 * new_height / FRAME_HEIGHT - word_bottom_rel * new_height
            new_bottom = new_y - new_height / 2
            top_row_y = diagram.layers[0].get_y()
            row_step = diagram.layers[0].get_height() + 0.1
            n_total_rows = n_base_rows
            while top_row_y - n_total_rows * row_step - 0.25 > new_bottom + 1.0:
                n_total_rows += 1

            self.play(
                frame.animate.set_height(new_height).set_y(new_y).set_anim_args(time_span=(0, 2)),
                row_tracker.animate.set_value(n_total_rows).set_anim_args(time_span=(0.5, 1.5), rate_func=linear),
                dots_opacity_tracker.animate.set_value(1).set_anim_args(time_span=(1.5, 2)),
                letter_tracker.animate.set_value(n_letters + letter_fade_width).set_anim_args(time_span=(0, 2), rate_func=linear),
                run_time=2.5,
            )
            self.wait()

            # Track the infinite string
            rng = np.random.default_rng(3)
            self.play(x_tracker.animate.set_value(rng.uniform(0.75, 0.85)), run_time=10)
            self.play(x_tracker.animate.set_value(rng.uniform(0.1, 0.2)), run_time=10)
            self.wait(0.5)
            for _ in range(50):
                x_tracker.set_value(rng.uniform(0.01, 0.99))
                self.wait(0.3)
        else:
            # Reset back to "math"
            word_tracker.resume_updating()
            self.play(x_tracker.animate.set_value(math_value), run_time=4)
        self.wait()

        # Clarify the decoding process
        highlighter.suspend_updating()
        word_tracker.suspend_updating()
        self.play(diagram.fade_out_layers(), word_tracker.animate.set_opacity(0))
        self.remove(word_tracker)
        self.wait(1)

        string = "math"
        decoded = VGroup()
        for i, letter in enumerate(string):
            layer = diagram.layers[i]
            restyled = diagram.restore_layer(i, get_x()).target_mobject
            model_group = self.get_decoding_model_group(string[:i], layer.distribution)
            model_group.set_width(12)
            if model_group.get_height() > 3.5:
                model_group.set_height(3.5)
            model_group.next_to(restyled, DOWN, buff=0.75)
            model_group.set_x(frame.get_x())
            in_text, in_arrow, model, out_arrow, chart = model_group

            frame.save_state()
            frame_top = frame.get_top()[1]
            frame_bottom = min(frame.get_bottom()[1], model_group.get_bottom()[1] - 0.4)
            in_text_anims = [FadeIn(VGroup(in_text[0], in_text[-1]))]
            if len(decoded) > 0:
                in_text_anims.append(TransformFromCopy(decoded, in_text[1:-1]))
            self.play(
                frame.animate.set_height(frame_top - frame_bottom).set_y((frame_top + frame_bottom) / 2),
                FadeIn(model),
                GrowArrow(in_arrow),
                *in_text_anims,
            )
            self.play(
                GrowArrow(out_arrow),
                LaggedStart(*(GrowFromEdge(bar, DOWN) for bar in chart.bars), lag_ratio=0.02),
                FadeIn(chart.labels, lag_ratio=0.02),
                FadeIn(chart.dec_labels, lag_ratio=0.02),
                run_time=1.5,
            )
            self.wait()

            for bar in chart.bars:
                original = bar.copy()
                bar.rotate(90 * DEG)
                bar.replace(original, stretch=True)
            kw = dict(run_time=2, lag_ratio=0.02)
            self.play(
                ReplacementTransform(chart.bars, restyled.bars, **kw),
                ReplacementTransform(chart.labels, restyled.labels, **kw),
                FadeOut(chart.dec_labels, run_time=1),
                FadeOut(Group(in_text, in_arrow, model, out_arrow), shift=DOWN, run_time=1),
                Restore(frame, run_time=2),
            )
            self.remove(restyled.bars, restyled.labels)
            layer.become(restyled)
            self.wait(0.5)
            new_decoded = get_word_mob(string[:i + 1])
            self.play(
                *(ReplacementTransform(old, new) for old, new in zip(decoded, new_decoded)),
                FadeIn(new_decoded[i], shift=0.25 * DOWN),
            )
            decoded = new_decoded
            self.play(diagram.zoom_in_on_letter(letter, layer_index=i))

        # Show a new layer with the EOM token added
        if False:
            eom_prob = 0.05
            char_dist = diagram.get_distribution(string)
            eom_dist = np.append((1 - eom_prob) * char_dist / char_dist.sum(), eom_prob)

            parent_bar = diagram.get_letter_bar(string[-1], layer_index=len(string) - 1)
            h_low, h_high = diagram.get_text_range(string)
            start_rel = (x_arrow.get_x() - parent_bar.get_left()[0]) / parent_bar.get_width()
            end_rel = 1 - eom_prob / 2
            slide_tracker = ValueTracker(0)

            def update_arrow(arrow):
                rel = interpolate(start_rel, end_rel, slide_tracker.get_value())
                arrow.set_x(interpolate(parent_bar.get_left()[0], parent_bar.get_right()[0], rel))
                x_tracker.set_value(interpolate(h_low, h_high, rel))

            x_arrow.clear_updaters()
            x_arrow.add_updater(update_arrow)
            self.play(slide_tracker.animate.set_value(1), run_time=2)
            self.wait(0.5)

            eom_labels = VGroup(*diagram.char_labels_template.copy(), Text("EOM", font="Consolas").set_color(YELLOW))
            eom_layer = StackedProbDistribution(
                eom_dist,
                labels=eom_labels,
                width=parent_bar.get_width(),
                label_height_ratio=diagram.label_to_bar_height_ratio,
            )
            eom_layer.next_to(parent_bar, DOWN, buff=0.1)
            eom_layer.shift((parent_bar.get_left()[0] - eom_layer.bars.get_left()[0]) * RIGHT)
            eom_layer.prefix = string
            eom_layer.default_bar_style = [(bar.get_fill_color(), bar.get_fill_opacity()) for bar in eom_layer.bars]
            first_bar = eom_layer.bars[0]
            eom_layer.default_stroke_style = (
                first_bar.get_stroke_color(),
                float(first_bar.get_stroke_width()),
                float(first_bar.get_stroke_opacity()),
            )
            eom_layer.highlight_state = "default"
            diagram.update_bar_strokes(eom_layer)

            model_group = self.get_decoding_model_group(string, eom_dist)
            in_text, in_arrow, model, out_arrow, chart = model_group
            eom_chart_label = Text("EOM", font="Consolas", font_size=24).set_color(YELLOW)
            eom_chart_label.set_max_width(0.8 * (chart.bars[1].get_x() - chart.bars[0].get_x()))
            eom_chart_label.match_x(chart.bars[-1]).align_to(chart.labels[0], DOWN)
            chart.labels.add(eom_chart_label)
            chart.remove(chart.dec_labels)
            model_group.set_width(12)
            if model_group.get_height() > 3.5:
                model_group.set_height(3.5)
            model_group.next_to(eom_layer, DOWN, buff=0.75)
            model_group.set_x(frame.get_x())

            frame.save_state()
            frame_top = frame.get_top()[1]
            frame_bottom = min(frame.get_bottom()[1], model_group.get_bottom()[1] - 0.4)
            self.play(
                frame.animate.set_height(frame_top - frame_bottom).set_y((frame_top + frame_bottom) / 2),
                FadeIn(model),
                GrowArrow(in_arrow),
                FadeIn(VGroup(in_text[0], in_text[-1])),
                TransformFromCopy(decoded, in_text[1:-1]),
            )
            self.play(
                GrowArrow(out_arrow),
                LaggedStart(*(GrowFromEdge(bar, DOWN) for bar in chart.bars), lag_ratio=0.02),
                FadeIn(chart.labels, lag_ratio=0.02),
                run_time=1.5,
            )
            self.wait()

            for bar in chart.bars:
                original = bar.copy()
                bar.rotate(90 * DEG)
                bar.replace(original, stretch=True)
            kw = dict(run_time=2, lag_ratio=0.02)
            self.play(
                ReplacementTransform(chart.bars, eom_layer.bars, **kw),
                ReplacementTransform(chart.labels, eom_layer.labels, **kw),
                FadeOut(Group(in_text, in_arrow, model, out_arrow), shift=DOWN, run_time=1),
                Restore(frame, run_time=2),
            )
            self.remove(eom_layer.bars, eom_layer.labels)
            diagram.layers.add(eom_layer)
            self.add(eom_layer)
            self.wait()

            # Zoom in on the EOM token
            def bar_point(value):
                return interpolate(parent_bar.get_left(), parent_bar.get_right(), (value - h_low) / (h_high - h_low))

            zoom = diagram.renormalize_animation(
                interpolate(h_low, h_high, 1 - eom_prob), h_high,
                center_curr_text=True,
                point_func=bar_point,
                run_time=3,
            )
            eom_target = diagram.target.layers[-1]
            eom_target.highlight(len(eom_dist) - 1)
            diagram.update_bar_strokes(eom_target)
            eom_layer.highlight_state = len(eom_dist) - 1
            self.play(zoom)

        # Zoom back out to the full unit interval
        self.play(diagram.renormalize_animation(0, 1, fade_thin_strokes=True, run_time=3))
        self.wait()

        # Hand the readout back to the live word tracker
        x_arrow.clear_updaters()
        x_arrow.add_updater(lambda m: m.move_to(unit_interval.n2p(get_x()), DOWN))
        self.remove(*decoded)
        word_tracker.set_opacity(1)
        self.add(word_tracker)

        # Choose random values
        highlighter.resume_updating()
        word_tracker.resume_updating()
        random.seed(1)
        for _ in range(50):
            x_tracker.set_value(random.random())
            self.wait(1)

        # Set the tracker back to "math"
        self.play(x_tracker.animate.set_value(math_value), run_time=2)

        # Show the meaning of the first decimal digit
        x_dec.clear_updaters()
        self.play(x_dec.animate.scale(2).align_to(x_dec, DOWN))
        self.play(x_dec[2].animate.set_color(YELLOW))
        intervals = VGroup(*[
            Line(unit_interval.n2p(0.1 * i), unit_interval.n2p(0.1 * (i + 1))).set_color(YELLOW)
            for i in range(10)
        ])
        for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4]:
            self.remove(intervals)
            self.add(intervals[i])
            self.wait(0.1)
        self.wait(1)
        self.play(FadeOut(intervals[i]), x_dec[2].animate.set_color(WHITE))

        # Helpers for converting to binary
        highlighter.suspend_updating()
        word_tracker.suspend_updating()
        n2p = unit_interval.n2p
        line_y = n2p(0)[1]
        highlight_range = [0, 0.5]

        def value_to_x(value):
            ref_low, ref_high = highlight_range
            x_low = n2p(ref_low)[0]
            x_high = n2p(ref_high)[0]
            return x_low + (value - ref_low) * (x_high - x_low) / (ref_high - ref_low)

        def put_on_value_range(line, low_value, high_value, margin=1):
            frame_left = frame.get_left()[0] - margin
            frame_right = frame.get_right()[0] + margin
            left = clip(value_to_x(low_value), frame_left, frame_right)
            right = clip(value_to_x(high_value), frame_left, frame_right)
            right = max(right, left + 1e-3)
            line.set_points_by_ends(np.array([left, line_y, 0]), np.array([right, line_y, 0]))

        binary_line = Line(n2p(0), n2p(1)).set_stroke(GREY_B, 2)
        binary_line.add_updater(lambda m: put_on_value_range(m, 0, 1))

        label_style = ["fraction"]

        def get_dyadic_tex(numer, denom):
            if numer == 0:
                return "0"
            if numer == denom:
                return "1"
            if label_style[0] == "fraction":
                return Rf"\frac{{{numer}}}{{{denom}}}"
            power = int(math.log2(denom))
            while numer % 2 == 0:
                numer //= 2
                power -= 1
            if numer == 1:
                return Rf"2^{{-{power}}}"
            return Rf"{numer} \cdot 2^{{-{power}}}"

        def get_dyadic_mark(numer, denom):
            level = max(int(math.log2(denom)) - 1, 0)
            tick_height = max(0.3 * 0.85**level, 0.12)
            font_size = 30
            point = n2p(numer / denom)
            tick = Line(point + 0.5 * tick_height * DOWN, point + 0.5 * tick_height * UP)
            tick.set_stroke(GREY_B, 2)
            mark = VGroup(tick)
            if label_style[0] == "fraction":
                label = Tex(get_dyadic_tex(numer, denom), font_size=font_size)
                label.next_to(tick, UP, SMALL_BUFF)
                label.set_backstroke(BLACK, 3)
                mark.add(label)
            mark.numer = numer
            mark.denom = denom
            mark.value = numer / denom

            def update_mark(mark):
                mark[0].move_to(n2p(mark.value))
                if len(mark) > 1:
                    mark[1].next_to(mark[0], UP, SMALL_BUFF)

            mark.add_updater(update_mark)
            mark.set_z_index(1)
            return mark

        def get_visible_value_range(margin=0.5):
            x0 = n2p(0)[0]
            x1 = n2p(1)[0]
            half_width = frame.get_width() / 2 + margin
            return [(frame.get_x() + sign * half_width - x0) / (x1 - x0) for sign in (-1, 1)]

        def get_dyadic_marks(level):
            denom = 2**level
            low, high = get_visible_value_range()
            numers = range(max(math.ceil(low * denom), 0), min(math.floor(high * denom), denom) + 1)
            return VGroup(
                get_dyadic_mark(numer, denom)
                for numer in numers
                if level == 1 or numer % 2 == 1
            )

        tick_glyph_template = Text("0.1", font="Consolas", font_size=20)
        tick_glyph_advance = (tick_glyph_template[2].get_x() - tick_glyph_template[0].get_x()) / 2
        tick_glyph_height = tick_glyph_template[0].get_height()
        tick_glyph_origin = tick_glyph_template[0].get_center()
        tick_glyphs = {
            char: (glyph, glyph.get_center() - tick_glyph_origin - i * tick_glyph_advance * RIGHT)
            for i, (char, glyph) in enumerate(zip("0.1", tick_glyph_template))
        }
        tick_label_cache = dict()

        def get_tick_label(string):
            if string not in tick_label_cache:
                label = VGroup()
                for i, char in enumerate(string):
                    glyph, offset = tick_glyphs[char]
                    label.add(glyph.copy().move_to(offset + (i - (len(string) - 1) / 2) * tick_glyph_advance * RIGHT))
                label.anchor = np.zeros(3)
                label.last_opacity = None
                tick_label_cache[string] = label
            return tick_label_cache[string]

        def get_tick_string(numer, level):
            if level == 0:
                return str(numer)
            return "." + bin(numer)[2:].zfill(level)

        def get_dyadic_ruler(fade=0, ref_spacing=0.35, max_height=0.45, height_ratio=0.7, max_depth=5, n_ticks=500, margin=0.5):
            ticks = VGroup(Line(ORIGIN, UP) for _ in range(n_ticks))
            ticks.set_stroke(GREY_B, 2)
            ticks.fade = ValueTracker(fade)
            ticks.set_z_index(1)
            ticks.labels = VGroup()
            ticks.labels.set_z_index(1)
            ticks.level_fits = dict()

            def update_ruler(ticks, dt):
                ref_low, ref_high = highlight_range
                x_ref_low = value_to_x(ref_low)
                slope = (value_to_x(ref_high) - x_ref_low) / (ref_high - ref_low)
                frame_width = frame.get_width()
                v_left = ref_low + (frame.get_left()[0] - margin - x_ref_low) / slope
                v_right = ref_low + (frame.get_right()[0] + margin - x_ref_low) / slope
                fade = ticks.fade.get_value()
                label_y = line_y + 0.3 + tick_glyph_height / 2
                shown_labels = []
                n_used = 0
                level = 0
                while n_used < len(ticks):
                    depth = math.log2(ref_spacing * frame_width / (slope * 2.0**-level))
                    if depth >= max_depth:
                        break
                    opacity = fade * clip(max_depth - depth, 0, 1)
                    height = max_height * height_ratio**clip(depth, 0, max_depth)
                    stroke_width = interpolate(1, 2.5, height / max_height)
                    spacing = slope * 2.0**-level
                    label_length = level + 1 if level > 0 else 1
                    width_fit = clip((spacing / (label_length * tick_glyph_advance) - 1.05) / 0.25, 0, 1)
                    smooth_fit = width_fit * clip((spacing / frame_width - 0.2) / 0.12, 0, 1)
                    target_fit = float(smooth_fit >= 0.5)
                    level_fit = ticks.level_fits.get(level, target_fit)
                    level_fit += clip(target_fit - level_fit, -dt / 0.4, dt / 0.4)
                    ticks.level_fits[level] = level_fit
                    denom = 2**level
                    i_low = max(math.ceil(v_left * denom), 0)
                    i_high = min(math.floor(v_right * denom), denom)
                    for i in range(i_low, i_high + 1):
                        if (level > 0 and i % 2 == 0) or n_used >= len(ticks):
                            continue
                        x = x_ref_low + (i / denom - ref_low) * slope
                        tick = ticks[n_used]
                        tick.put_start_and_end_on(
                            np.array([x, line_y - height / 2, 0]),
                            np.array([x, line_y + height / 2, 0]),
                        )
                        tick.set_stroke(width=stroke_width, opacity=opacity)
                        n_used += 1
                        label_opacity = opacity * level_fit
                        if label_opacity <= 1e-3:
                            continue
                        label = get_tick_label(get_tick_string(i, level))
                        position = np.array([x, label_y, 0])
                        label.shift(position - label.anchor)
                        label.anchor = position
                        if label.last_opacity != label_opacity:
                            label.set_fill(opacity=label_opacity)
                            label.last_opacity = label_opacity
                        shown_labels.append(label)
                    level += 1
                for tick in ticks[n_used:]:
                    tick.set_stroke(opacity=0)
                if ticks.labels.submobjects != shown_labels:
                    ticks.labels.set_submobjects(shown_labels)

            ticks.add_updater(update_ruler)
            ticks.update()
            return ticks

        def zoom_to_interval(low, high, screen_fraction=0.7, run_time=2, **kwargs):
            mid = (low + high) / 2
            span = (high - low) * diagram.full_width / (screen_fraction * frame.get_width())
            return diagram.renormalize_animation(mid - span / 2, mid + span / 2, run_time=run_time, **kwargs)

        def get_half(bit, low=0, high=1):
            mid = (low + high) / 2
            return (low, mid) if bit == "0" else (mid, high)

        highlight = Line(n2p(0), n2p(0.5)).set_stroke(YELLOW, 5)
        highlight.add_updater(lambda m: put_on_value_range(m, *highlight_range))

        bin_scale = x_dec.get_height() / Text(".0", font="Consolas").get_height()
        bin_center_x = x_dec.get_x()
        bin_bottom_y = x_dec.get_bottom()[1] + UP
        bin_template = Text("0.1", font="Consolas").scale(bin_scale)
        bin_advance = (bin_template[2].get_x() - bin_template[0].get_x()) / 2
        bin_glyphs = {
            char: (glyph, glyph.get_center() - bin_template[0].get_center() - i * bin_advance * RIGHT)
            for i, (char, glyph) in enumerate(zip("0.1", bin_template))
        }

        def get_binary_text(string):
            mob = VGroup()
            for i, char in enumerate(string):
                glyph, offset = bin_glyphs[char]
                mob.add(glyph.copy().move_to(offset + i * bin_advance * RIGHT))
            return mob

        def get_binary_number(bits, highlight_last=True):
            mob = get_binary_text("." + bits)
            mob.set_x(bin_center_x)
            mob.shift((bin_bottom_y - mob.get_bottom()[1]) * UP)
            if highlight_last:
                mob[-1].set_color(YELLOW)
            return mob

        level_marks = [get_dyadic_marks(1)]

        # Convert everything to binary
        self.play(
            FadeOut(x_dec),
            FadeOut(x_arrow),
            FadeOut(word_tracker),
            diagram.fade_out_layers(),
            diagram.hide_intervals(),
            FadeIn(binary_line),
            FadeIn(level_marks[0]),
            run_time=2,
        )

        word = "math"
        word_path = diagram.show_text_path(word[:-1])
        for layer in word_path[1:]:
            layer.is_faded = True
            layer.set_opacity(0)
        last_bar = word_path[-1].bars[diagram.char_alphabet.index(word[-1])]
        word_low, word_high = diagram.get_text_range(word)
        word_bits = diagram.get_binary_code(word_low, word_high)
        n_bits = len(word_bits)
        self.wait()

        # Choose the first bit
        binary_number = get_binary_number("0")
        self.add(binary_number, highlight)
        for bit in ("1", word_bits[0]) if word_bits[0] == "0" else ("1",):
            self.wait(0.6)
            self.remove(binary_number)
            binary_number = get_binary_number(bit)
            self.add(binary_number)
            highlight_range[:] = get_half(bit)

        bits = word_bits[0]
        low, high = get_half(bits)

        # Choose the remaining bits
        for k in range(2, n_bits + 2):
            step_time = 0.75 if k <= 3 else max(0.75 * 0.5**(k - 3), 0.1)
            self.play(zoom_to_interval(low, high, run_time=2 * step_time))
            if k > n_bits:
                break

            if label_style[0] == "fraction":
                marks = get_dyadic_marks(k)
                level_marks.append(marks)
                self.play(FadeIn(marks), run_time=step_time)
            else:
                self.wait(step_time)

            bit = word_bits[k - 1]
            bits += bit
            low, high = get_half(bit, low, high)
            self.remove(binary_number)
            binary_number = get_binary_number(bits)
            self.add(binary_number)
            highlight_range[:] = [low, high]
            self.wait(0.2)

            if k == 3:
                label_style[0] = "power"
                old_marks = VGroup(*level_marks)
                ruler = get_dyadic_ruler(fade=0)
                self.add(ruler, ruler.labels)
                self.play(
                    UpdateFromAlphaFunc(Mobject(), lambda m, a: old_marks.set_opacity(1 - a)),
                    ruler.fade.animate.set_value(1),
                )
                self.remove(*level_marks)

        self.remove(binary_number)
        binary_number = get_binary_number(bits, highlight_last=False)
        self.add(binary_number)
        self.wait()

        binary_number_line = VGroup(binary_line, *level_marks)

        # Show the range of real numbers
        def get_aligned_binary_text(string):
            text = get_binary_text(string)
            text.align_to(binary_number, LEFT).align_to(binary_number, DOWN)
            return text

        long_text = get_aligned_binary_text("." + bits + "0" * 40)
        n_trail = sum(glyph.get_left()[0] < frame.get_right()[0] for glyph in long_text[n_bits + 1:]) + 1
        zeros = get_aligned_binary_text("." + bits + "0" * n_trail)[n_bits + 1:]
        ones = get_aligned_binary_text("." + bits + "1" * n_trail)[n_bits + 1:]
        continuation = VGroup(VGroup(zero, one) for zero, one in zip(zeros, ones))
        continuation.set_color(TEAL)

        arrow_tracker = ValueTracker(low)
        trail_opacity_tracker = ValueTracker(0)
        n_shown_tracker = ValueTracker(n_trail)

        def get_n_shown():
            return math.ceil(n_shown_tracker.get_value())

        def get_shown_value():
            scale = 2**(n_bits + get_n_shown())
            return math.floor(arrow_tracker.get_value() * scale) / scale

        def update_continuation(group):
            extra = diagram.get_binary_digits(get_shown_value(), n_bits + n_trail)[n_bits:]
            n_shown = get_n_shown()
            for i, (slot, bit) in enumerate(zip(group, extra)):
                opacity = trail_opacity_tracker.get_value() * (1 - i * 0.04) if i < n_shown else 0
                slot[0].set_opacity(opacity if bit == "0" else 0)
                slot[1].set_opacity(opacity if bit == "1" else 0)

        arrow_tip_y = unit_interval.get_y()

        range_arrow = Vector(DOWN, thickness=5)
        range_arrow.set_z_index(-1)
        range_arrow.add_updater(lambda m: m.move_to(
            np.array([n2p(get_shown_value())[0], arrow_tip_y, 0]), DOWN
        ))
        arrow_opacity_tracker = ValueTracker(0)
        range_arrow.add_updater(lambda m: m.set_opacity(arrow_opacity_tracker.get_value()))
        continuation.add_updater(update_continuation)
        self.add(range_arrow, continuation)
        self.play(arrow_tracker.animate(run_time=2).set_value(high), arrow_opacity_tracker.animate.set_value(1))
        self.play(arrow_tracker.animate(run_time=2).set_value(low))
        interval_width = n2p(high)[0] - n2p(low)[0]
        n_significant = sum(interval_width / 2**(i + 1) >= 0.02 for i in range(n_trail))
        self.play(
            arrow_tracker.animate(run_time=6).set_value(low + 0.93 * (high - low)),
            trail_opacity_tracker.animate.set_value(0.8),
            n_shown_tracker.animate(time_span=(4.5, 7), rate_func=rush_from).set_value(0),
        )

        # Bring back the diagram
        self.remove(continuation)

        word_zoom = diagram.renormalize_animation(word_low, word_high, center_text=word, run_time=3)
        diagram.restore_layers_in_target(word_path, (word_low + word_high) / 2, center=ORIGIN)
        binary_number.generate_target()
        bits_brace = Brace(binary_number.target[1:], DOWN, buff=SMALL_BUFF)
        bits_label = bits_brace.get_text(f"{n_bits} bits", font_size=30)
        bits_shift = range_arrow.get_top()[1] + 0.35 - bits_label.get_bottom()[1]
        VGroup(binary_number.target, bits_brace, bits_label).shift(bits_shift * UP)
        word_mob = get_word_mob(word)
        word_mob.next_to(binary_number.target, UP, buff=MED_SMALL_BUFF)
        word_mob.match_x(binary_number.target)
        label_x_min = frame.get_left()[0] - 0.5
        label_x_max = frame.get_right()[0] + 0.5
        for layer in word_path:
            for label in layer.labels:
                label.set_x(clip(label.get_x(), label_x_min, label_x_max))
        self.play(
            word_zoom,
            MoveToTarget(binary_number, run_time=2, time_span=(1, 3)),
            FadeIn(word_mob, shift=0.5 * DOWN, run_time=2, time_span=(1, 3)),
        )
        self.wait()

        # Show the number of bits used for the word
        self.play(
            GrowFromCenter(bits_brace),
            FadeIn(bits_label, shift=0.25 * DOWN),
        )
        self.wait()

        # Show that one fewer bit is not enough
        short_numer = int(word_bits[:-1], 2)
        red_range = [short_numer / 2**(n_bits - 1), (short_numer + 1) / 2**(n_bits - 1)]
        old_range = list(highlight_range)

        def update_highlight_range(mob, alpha):
            highlight_range[:] = [interpolate(a, b, alpha) for a, b in zip(old_range, red_range)]

        short_brace = Brace(binary_number[1:-1], DOWN, buff=SMALL_BUFF)
        short_label = short_brace.get_text(f"{n_bits - 1} bits", font_size=30)
        self.play(
            zoom_to_interval(*red_range, run_time=2, center_text=word, center_on_text_bar=True),
            UpdateFromAlphaFunc(highlight, update_highlight_range, run_time=2),
            binary_number[-1].animate.set_opacity(0.2),
            ReplacementTransform(bits_brace, short_brace, run_time=2),
            FadeTransformPieces(bits_label, short_label, run_time=2),
        )
        bits_brace, bits_label = short_brace, short_label

        target_lines = VGroup(
            DashedLine(
                np.array([x, last_bar.get_bottom()[1], 0]),
                np.array([x, range_arrow.get_top()[1], 0]),
            )
            for x in (last_bar.get_left()[0], last_bar.get_right()[0])
        )
        target_lines.set_stroke(WHITE, 3)
        self.play(
            UpdateFromAlphaFunc(highlight, lambda m, a: m.set_stroke(interpolate_color(YELLOW, RED, a))),
            ShowCreation(target_lines),
        )
        self.wait()

        # Try the endpoints of the red interval
        arrow_value = ValueTracker(get_shown_value())
        range_arrow.clear_updaters()
        range_arrow.add_updater(lambda m: m.move_to(
            np.array([n2p(arrow_value.get_value())[0], arrow_tip_y, 0]), DOWN
        ))
        number_rect = SurroundingRectangle(binary_number[1:-1], buff=0.05)
        number_rect.set_stroke(YELLOW, 3)
        self.play(arrow_value.animate.set_value(red_range[0]), FadeIn(number_rect))
        self.wait()

        endpoint_numbers = [
            get_aligned_binary_text("." + format(numer, f"0{n_bits - 1}b") + word_bits[-1])
            for numer in (short_numer, short_numer + 1)
        ]
        for number in endpoint_numbers:
            number[-1].set_opacity(0.2)

        for i, side in enumerate([1, 0, 1, 0, 1]):
            self.remove(binary_number)
            binary_number = endpoint_numbers[side]
            self.add(binary_number)
            arrow_value.set_value(red_range[side])
            self.wait(1 if i == 0 else 0.25)
        self.wait()
        self.play(FadeOut(number_rect))
        self.wait()

        # Bring back the last bit
        full_number = get_aligned_binary_text("." + word_bits)
        full_number[-1].set_opacity(0.2)
        self.remove(binary_number)
        binary_number = full_number
        self.add(binary_number)

        def update_yellow_highlight(mob, alpha):
            highlight_range[:] = [interpolate(a, b, alpha) for a, b in zip(red_range, old_range)]
            mob.set_stroke(interpolate_color(RED, YELLOW, alpha))

        full_brace = Brace(binary_number[1:], DOWN, buff=SMALL_BUFF)
        full_label = full_brace.get_text(f"{n_bits} bits", font_size=30)
        self.play(
            UpdateFromAlphaFunc(highlight, update_yellow_highlight),
            binary_number[-1].animate.set_opacity(1),
            ReplacementTransform(bits_brace, full_brace),
            FadeTransformPieces(bits_label, full_label),
            arrow_value.animate.set_value(int(word_bits, 2) / 2**n_bits),
            run_time=1.5,
        )
        bits_brace, bits_label = full_brace, full_label

        # Pin the trackers to the screen
        full_word = "mathematics"
        fixed_center = frame.get_center().copy()
        fixed_scale = FRAME_HEIGHT / frame.get_height()

        def fix_to_screen(mob):
            mob.shift(-fixed_center)
            mob.scale(fixed_scale, about_point=ORIGIN)
            mob.fix_in_frame()
            return mob

        bin_ref = binary_number.copy()
        fix_to_screen(binary_number)
        fix_to_screen(word_mob)
        fix_to_screen(VGroup(bits_brace, bits_label))

        # Show the avg bits per character
        def get_avg_bits_mobs(n_bits_used, text):
            avg_number = n_bits_used / len(text)
            avg_str = f"{avg_number:.2f}".rstrip("0").rstrip(".")
            relation = "=" if abs(avg_number - float(avg_str)) < 1e-9 else R"\approx"
            frac = Tex(
                Rf"\displaystyle\frac{{{n_bits_used} \text{{ bits}}}}{{|\text{{``{text}''}}|}}",
                font_size=32,
            )
            value = Tex(Rf"{relation} {avg_str} \text{{ bits/char}}", font_size=32)
            value.next_to(frac, DOWN, buff=0.25, aligned_edge=LEFT)
            num_end = len(str(n_bits_used)) + 4
            word_start = num_end + 4
            word_end = word_start + len(text)
            return frac, value, num_end, word_start, word_end

        avg_frac, avg_value, num_end, word_start, word_end = get_avg_bits_mobs(n_bits, word)
        avg_bits_per_char = VGroup(avg_frac, avg_value)
        fix_to_screen(avg_bits_per_char)
        avg_bits_per_char.align_to(word_mob, UP).to_edge(RIGHT, buff=1)
        copy = bits_label.copy()
        self.play(
            AnimationGroup(
                copy.animate(path_arc=PI * 0.3).match_width(avg_frac[:num_end]).move_to(avg_frac[:num_end]),
                GrowFromCenter(avg_frac[num_end]),
                AnimationGroup(
                    TransformFromCopy(word_mob, avg_frac[word_start:word_end], path_arc=PI * 0.3),
                    FadeIn(VGroup(avg_frac[num_end + 1:word_start], avg_frac[word_end:])),
                    lag_ratio=0.6
                ),
                Write(avg_value),
                lag_ratio=0.5
            )
        )
        self.add(avg_bits_per_char)
        self.remove(copy)
        self.wait(1)

        # Show the width of the target region for "math"
        if False:
            brace = Brace(target_lines, DOWN, buff=0.1)
            label = brace.get_tex(R"< 2^{-10}", font_size=30)
            self.play(
                AnimationGroup(
                    GrowFromEdge(brace, UP, run_time=1.4),
                    Write(label, run_time=1.4),
                    lag_ratio=0.2
                )
            )
            self.wait()

        self.play(FadeOut(VGroup(bits_brace, bits_label, avg_bits_per_char)))

        # Compare the size of the target region to the size of the yellow interval
        if False:
            target_region_brace = Brace(target_lines, DOWN, buff=0.1)
            self.play(GrowFromEdge(target_region_brace, UP))
            self.wait(1)
            yellow_interval_brace = Brace(highlight, DOWN).align_to(target_region_brace, UP).set_color(YELLOW)
            self.play(
                target_region_brace.animate.set_opacity(0.4),
                TransformFromCopy(target_region_brace, yellow_interval_brace, run_time=1.5)
            )
            self.wait(2)

        # Helpers for extending the word
        def get_world_binary(bit_str):
            text = get_binary_text("." + bit_str)
            text.match_x(bin_ref).align_to(bin_ref, DOWN)
            return text

        def get_screen_binary(bit_str, n_new=0):
            text = get_world_binary(bit_str)
            if n_new > 0:
                text[-n_new:].set_color(YELLOW)
            return fix_to_screen(text)

        def get_screen_word(text):
            mob = get_word_mob(text)
            mob.next_to(bin_ref, UP, buff=MED_SMALL_BUFF)
            mob.match_x(bin_ref)
            return fix_to_screen(mob)

        x_ref = {"bar": last_bar, "range": (word_low, word_high)}

        def value_to_x(value):
            bar = x_ref["bar"]
            ref_low, ref_high = x_ref["range"]
            x_low = bar.get_left()[0]
            x_high = bar.get_right()[0]
            return x_low + (value - ref_low) * (x_high - x_low) / (ref_high - ref_low)

        def n2p(value):
            return np.array([value_to_x(value), line_y, 0])

        arrow_top_y = range_arrow.get_top()[1]
        line_top = ValueTracker(arrow_top_y)
        line_bars = {"start": last_bar, "end": last_bar}
        line_alpha = ValueTracker(1)

        def get_line_params(bar):
            return np.array([bar.get_left()[0], bar.get_right()[0], bar.get_bottom()[1]])

        def update_target_lines(lines):
            x_left, x_right, y_bottom = interpolate(
                get_line_params(line_bars["start"]),
                get_line_params(line_bars["end"]),
                line_alpha.get_value(),
            )
            new_lines = VGroup(
                DashedLine(np.array([x, y_bottom, 0]), np.array([x, line_top.get_value(), 0]))
                for x in (x_left, x_right)
            )
            new_lines.set_stroke(WHITE, 3)
            lines.become(new_lines)

        target_lines.set_z_index(10)
        target_lines.add_updater(update_target_lines)
        self.add(line_alpha)

        def zoom_to_world_width(low, high, world_width, **kwargs):
            mid = (low + high) / 2
            span = (high - low) * diagram.full_width / world_width
            return diagram.renormalize_animation(
                mid - span / 2, mid + span / 2, point_func=n2p, run_time=1.5, **kwargs
            )

        def get_cell(bit_str):
            numer = int(bit_str, 2)
            denom = 2**len(bit_str)
            return [numer / denom, (numer + 1) / denom]

        def get_cell_update(start_range, end_range):
            def update(mob, alpha):
                highlight_range[:] = [interpolate(a, b, alpha) for a, b in zip(start_range, end_range)]
                mob.set_stroke(interpolate_color(RED, YELLOW, alpha))
            return update

        # Extend to the full word
        prefix = word
        word_range = (word_low, word_high)
        target_bar = last_bar
        shown_bits = word_bits
        view = (tuple(red_range), 0.7 * frame.get_width())
        new_chars = full_word[len(word):]
        for char_index, char in enumerate(new_chars):
            is_last = char_index == len(new_chars) - 1
            new_layer = diagram.make_layer(prefix, target_bar)
            diagram.align_layer_to_bar(new_layer, target_bar)
            diagram.layers.add(new_layer)
            index = diagram.char_alphabet.index(char)
            target_bar = new_layer.bars[index]
            prefix += char
            word_range = diagram.get_text_range(prefix)
            code = diagram.get_binary_code(*word_range)
            needs_bits = len(code) > len(shown_bits)

            camera_anims = []
            frame_width = frame.get_width()
            needed_bottom = new_layer.get_bottom()[1] - 0.75
            frame_bottom = frame.get_y() - frame.get_height() / 2
            if needed_bottom < frame_bottom:
                zoom = (arrow_top_y - needed_bottom) / (arrow_top_y - frame_bottom)
                frame_width *= zoom
                camera_anims.append(frame.animate.set_height(zoom * frame.get_height()).set_y(
                    arrow_top_y - zoom * (arrow_top_y - frame.get_y())
                ))

            new_layer.set_opacity(0)
            new_layer.highlight_state = index
            x_ref["bar"] = target_bar
            x_ref["range"] = word_range
            if not needs_bits and not is_last:
                view = (word_range, 0.6 * frame_width)
            layer_zoom = zoom_to_world_width(*view[0], view[1], center_text=prefix, center_on_text_bar=True)
            target_of = dict(zip(map(id, diagram.get_family()), diagram.target.get_family()))
            target_layer = target_of[id(new_layer)]
            target_layer.set_opacity(1)
            diagram.reset_layer_style(target_layer)
            target_layer.reposition_labels()
            target_layer.highlight(index, other_bar_opacity=0.35)
            diagram.update_bar_strokes(target_layer)

            line_bars["start"] = line_bars["end"]
            line_bars["end"] = target_bar
            line_alpha.set_value(0)
            new_word = get_screen_word(prefix)
            self.play(
                layer_zoom,
                *camera_anims,
                line_alpha.animate.set_value(1),
                *(ReplacementTransform(a, b) for a, b in zip(word_mob, new_word)),
                FadeIn(new_word[-1], shift=0.25 * DOWN),
                run_time=1.5,
            )
            line_bars["start"] = target_bar
            self.remove(*new_word)
            self.add(new_word)
            word_mob = new_word

            for n_shown in range(len(shown_bits) + 1, len(code) + 1):
                step_bits = code[:n_shown]
                self.play(
                    UpdateFromAlphaFunc(highlight, lambda m, a: m.set_stroke(interpolate_color(YELLOW, RED, a))),
                    run_time=0.5,
                )

                n_same = next(
                    (i for i, (a, b) in enumerate(zip(shown_bits, step_bits)) if a != b),
                    len(shown_bits),
                )
                old_number = binary_number
                new_number = get_screen_binary(step_bits, n_new=len(step_bits) - n_same)
                new_cell = get_cell(step_bits)
                self.play(
                    UpdateFromAlphaFunc(highlight, get_cell_update(list(highlight_range), new_cell)),
                    arrow_value.animate.set_value(new_cell[0]),
                    *(ReplacementTransform(a, b) for a, b in zip(old_number, new_number)),
                    FadeIn(new_number[len(old_number):]),
                    run_time=0.75,
                )
                self.remove(old_number, *new_number)
                binary_number = new_number
                self.add(binary_number)
                shown_bits = step_bits

            if needs_bits and not is_last:
                view = (word_range, 0.6 * frame.get_width())
                self.play(zoom_to_world_width(*view[0], view[1], center_text=prefix, center_on_text_bar=True))
            self.wait(0.5)

        new_number = get_screen_binary(shown_bits)
        self.remove(binary_number)
        binary_number = new_number
        self.add(binary_number)
        self.wait()

        # Show the number of bits for the full word
        total_bits = len(shown_bits)
        world_number = get_world_binary(shown_bits)
        bits_brace = Brace(world_number[1:], DOWN, buff=SMALL_BUFF)
        bits_label = bits_brace.get_text(f"{total_bits} bits", font_size=30)
        fix_to_screen(VGroup(bits_brace, bits_label))
        self.play(
            GrowFromCenter(bits_brace),
            FadeIn(bits_label, shift=0.25 * DOWN),
        )
        self.wait()

        # Show the avg bits per character for the full word
        full_frac, full_value, num_end, word_start, word_end = get_avg_bits_mobs(total_bits, full_word)
        full_avg = VGroup(full_frac, full_value)
        fix_to_screen(full_avg)
        full_avg.align_to(word_mob, UP).to_edge(RIGHT, buff=1)
        label_copy = bits_label.copy()
        self.play(
            AnimationGroup(
                label_copy.animate(path_arc=PI * 0.3).match_width(full_frac[:num_end]).move_to(full_frac[:num_end]),
                GrowFromCenter(full_frac[num_end]),
                AnimationGroup(
                    TransformFromCopy(word_mob, full_frac[word_start:word_end], path_arc=PI * 0.3),
                    FadeIn(VGroup(full_frac[num_end + 1:word_start], full_frac[word_end:])),
                    lag_ratio=0.6
                ),
                Write(full_value),
                lag_ratio=0.5
            )
        )
        self.add(full_avg)
        self.remove(label_copy)
        self.wait()

        # Show the width of the target region for "mathematics"
        brace = Brace(target_lines, DOWN)
        label = brace.get_tex(R"\approx 2^{-18}")
        self.play(
            AnimationGroup(
                self.camera.frame.animate(run_time=1).scale(1.035).shift(DOWN * 0.6),
                AnimationGroup(
                    GrowFromEdge(brace, UP, run_time=1.4),
                    Write(label, run_time=1.4),
                    lag_ratio=0.2
                ),
                lag_ratio=0.2
            )
        )
        self.wait()

        # Show the width of the highlighted region
        cell = get_cell(shown_bits)
        cell_mid = (cell[0] + cell[1]) / 2
        cell_span = (cell[1] - cell[0]) * diagram.full_width / (0.6 * frame.get_width())

        cell_ref = Line(LEFT, RIGHT).set_y(label.get_bottom()[1] - 0.1)
        cell_brace = Brace(cell_ref, DOWN)
        cell_label = cell_brace.get_tex(Rf"2^{{-{len(shown_bits)}}}")
        needed_bottom = cell_label.get_bottom()[1] - 0.4
        frame_bottom = frame.get_y() - frame.get_height() / 2
        frame_shift = max(frame_bottom - needed_bottom, 0)

        brace.add_updater(lambda m: m.become(Brace(target_lines, DOWN)))
        label.add_updater(lambda m: m.set_x(brace.get_x()))
        self.play(
            diagram.renormalize_animation(
                cell_mid - cell_span / 2,
                cell_mid + cell_span / 2,
                point_func=n2p,
                run_time=2.5,
                center_text=full_word,
                center_on_text_bar=True,
                fade_thin_strokes=True,
            ),
            line_top.animate.set_value(line_y),
            frame.animate.scale(1.05).shift(DOWN * 0.6),
            run_time=2.5,
        )
        brace.clear_updaters()
        label.clear_updaters()

        cell_ref.put_start_and_end_on(
            np.array([n2p(cell[0])[0], cell_ref.get_y(), 0]),
            np.array([n2p(cell[1])[0], cell_ref.get_y(), 0]),
        )
        cell_brace = Brace(cell_ref, DOWN)
        cell_label = cell_brace.get_tex(Rf"2^{{-{len(shown_bits)}}}")
        VGroup(cell_brace, cell_label).set_color(YELLOW)
        self.play(
            AnimationGroup(
                GrowFromEdge(cell_brace, UP, run_time=1.4),
                Write(cell_label, run_time=1.4),
                lag_ratio=0.2
            )
        )
        self.wait()

        # Show the all a's string
        n_rows = len(diagram.layers)
        n_bits_shown = len(shown_bits)
        n_letters = 60
        n_long_bits = 60
        letter_fade_width = 6
        line_width = diagram.full_width
        row_tops = [layer.get_top()[1] for layer in diagram.layers]
        alphabet = diagram.char_alphabet

        ref_bars = diagram.layers[0].bars
        ref_slope = ref_bars.get_width()
        view = dict(
            center=-ref_bars.get_left()[0] / ref_slope,
            log_width=math.log2(line_width / ref_slope),
        )

        def get_scale():
            return line_width / 2**view["log_width"]

        def value_to_x(value):
            return (value - view["center"]) * get_scale()

        def n2p(value):
            return np.array([value_to_x(value), line_y, 0])

        def set_view(start_center, start_log_width, new_center, new_log_width, focus, alpha):
            start_x = (focus - start_center) * line_width / 2**start_log_width
            end_x = (focus - new_center) * line_width / 2**new_log_width
            log_width = interpolate(start_log_width, new_log_width, alpha)
            x = interpolate(start_x, end_x, alpha)
            view["log_width"] = log_width
            view["center"] = focus - x * 2**log_width / line_width

        layer_cache = dict()

        def get_layer(prefix):
            if prefix not in layer_cache:
                layer = StackedProbDistribution(
                    diagram.get_distribution(prefix),
                    labels=diagram.char_labels_template.copy(),
                    width=line_width,
                    label_height_ratio=diagram.label_to_bar_height_ratio,
                )
                bars = layer.bars
                cdf = np.cumsum(np.array(layer.distribution, dtype=float))
                cdf /= cdf[-1]
                layer.edges = list(zip([0.0, *cdf[:-1]], [*cdf[:-1], 1.0]))
                layer.default_fills = [(bar.get_fill_color(), bar.get_fill_opacity()) for bar in bars]
                layer.path_index = None
                top = layer.get_top()[1]
                widest = max(bars, key=lambda bar: bar.get_width())
                unit_points = widest.get_points().astype(float)
                unit_points[:, 0] = (unit_points[:, 0] - widest.get_left()[0]) / widest.get_width()
                unit_points[:, 1] -= top
                layer.bar_unit_points = unit_points
                layer.label_points = [
                    [sm.get_points().astype(float) - np.array([label.get_x(), top, 0]) for sm in label.get_family()]
                    for label in layer.labels
                ]
                layer.label_widths = [label.get_width() for label in layer.labels]
                layer_cache[prefix] = layer
            return layer_cache[prefix]

        def decode(value, n_chars):
            ranges = [(0.0, 1.0)]
            indices = []
            prefix = ""
            for _ in range(n_chars):
                edges = get_layer(prefix).edges
                low, high = ranges[-1]
                alpha = (value - low) / (high - low)
                index = next((i for i, (a, b) in enumerate(edges) if alpha < b), len(edges) - 1)
                a, b = edges[index]
                ranges.append((low + (high - low) * a, low + (high - low) * b))
                indices.append(index)
                prefix += alphabet[index]
            return prefix, ranges, indices

        def style_layer(layer, index):
            if layer.path_index == index:
                return
            for bar, (color, opacity) in zip(layer.bars, layer.default_fills):
                bar.set_fill(color, opacity)
            layer.highlight(index, other_bar_opacity=0.35)
            layer.path_index = index

        def place_layer(layer, left, right, top, path_index, path_x):
            x_min = frame.get_left()[0] - 1
            x_max = frame.get_right()[0] + 1
            unit_points = layer.bar_unit_points
            for j, (bar, label, (a, b)) in enumerate(zip(layer.bars, layer.labels, layer.edges)):
                bar_left = left + (right - left) * a
                bar_right = left + (right - left) * b
                l = clip(bar_left, x_min, x_max)
                r = clip(bar_right, x_min, x_max)
                points = unit_points.copy()
                points[:, 0] = l + (r - l) * unit_points[:, 0]
                points[:, 1] += top
                bar.set_points(points)
                if "gradient_start" in bar.uniforms:
                    bar.uniforms["gradient_start"] = np.array([left, top, 0])
                    bar.uniforms["gradient_end"] = np.array([max(right, left + 1e-6), top, 0])
                sliver_alpha = clip((bar_right - bar_left) / 0.05, 0, 1)
                bar.set_stroke(
                    interpolate_color(bar.get_fill_color(), WHITE, sliver_alpha),
                    opacity=interpolate(bar.get_fill_opacity(), 1, sliver_alpha),
                )
                x = (bar_left + bar_right) / 2
                if j == path_index:
                    visible_left = max(bar_left, frame.get_left()[0])
                    visible_right = min(bar_right, frame.get_right()[0])
                    if bar_left <= path_x <= bar_right and visible_left <= path_x <= visible_right:
                        x = path_x
                    elif visible_left < visible_right:
                        x = (visible_left + visible_right) / 2
                    half_label = layer.label_widths[j] / 2 + 0.15
                    if visible_right - visible_left > 2 * half_label:
                        x = clip(x, visible_left + half_label, visible_right - half_label)
                offset = np.array([clip(x, x_min - 1, x_max + 1), top, 0])
                for sm, base_points in zip(label.get_family(), layer.label_points[j]):
                    if len(base_points) > 0:
                        sm.set_points(base_points + offset)
                fits = layer.label_widths[j] < 0.8 * (bar_right - bar_left)
                label.set_fill(opacity=float(fits) * (1 if j == path_index else 0.35))

        word_layers = VGroup()

        def update_word_layers(group):
            prefix, ranges, indices = decode(arrow_value.get_value(), n_rows)
            layers = [get_layer(prefix[:i]) for i in range(n_rows)]
            if list(group.submobjects) != layers:
                group.set_submobjects(layers)
            path_x = (value_to_x(ranges[-1][0]) + value_to_x(ranges[-1][1])) / 2
            for i, layer in enumerate(layers):
                style_layer(layer, indices[i])
                place_layer(layer, value_to_x(ranges[i][0]), value_to_x(ranges[i][1]), row_tops[i], indices[i], path_x)
            keep = {layer for layer in layers}
            for key in list(layer_cache):
                if len(key) > 4 and layer_cache[key] not in keep:
                    del layer_cache[key]

        def get_n_significant(value, max_bits=40):
            low, high = decode(value, n_rows)[1][-1]
            low -= 1e-9 * (high - low)
            n_bits = 0
            while math.floor(value * 2**n_bits) / 2**n_bits < low and n_bits < max_bits:
                n_bits += 1
            return n_bits

        def update_highlight(line):
            value = arrow_value.get_value()
            n_bits = get_n_significant(value)
            low = math.floor(value * 2**n_bits) / 2**n_bits
            highlight_range[:] = [low, low + 2.0**-n_bits]
            put_on_value_range(line, *highlight_range)

        def decode_word(value, n_chars):
            low = Fraction(0)
            width = Fraction(1)
            value = Fraction(value)
            result = ""
            for _ in range(n_chars):
                cdf = np.cumsum(diagram.get_distribution(result))
                cdf /= cdf[-1]
                alpha = float((value - low) / width)
                index = int(min(np.searchsorted(cdf, alpha, side="right"), len(cdf) - 1))
                start = Fraction(cdf[index - 1]) if index > 0 else Fraction(0)
                low += width * start
                width *= Fraction(cdf[index]) - start
                result += alphabet[index]
            return result

        extend_tracker = ValueTracker(0)
        align_tracker = ValueTracker(0)
        long_fade = ValueTracker(0)
        word_center_x = word_mob.get_x()
        word_y = word_mob.get_y()
        bits_center_x = binary_number[:n_bits_shown + 1].get_x()
        bits_y = binary_number.get_y()
        screen_left = -FRAME_WIDTH / 2 + 0.3

        def get_extension_opacity(index, n_fixed, n_total):
            if index < n_fixed:
                return 1
            progress = extend_tracker.get_value() * (n_total - n_fixed + letter_fade_width)
            return clip((progress - (index - n_fixed)) / letter_fade_width, 0, 1)

        def align_long_mob(mob, n_fixed, center_x, y):
            mob.set_y(y)
            centered_shift = center_x - mob[:n_fixed].get_x()
            left_shift = screen_left - mob[0].get_left()[0]
            mob.shift(interpolate(centered_shift, left_shift, align_tracker.get_value()) * RIGHT)

        def get_long_word():
            mob = Text("|" + decode_word(arrow_value.get_value(), n_letters) + "|", font="Consolas")
            mob.set_height(0.5)
            mob.remove(mob[0], mob[-1])
            align_long_mob(mob, len(full_word), word_center_x, word_y)
            for index, glyph in enumerate(mob):
                glyph.set_opacity(long_fade.get_value() * get_extension_opacity(index, len(full_word), len(mob)))
            return mob.fix_in_frame()

        def get_long_bits():
            value = arrow_value.get_value()
            bits = diagram.get_binary_digits(value, n_long_bits)
            mob = get_screen_binary(bits)
            align_long_mob(mob, n_bits_shown + 1, bits_center_x, bits_y)
            n_significant = get_n_significant(value)
            for index, glyph in enumerate(mob):
                glyph.set_color(WHITE if index <= n_significant else GREY_D)
                glyph.set_opacity(get_extension_opacity(index, n_bits_shown + 1, len(mob)))
            return mob

        long_word = get_long_word()
        long_word.add_updater(lambda m: m.become(get_long_word()))
        long_bits = get_long_bits()
        long_bits.add_updater(lambda m: m.become(get_long_bits()))

        dots_opacity = ValueTracker(0)
        dots = Tex(R"\vdots", font_size=60)

        def update_dots(mob):
            low, high = decode(arrow_value.get_value(), n_rows)[1][-1]
            left = max(value_to_x(low), frame.get_left()[0])
            right = min(value_to_x(high), frame.get_right()[0])
            x = (left + right) / 2 if left < right else n2p(arrow_value.get_value())[0]
            mob.move_to(np.array([x, row_tops[-1] - 0.75, 0]), UP)
            mob.set_fill(opacity=dots_opacity.get_value())

        dots.add_updater(update_dots)
        dots.update()

        # Swap in the zoomable diagram
        old_mobs = {id(mob): mob for mob in diagram.get_family()}
        for layer in diagram.layer_by_prefix.values():
            for part in [layer, *getattr(layer, "stashed_submobjects", [])]:
                for mob in part.get_family():
                    old_mobs[id(mob)] = mob
        self.remove(*old_mobs.values())
        word_layers.add_updater(update_word_layers)
        word_layers.update()
        self.remove(binary_number)
        highlight.clear_updaters()
        highlight.add_updater(update_highlight)
        target_lines.clear_updaters()
        self.add(word_layers, long_bits, long_word, dots)
        number_line_mobs = [binary_line, ruler, ruler.labels, highlight, range_arrow]
        for mob in number_line_mobs:
            mob.resume_updating()
        self.add(*number_line_mobs)
        self.play(
            FadeOut(VGroup(brace, label, cell_brace, cell_label, full_avg, bits_brace, bits_label, target_lines)),
            FadeOut(word_mob),
            long_fade.animate.set_value(1),
            run_time=1.5,
        )

        # Zoom out, then in on the all a's string
        start_value = arrow_value.get_value()
        start_center = view["center"]
        start_log_width = view["log_width"]
        zero_low, zero_high = decode(0, n_rows)[1][-1]
        final_center = (zero_low + zero_high) / 2
        final_log_width = math.log2(zero_high - zero_low)
        out_scale = 0.85 * frame.get_width()
        out_log_width = math.log2(line_width / out_scale)
        out_center = 0.5 - frame.get_x() / out_scale
        zoom_out_time = 3
        zoom_in_time = 6.2
        zoom_in_start = zoom_out_time
        total_time = zoom_in_start + zoom_in_time

        def update_slide(mob, alpha):
            t = alpha * total_time
            if t < zoom_in_start:
                set_view(start_center, start_log_width, out_center, out_log_width, start_value, smooth(min(t / zoom_out_time, 1)))
                zoom_factor = 1
            else:
                x = clip((t - zoom_in_start) / zoom_in_time, 0, 1)
                set_view(out_center, out_log_width, final_center, final_log_width, 0, 3 * x**4 - 2 * x**6)
                zoom_factor = 2**(view["log_width"] - out_log_width)
            x = clip(t / total_time, 0, 1)
            slide_alpha = 3 * x**4 - 2 * x**6
            arrow_value.set_value(start_value * (1 - slide_alpha) * zoom_factor)

        frame_bottom = frame.get_y() - frame.get_height() / 2
        needed_bottom = row_tops[-1] - 1.6
        self.play(
            UpdateFromAlphaFunc(Mobject(), update_slide, rate_func=linear, run_time=total_time),
            frame.animate(run_time=zoom_out_time).shift(min(needed_bottom - frame_bottom, 0) * UP),
            align_tracker.animate(time_span=(0, 1.5)).set_value(1),
            extend_tracker.animate(time_span=(0.5, 2.5), rate_func=linear).set_value(1),
            dots_opacity.animate(time_span=(1, 2)).set_value(1),
        )
        arrow_value.set_value(0)
        self.wait(2)


class GeneralizeBitCount(InteractiveScene):
    word = "info"

    def construct(self):
        # Measure the target word
        frame = self.frame
        word = self.word
        line_width = 12

        char_labels_template = Text(CHAR_ALPHABET)
        layer_cache = dict()

        def get_layer(prefix):
            if prefix not in layer_cache:
                layer = StackedProbDistribution(
                    cached_next_char_distribution(" " + prefix).copy(),
                    labels=char_labels_template.copy(),
                    width=line_width,
                    label_height_ratio=0.5,
                )
                bars = layer.bars
                cdf = np.cumsum(np.array(layer.distribution, dtype=float))
                cdf /= cdf[-1]
                layer.edges = list(zip([0.0, *cdf[:-1]], [*cdf[:-1], 1.0]))
                layer.default_fills = [(bar.get_fill_color(), bar.get_fill_opacity()) for bar in bars]
                layer.default_stroke_opacities = [bar.get_stroke_opacity() for bar in bars]
                layer.path_index = None
                top = layer.get_top()[1]
                widest = max(bars, key=lambda bar: bar.get_width())
                unit_points = widest.get_points().astype(float)
                unit_points[:, 0] = (unit_points[:, 0] - widest.get_left()[0]) / widest.get_width()
                unit_points[:, 1] -= top
                layer.bar_unit_points = unit_points
                layer.label_points = [
                    [
                        sm.get_points().astype(float) - np.array([label.get_x(), top, 0])
                        for sm in label.get_family()
                    ]
                    for label in layer.labels
                ]
                layer.label_widths = [label.get_width() for label in layer.labels]
                layer_cache[prefix] = layer
            return layer_cache[prefix]

        def decode(value, n_chars):
            ranges = [(0.0, 1.0)]
            indices = []
            prefix = ""
            for _ in range(n_chars):
                edges = get_layer(prefix).edges
                low, high = ranges[-1]
                alpha = (value - low) / (high - low)
                index = next((i for i, (a, b) in enumerate(edges) if alpha < b), len(edges) - 1)
                a, b = edges[index]
                ranges.append((low + (high - low) * a, low + (high - low) * b))
                indices.append(index)
                prefix += CHAR_ALPHABET[index]
            return prefix, ranges, indices

        word_ranges = [(0.0, 1.0)]
        for i, char in enumerate(word):
            a, b = get_layer(word[:i]).edges[CHAR_ALPHABET.index(char)]
            range_low, range_high = word_ranges[-1]
            word_ranges.append((range_low + (range_high - range_low) * a, range_low + (range_high - range_low) * b))
        word_low, word_high = word_ranges[-1]

        # Choose target positions based on the word
        p = word_high - word_low
        final_level = math.ceil(-math.log2(p) - 1e-9)
        hit_level = final_level - 2
        intro_level = min(2, hit_level)
        k_label_level = min(3, hit_level)
        region_level = min(k_label_level + 4, hit_level)
        word_center = (word_low + word_high) / 2

        hit_denom = 2**hit_level
        hit_numer = round(word_center * hit_denom)
        if hit_numer % 2 == 0:
            hit_numer += 1 if word_center * hit_denom > hit_numer else -1
        hit_value = hit_numer / hit_denom

        if len(ArithmeticCodingDiagram.get_binary_code(word_low, word_high)) == final_level:
            slid_low = word_low
        else:
            slid_spacing = 2.0**-(final_level - 1)
            slid_low = math.floor(word_center / slid_spacing) * slid_spacing + (slid_spacing - p) / 2

        # Set up the number line
        view_center = ValueTracker(0.5)
        view_log_width = ValueTracker(0)
        k_tracker = ValueTracker(0)
        label_k_tracker = ValueTracker(0)
        target_low = ValueTracker(hit_value - 0.35 * p)
        p_tracker = ValueTracker(p)
        p_label_shift = ValueTracker(0)
        line_y_tracker = ValueTracker(0)
        ruler_alpha = ValueTracker(0)

        def get_line_y():
            return line_y_tracker.get_value()

        def get_scale():
            return line_width / 2**view_log_width.get_value()

        def value_to_x(value):
            return (value - view_center.get_value()) * get_scale()

        def n2p(value, y=None):
            return np.array([value_to_x(value), get_line_y() if y is None else y, 0])

        modes = {"bits": "code", "diagram": "word"}

        def get_target_bounds():
            if modes["bits"] == "value":
                return decode(get_arrow_value(), len(word))[1][-1]
            low = target_low.get_value() - (p_tracker.get_value() - p) / 2
            return low, low + p_tracker.get_value()

        word_bits = ArithmeticCodingDiagram.get_binary_code(word_low, word_high)
        value_tracker = ValueTracker(0)

        n_shown_bits = max(final_level, len(word_bits))

        def get_code_bits():
            if modes["bits"] == "value":
                return ArithmeticCodingDiagram.get_binary_digits(value_tracker.get_value(), n_shown_bits)
            return ArithmeticCodingDiagram.get_binary_code(*get_target_bounds())

        def get_shown_bits():
            return get_code_bits().ljust(n_shown_bits, "0")

        def get_arrow_value():
            bits = get_shown_bits()
            return int(bits, 2) / 2**len(bits)

        def set_view(start_center, start_log_width, new_center, new_log_width, focus, alpha):
            start_x = (focus - start_center) * line_width / 2**start_log_width
            end_x = (focus - new_center) * line_width / 2**new_log_width
            log_width = interpolate(start_log_width, new_log_width, alpha)
            x = interpolate(start_x, end_x, alpha)
            view_log_width.set_value(log_width)
            view_center.set_value(focus - x * 2**log_width / line_width)

        def get_view_anim(new_center, new_log_width, focus, **kwargs):
            start_center = view_center.get_value()
            start_log_width = view_log_width.get_value()

            def update_view(mob, alpha):
                set_view(start_center, start_log_width, new_center, new_log_width, focus, alpha)

            return UpdateFromAlphaFunc(view_center, update_view, **kwargs)

        number_line = Line(LEFT, RIGHT).set_stroke(GREY_B, 2)

        def update_number_line(line):
            left = max(value_to_x(0), frame.get_left()[0] - 1)
            right = min(value_to_x(1), frame.get_right()[0] + 1)
            line.put_start_and_end_on(np.array([left, get_line_y(), 0]), np.array([right, get_line_y(), 0]))

        number_line.add_updater(update_number_line)
        number_line.update()

        glyph_template = Text("0.1", font="Consolas", font_size=20)
        glyph_advance = (glyph_template[2].get_x() - glyph_template[0].get_x()) / 2
        glyph_height = glyph_template[0].get_height()
        glyph_origin = glyph_template[0].get_center()
        glyphs = {
            char: (glyph, glyph.get_center() - glyph_origin - i * glyph_advance * RIGHT)
            for i, (char, glyph) in enumerate(zip("0.1", glyph_template))
        }
        tick_label_cache = dict()
        tick_label_fade = ValueTracker(0)
        tick_label_boost = ValueTracker(0)
        other_label_fade = ValueTracker(1)
        tick_labels = VGroup()

        def get_tick_label(string):
            if string not in tick_label_cache:
                label = VGroup()
                for i, char in enumerate(string):
                    glyph, offset = glyphs[char]
                    label.add(glyph.copy().move_to(offset + (i - (len(string) - 1) / 2) * glyph_advance * RIGHT))
                label.anchor = np.zeros(3)
                label.last_opacity = None
                tick_label_cache[string] = label
            return tick_label_cache[string]

        def get_tick_string(numer, level):
            if level == 0:
                return str(numer)
            return "." + bin(numer)[2:].zfill(level)

        def get_ticks(ref_spacing=0.35, max_height=0.45, height_ratio=0.7, ruler_depth=5, n_ticks=400, margin=0.5):
            ticks = VGroup(Line(ORIGIN, UP) for _ in range(n_ticks))
            ticks.set_stroke(GREY_B, 2)
            ticks.set_z_index(1)
            ticks.last_key = None
            ticks.n_used = len(ticks)

            def update_ticks(ticks):
                key = (
                    view_center.get_value(), view_log_width.get_value(), k_tracker.get_value(),
                    frame.get_width(), get_line_y(), ruler_alpha.get_value(), tick_label_fade.get_value(),
                    tick_label_boost.get_value(), other_label_fade.get_value(), label_k_tracker.get_value(),
                )
                if key == ticks.last_key:
                    return
                ticks.last_key = key
                scale = get_scale()
                frame_width = frame.get_width()
                line_y = get_line_y()
                v_left = view_center.get_value() + (frame.get_left()[0] - margin) / scale
                v_right = view_center.get_value() + (frame.get_right()[0] + margin) / scale
                k_value = k_tracker.get_value()
                alpha = ruler_alpha.get_value()
                label_fade = tick_label_fade.get_value()
                label_boost = tick_label_boost.get_value()
                label_y = line_y - 0.3 - glyph_height / 2
                shown_labels = []
                n_used = 0
                for level in range(64):
                    depth = math.log2(ref_spacing * frame_width / (scale * 2.0**-level))
                    bit_opacity = clip(k_value - level + 1, 0, 1)
                    ruler_opacity = clip(ruler_depth - depth, 0, 1)
                    if bit_opacity <= 0 and (alpha <= 0 or ruler_opacity <= 0):
                        break
                    opacity = interpolate(bit_opacity, ruler_opacity, alpha)
                    if opacity <= 0:
                        continue
                    height = max_height * height_ratio**clip(depth, 0, 6)
                    stroke_width = interpolate(1, 2.5, height / max_height)
                    level_label_fade = interpolate(clip(label_k_tracker.get_value() - level + 1, 0, 1), 1, alpha)
                    denom = 2**level
                    for i in range(max(math.ceil(v_left * denom), 0), min(math.floor(v_right * denom), denom) + 1):
                        if (level > 0 and i % 2 == 0) or n_used >= len(ticks):
                            continue
                        x = value_to_x(i / denom)
                        tick = ticks[n_used]
                        tick.put_start_and_end_on(
                            np.array([x, line_y - height / 2, 0]),
                            np.array([x, line_y + height / 2, 0]),
                        )
                        tick.set_stroke(width=stroke_width, opacity=opacity)
                        n_used += 1
                        string = get_tick_string(i, level)
                        label_width = len(string) * glyph_advance
                        fit = clip((scale * 2.0**-level / label_width - 1.2) / 0.5, 0, 1)
                        label_opacity = min(opacity * fit * interpolate(1, 20, label_boost), 1) * label_fade * level_label_fade
                        if string != "0":
                            label_opacity *= other_label_fade.get_value()
                        if label_opacity <= 0:
                            continue
                        label = get_tick_label(string)
                        position = np.array([x, label_y, 0])
                        label.shift(position - label.anchor)
                        label.anchor = position
                        if label.last_opacity != label_opacity:
                            label.set_fill(opacity=label_opacity)
                            label.last_opacity = label_opacity
                        shown_labels.append(label)
                for tick in ticks[n_used:ticks.n_used]:
                    tick.set_stroke(opacity=0)
                ticks.n_used = n_used
                if tick_labels.submobjects != shown_labels:
                    tick_labels.set_submobjects(shown_labels)

            ticks.add_updater(update_ticks)
            ticks.update()
            return ticks

        ticks = get_ticks()
        self.add(tick_labels)

        # Create number line
        self.play(
            FadeIn(number_line),
            FadeIn(ticks),
            tick_label_fade.animate.set_value(1),
        )
        self.wait()

        # Set up goal posts and bit count
        goalpost_bottom = ValueTracker(-0.75)
        goalpost_top = ValueTracker(1.5)

        def get_goalpost(bottom, top):
            return DashedLine(np.array([0, bottom, 0]), np.array([0, top, 0])).set_stroke(WHITE, 3)

        goalpost_color = ValueTracker(0)
        target_fade = ValueTracker(0)
        goalposts = VGroup(get_goalpost(-0.75, 1.5) for _ in range(2))
        goalposts.set_z_index(2)
        goalposts.style_key = None

        def update_goalposts(group):
            ends = (goalpost_bottom.get_value(), get_line_y() + goalpost_top.get_value())
            style_key = (ends, goalpost_color.get_value(), target_fade.get_value())
            if style_key != group.style_key:
                for post in group:
                    post.become(get_goalpost(*ends))
                    post.set_stroke(interpolate_color(WHITE, GREEN, style_key[1]), opacity=style_key[2])
                group.style_key = style_key
            for post, value in zip(group, get_target_bounds()):
                post.set_x(value_to_x(value))

        goalposts.add_updater(update_goalposts)
        goalposts.update()

        def update_brace(group, low, high, direction, buff, y=None, grow=1, label_shift=0, opacity=1):
            if not hasattr(group, "label_template"):
                group.label_template = group[1].copy()
            y = get_line_y() if y is None else y
            ends = (value_to_x(low), value_to_x(high))
            state = (grow, label_shift, y, opacity)
            last_ends = getattr(group, "last_ends", None)
            last_state = getattr(group, "last_state", (1, 0, y, 1))
            if last_ends == ends and last_state == state:
                return
            same_width = last_ends is not None and np.isclose(ends[1] - ends[0], last_ends[1] - last_ends[0])
            if same_width and state == last_state and grow == 1:
                group.shift((ends[0] - last_ends[0]) * RIGHT)
            else:
                group[0].become(Brace(Line(n2p(low, y), n2p(high, y)), direction, buff=buff))
                group[1].become(group.label_template)
                group[1].next_to(group[0], direction, SMALL_BUFF)
                group[1].shift(label_shift * RIGHT)
                if opacity < 1:
                    group.set_opacity(opacity)
                if grow < 1:
                    group.scale(max(grow, 1e-3), about_edge=-direction)
            group.last_ends = ends
            group.last_state = state

        p_brace = VGroup(VMobject(), Tex("p", font_size=36))
        p_brace_fade = ValueTracker(1)
        p_label_fade = ValueTracker(0)

        def update_p_brace(group):
            opacity = target_fade.get_value() * p_brace_fade.get_value()
            update_brace(
                group, *get_target_bounds(), DOWN, 0.1,
                y=goalpost_bottom.get_value(),
                label_shift=p_label_shift.get_value(),
                opacity=opacity,
            )
            group[1].set_opacity(opacity * p_label_fade.get_value())

        k_label = Tex("k = 0", font_size=60)
        k_number = k_label.make_number_changeable("0")
        k_label.to_edge(UP, buff=1)

        width_low = ValueTracker(0)
        width_high = ValueTracker(1)
        width_brace = VGroup(VMobject(), Tex(R"2^{-k}", font_size=36))
        width_brace[1].set_backstroke(BLACK, 3)
        width_brace[1].set_opacity(0)
        width_grow = ValueTracker(0)
        width_fade = ValueTracker(1)

        def update_width_brace(group):
            update_brace(
                group, width_low.get_value(), width_high.get_value(), UP, 0.3,
                grow=width_grow.get_value(), opacity=width_fade.get_value(),
            )

        width_brace.add_updater(update_width_brace)

        def get_closest_interval(level, low, high):
            spacing = 2.0**-level
            candidates = range(max(math.floor(low / spacing) - 1, 0), min(math.ceil(high / spacing) + 1, 2**level - 1) + 1)
            j = min(candidates, key=lambda j: (max(low - j * spacing, j * spacing - high, 0), j))
            return j * spacing, (j + 1) * spacing

        def get_step_anims(k):
            log_width = min(0, math.log2(4 * 2.0**-k))
            low, high = get_target_bounds()
            focus = (low + high) / 2
            center = focus + (0.5 - focus) * 4**log_width
            return [
                k_tracker.animate.set_value(k),
                get_view_anim(center, log_width, focus),
                label_k_tracker.animate.set_value(k),
            ]

        def get_brace_anims(k):
            new_low, new_high = get_closest_interval(k, *get_target_bounds())
            return [width_low.animate.set_value(new_low), width_high.animate.set_value(new_high)]

        # Add bits until a tick lands in the target
        label_mix = ValueTracker(0)
        width_labels = VGroup(
            Tex(Rf"\frac{{1}}{{{2**intro_level}}}", font_size=36),
            Tex(Rf"\frac{{1}}{{{2**k_label_level}}}", font_size=36),
            Tex(R"2^{-k}", font_size=36),
        )
        width_labels.set_backstroke(BLACK, 3)

        def update_width_labels(group):
            for index, label in enumerate(group):
                label.next_to(width_brace[0], UP, SMALL_BUFF)
                weight = clip(1 - abs(label_mix.get_value() - index), 0, 1)
                label.set_opacity(weight * width_grow.get_value())

        width_labels.add_updater(update_width_labels)

        for k in range(1, hit_level + 1):
            k_number.set_value(k)
            anims = get_step_anims(k)
            if k > intro_level:
                label_anims = [label_mix.animate.set_value(1)] if k == k_label_level else []
                self.play(*anims, *get_brace_anims(k), *label_anims, run_time=2.5 if k <= 4 else 1.2 if k == 5 else 0.65)
                self.wait(0.5)
            else:
                self.play(
                    anims[1],
                    k_tracker.animate(time_span=(0, 1)).set_value(k),
                    label_k_tracker.animate(time_span=(0, 1)).set_value(k),
                    run_time=2,
                )

            if k == intro_level:
                width_low.set_value(get_closest_interval(k, *get_target_bounds())[0])
                width_high.set_value(get_closest_interval(k, *get_target_bounds())[1])
                width_brace.update()
                width_labels.update()
                self.add(width_brace, width_labels)
                self.play(width_grow.animate.set_value(1), run_time=1)
                self.wait()

            if k == k_label_level:
                k_label.set_opacity(0)
                self.add(k_label)
                self.play(
                    k_label.animate.set_opacity(1),
                    label_mix.animate.set_value(2),
                    run_time=1.5,
                )
                width_brace.label_template = width_labels[2].copy().set_opacity(1)
                width_brace.last_ends = None
                width_brace.update()
                width_labels.clear_updaters()
                self.remove(width_labels)
                self.wait()

            if k == region_level:
                target_center = target_low.get_value() + p / 2
                start_p = min(0.3 * 2**view_log_width.get_value(), 1.8 * min(target_center, 1 - target_center))

                def shrink_target(mob, alpha):
                    p_tracker.set_value(start_p * (p / start_p)**alpha)

                p_tracker.set_value(start_p)
                p_brace.add_updater(update_p_brace)
                p_brace.update()
                goalposts.update()
                self.add(goalposts, p_brace)
                self.play(
                    UpdateFromAlphaFunc(p_tracker, shrink_target, run_time=3),
                    target_fade.animate(time_span=(0, 1.5)).set_value(1),
                    p_label_fade.animate.set_value(1)
                )
                p_tracker.set_value(p)
                self.wait()

        # Slide the target so no tick lands inside
        self.play(target_low.animate.set_value(slid_low), run_time=1.5)

        # Keep adding bits until the spacing is at most p
        k = hit_level
        while 2.0**-k > p:
            k += 1
            k_number.set_value(k)
            self.play(*get_step_anims(k), *get_brace_anims(k), run_time=1)

        # Highlight the tick inside the range
        highlight_level = k
        tick_highlight_fade = ValueTracker(0)
        tick_highlights = VGroup(Line(ORIGIN, UP) for _ in range(3))
        tick_highlights.set_stroke(YELLOW, 4)
        tick_highlights.set_z_index(2)

        def update_tick_highlights(group):
            low, high = get_target_bounds()
            denom = 2**highlight_level
            scale = get_scale()
            numers = list(range(math.ceil(low * denom), math.floor(high * denom) + 1))
            for i, line in enumerate(group):
                if i >= len(numers):
                    line.set_stroke(opacity=0)
                    continue
                numer, level = numers[i], highlight_level
                while level > 0 and numer % 2 == 0:
                    numer //= 2
                    level -= 1
                depth = math.log2(0.35 * frame.get_width() / (scale * 2.0**-level))
                height = 0.45 * 0.7**clip(depth, 0, 6)
                x = value_to_x(numers[i] / denom)
                line.put_start_and_end_on(
                    np.array([x, get_line_y() - height / 2, 0]),
                    np.array([x, get_line_y() + height / 2, 0]),
                )
                line.set_stroke(opacity=tick_highlight_fade.get_value())

        tick_highlights.add_updater(update_tick_highlights)
        tick_highlights.update()
        self.add(tick_highlights)

        original_low = target_low.get_value()
        spacing = 2.0**-highlight_level
        view_left = view_center.get_value() - 2**view_log_width.get_value() / 2
        view_right = view_center.get_value() + 2**view_log_width.get_value() / 2
        right_shift = min(1.5 * spacing, view_right - 0.25 * spacing - (original_low + p))
        left_shift = min(1.5 * spacing, original_low - view_left - 0.25 * spacing)
        self.play(
            target_low.animate(run_time=1.5).set_value(original_low + right_shift),
            tick_highlight_fade.animate(run_time=0.5).set_value(1)
        )
        self.play(target_low.animate.set_value(original_low - left_shift), run_time=1.5)
        self.play(target_low.animate.set_value(original_low), run_time=1.5)
        self.play(tick_highlight_fade.animate.set_value(0))
        self.remove(tick_highlights)
        self.wait()

        bound = Tex(R"2^{-k} \le p", font_size=48).to_edge(UP, buff=-0.5)
        bound.shift(0.5 * UP)
        frame_shift = 1.5 * UP
        k_label_x = k_label.get_x()
        k_corner = frame.get_corner(UR) + frame_shift + np.array([-0.5, -0.4, 0])

        # Show the inequality
        self.play(
            k_label.animate(run_time=1.3).scale(0.6).move_to(k_corner, UR),
            self.camera.frame.animate(run_time=1.3).shift(frame_shift),
            AnimationGroup(
                TransformMatchingShapes(width_brace[1].copy(), bound["2^{-k}"], path_arc=-PI * 0.3),
                Write(bound[R"\le"]),
                TransformMatchingShapes(p_brace[1].copy(), bound["p"], path_arc=PI * 0.3),
                lag_ratio=0.4,
                run_time=2
            )
        )

        # Rearrange over several lines
        rearranged = VGroup(
            Tex(R"2^{-k} \le p", font_size=48),
            Tex(R"\log_2(2^{-k}) \le \log_2(p)", font_size=48),
            Tex(R"-k \le \log_2(p)", font_size=48),
            Tex(R"k \ge -\log_2(p)", font_size=48),
        )
        rearranged.arrange(DOWN, buff=0.25)
        relations = [line[R"\le"] for line in rearranged[:3]] + [rearranged[3][R"\ge"]]
        for line, relation in zip(rearranged, relations):
            line.shift((relations[0].get_x() - relation.get_x()) * RIGHT)
        rearranged.shift(bound[R"\le"].get_center() - relations[0].get_center())
        self.remove(bound)
        self.add(rearranged[0])
        line0, line1, line2, line3 = rearranged

        def get_rest(line, *parts):
            used = {id(sm) for part in parts for sm in part.get_family()}
            return VGroup(*(sm for sm in line.family_members_with_points() if id(sm) not in used))

        matched = [line1["2^{-k}"], line1[R"\le"], line1["p"]]
        rest = get_rest(line1, *matched)
        self.play(
            TransformFromCopy(line0["2^{-k}"], matched[0]),
            TransformFromCopy(line0[R"\le"], matched[1]),
            TransformFromCopy(line0["p"], matched[2]),
            FadeIn(rest, time_span=(0.6, 1.5)),
            run_time=1.5,
        )
        self.remove(*matched, rest)
        self.add(line1)
        self.wait()

        matched = [line1["-k"], line1[R"\le"], line1[R"\log_2(p)"]]
        targets = [line2["-k"], line2[R"\le"], line2[R"\log_2(p)"]]
        leftover = get_rest(line1, *matched).copy()
        self.play(
            *(TransformFromCopy(source, target) for source, target in zip(matched, targets)),
            leftover.animate.move_to(targets[0]).set_opacity(0),
            run_time=1.5,
        )
        self.remove(leftover, *targets)
        self.add(line2)
        self.wait()

        relation_copy = line2[R"\le"].copy()
        sources = [line2["k"], line2["-"], line2[R"\log_2(p)"]]
        targets = [line3["k"], line3["-"], line3[R"\log_2(p)"]]
        self.play(
            *(TransformFromCopy(source, target, path_arc=-PI * 0.3) for source, target in zip(sources, targets)),
            relation_copy.animate(path_arc=-PI * 0.3).move_to(line3[R"\ge"]).rotate(PI, axis=UP),
            run_time=2,
        )
        self.remove(relation_copy, *targets)
        self.add(line3)
        self.wait()

        inequality = line3

        # Set up the rounded bit count
        ceil_inequality = Tex(R"k = \lceil -\log_2(p) \rceil", font_size=48).scale(1.2)
        p_decimals = max(2, 2 - math.floor(math.log10(p)))
        p_value = VGroup(Tex("=", font_size=36), DecimalNumber(p, num_decimal_places=p_decimals, font_size=36))
        p_value.arrange(RIGHT, buff=SMALL_BUFF)
        label_shift = -(p_value.get_width() + SMALL_BUFF) / 2
        p_value_fade = ValueTracker(0)

        def update_p_value(group):
            group[1].set_value(p_tracker.get_value())
            group.next_to(p_brace[1], RIGHT, buff=SMALL_BUFF)
            group.set_opacity(p_value_fade.get_value())

        def get_bit_count(p_value_now):
            return math.ceil(-math.log2(p_value_now) - 1e-9)

        info_value = VGroup(
            Tex("="),
            Integer(get_bit_count(p)),
            TexText("bits"),
        )
        info_value.arrange(RIGHT, buff=0.2)
        info_value[2].align_to(info_value[1], DOWN)
        info_value.scale(0.9)
        info_value.next_to(ceil_inequality, RIGHT, buff=0.2)

        def update_info_value(group):
            group[1].set_value(get_bit_count(p_tracker.get_value()))
            group[2].shift((group[1].get_right()[0] + group.bits_gap - group[2].get_left()[0]) * RIGHT)

        p_value.add_updater(update_p_value)
        p_value.update()

        # Helpers for the word diagram
        layer_buff = 0.1
        layer_height = get_layer("").get_height()
        first_layer_gap = 0.75
        below_word = 0.1 + 0.3 + 0.45
        stack_height = first_layer_gap + len(word) * (layer_height + layer_buff)
        new_line_y = frame.get_bottom()[1] - frame_shift[1] + 0.5 + below_word + stack_height
        bits_bottom_y = new_line_y + 1.2
        new_goalpost_top = min(1.5, bits_bottom_y - 0.25 - new_line_y)
        new_goalpost_bottom = new_line_y - stack_height + layer_buff

        def style_layer(layer, index):
            if layer.path_index == index:
                return
            for bar, (color, opacity), stroke_opacity in zip(layer.bars, layer.default_fills, layer.default_stroke_opacities):
                bar.set_fill(color, opacity)
                bar.set_stroke(opacity=stroke_opacity)
            layer.highlight(index, other_bar_opacity=0.35)
            layer.path_index = index
            layer.base_opacities = [(bar.get_fill_opacity(), bar.get_stroke_opacity()) for bar in layer.bars]
            layer.applied_fade = None

        diagram_value = ValueTracker(word_center)

        def get_diagram_value():
            return diagram_value.get_value() if modes["diagram"] == "word" else get_arrow_value()

        layers_fade = ValueTracker(0)
        word_layer_group = VGroup()
        word_layer_group.last_key = None

        def place_layer(layer, left, right, top, path_index, fade):
            x_min = frame.get_left()[0] - 1
            x_max = frame.get_right()[0] + 1
            unit_points = layer.bar_unit_points
            gradient_start = np.array([left, top, 0])
            gradient_end = np.array([max(right, left + 1e-6), top, 0])
            for j, (bar, label, (a, b)) in enumerate(zip(layer.bars, layer.labels, layer.edges)):
                bar_left = left + (right - left) * a
                bar_right = left + (right - left) * b
                l = clip(bar_left, x_min, x_max)
                r = clip(bar_right, x_min, x_max)
                points = unit_points.copy()
                points[:, 0] = l + (r - l) * unit_points[:, 0]
                points[:, 1] += top
                bar.set_points(points)
                if "gradient_start" in bar.uniforms:
                    bar.uniforms["gradient_start"] = gradient_start.copy()
                    bar.uniforms["gradient_end"] = gradient_end.copy()
                x = (bar_left + bar_right) / 2
                if j == path_index:
                    visible_left = max(bar_left, frame.get_x() - line_width / 2)
                    visible_right = min(bar_right, frame.get_x() + line_width / 2)
                    if visible_left < visible_right:
                        x = (visible_left + visible_right) / 2
                offset = np.array([clip(x, x_min - 1, x_max + 1), top, 0])
                for sm, base_points in zip(label.get_family(), layer.label_points[j]):
                    if len(base_points) > 0:
                        sm.set_points(base_points + offset)
                fits = layer.label_widths[j] < 0.8 * (bar_right - bar_left)
                label.set_fill(opacity=fade * float(fits))

        def update_word_layers(group):
            value = get_diagram_value()
            key = (
                value, view_center.get_value(), view_log_width.get_value(),
                get_line_y(), layers_fade.get_value(), frame.get_x(), frame.get_width(),
            )
            if key == group.last_key:
                return
            group.last_key = key
            prefix, ranges, indices = decode(value, len(word))
            layers = [get_layer(prefix[:i]) for i in range(len(word))]
            if list(group.submobjects) != layers:
                group.set_submobjects(layers)
            fade = layers_fade.get_value()
            for i, layer in enumerate(layers):
                style_layer(layer, indices[i])
                if layer.applied_fade != fade:
                    for bar, (fill_opacity, stroke_opacity) in zip(layer.bars, layer.base_opacities):
                        bar.set_fill(opacity=fill_opacity * fade)
                        bar.set_stroke(opacity=stroke_opacity * fade)
                    layer.applied_fade = fade
                top = get_line_y() - first_layer_gap - i * (layer_height + layer_buff)
                place_layer(
                    layer,
                    value_to_x(ranges[i][0]),
                    value_to_x(ranges[i][1]),
                    top,
                    indices[i],
                    fade,
                )

        word_layer_group.add_updater(update_word_layers)
        word_layer_group.update()

        max_bits = n_shown_bits
        zeros = Text("." + "0" * max_bits, font="Consolas", font_size=48)
        ones = Text("." + "1" * max_bits, font="Consolas", font_size=48)
        ones.move_to(zeros)
        char_advance = zeros[2].get_x() - zeros[1].get_x()
        bit_slots = VGroup(VGroup(zero, one) for zero, one in zip(zeros[1:], ones[1:]))
        bit_string = VGroup(zeros[0], bit_slots)
        bit_string.set_x(k_label_x)
        bit_string.set_y(bits_bottom_y + bit_string.get_height() / 2)
        bit_fade = ValueTracker(0)
        bit_string.last_key = None

        def update_bit_string(group):
            bits = get_shown_bits()
            fade = bit_fade.get_value()
            key = (bits, fade)
            if key == group.last_key:
                return
            group.last_key = key
            group.set_x(k_label_x)
            group[0].set_opacity(fade)
            n_significant = bits.rfind("1") + 1
            for i, (bit, slot) in enumerate(zip(bits, group[1])):
                slot.set_color(WHITE if i < n_significant else GREY_D)
                slot[0].set_opacity(fade if bit == "0" else 0)
                slot[1].set_opacity(fade if bit == "1" else 0)

        bit_string.add_updater(update_bit_string)
        bit_string.update()

        word_cache = dict()
        word_fade = ValueTracker(0)
        word_drop = ValueTracker(bit_string.get_height())
        word_tracker = VGroup()
        word_tracker.last_key = None
        word_tracker.frozen_value = None

        def get_word_text(string):
            if string not in word_cache:
                mob = Text(f"|{string.replace(' ', '_')}|").set_height(0.7)
                mob.next_to(bit_string, UP, buff=MED_SMALL_BUFF)
                mob.set_x(k_label_x)
                mob.remove(mob[0], mob[-1])
                mob.applied_drop = 0
                word_cache[string] = mob
            return word_cache[string]

        def update_word_tracker(group):
            value = group.frozen_value if group.frozen_value is not None else get_arrow_value()
            key = (value, word_fade.get_value(), word_drop.get_value())
            if key == group.last_key:
                return
            group.last_key = key
            mob = get_word_text(decode(key[0], len(word))[0])
            if group.submobjects != [mob]:
                group.set_submobjects([mob])
            mob.shift((key[2] - mob.applied_drop) * DOWN)
            mob.applied_drop = key[2]
            mob.set_opacity(key[1])

        word_tracker.add_updater(update_word_tracker)
        word_tracker.update()

        arrow_opacity = ValueTracker(0)
        value_arrow = Vector(DOWN, thickness=5)
        value_arrow.set_z_index(3)

        def update_value_arrow(arrow):
            arrow.move_to(n2p(get_arrow_value()), DOWN)
            arrow.set_opacity(arrow_opacity.get_value())

        value_arrow.add_updater(update_value_arrow)
        value_arrow.update()

        highlight_fade = ValueTracker(0)
        highlight = Line(LEFT, RIGHT).set_stroke(YELLOW, 5)

        def update_highlight(line):
            bits = get_code_bits()
            low = int(bits, 2) / 2**len(bits)
            high = low + 2.0**-len(bits)
            left = clip(value_to_x(low), frame.get_left()[0] - 1, frame.get_right()[0] + 1)
            right = clip(value_to_x(high), frame.get_left()[0] - 1, frame.get_right()[0] + 1)
            line.put_start_and_end_on(
                np.array([left, get_line_y(), 0]),
                np.array([max(right, left + 1e-3), get_line_y(), 0]),
            )
            line.set_stroke(opacity=highlight_fade.get_value())

        highlight.add_updater(update_highlight)
        highlight.update()

        # Recontextualize with the word diagram
        last_low, last_high = word_ranges[-2]
        top_group = VGroup(ceil_inequality, info_value)
        final_frame_bottom = frame.get_bottom()[1] - frame_shift[1]
        word_top = bit_string.get_top()[1] + MED_SMALL_BUFF + 0.7 - word_drop.get_value()
        group_scale = 0.9
        top_space = 0.65
        needed_top = word_top + 0.35 + group_scale * top_group.get_height() + top_space
        frame_scale = max(1, (needed_top - final_frame_bottom) / frame.get_height())
        group_top = final_frame_bottom + frame_scale * frame.get_height() - top_space
        top_group.scale(group_scale)
        top_group.move_to(np.array([0, group_top, 0]), UP)
        ceil_sources = [inequality[0], inequality[1], inequality[2:]]
        ceil_targets = [ceil_inequality[0], ceil_inequality[1], ceil_inequality[3:-1]]
        ceil_brackets = VGroup(ceil_inequality[2], ceil_inequality[-1])
        self.add(word_layer_group, highlight, value_arrow, bit_string, word_tracker, p_value)
        self.play(
            FadeOut(rearranged[:3], time_span=(0, 1)),
            frame.animate.shift(-frame_shift).scale(frame_scale, about_edge=DOWN),
            *(ReplacementTransform(source, target) for source, target in zip(ceil_sources, ceil_targets)),
            FadeIn(ceil_brackets, time_span=(0.75, 1.5)),
            FadeIn(info_value, time_span=(1, 1.5)),
            p_label_shift.animate(time_span=(1, 1.5)).set_value(label_shift),
            p_value_fade.animate(time_span=(1, 1.5)).set_value(1),
            word_fade.animate(time_span=(1, 1.5)).set_value(1),
            line_y_tracker.animate.set_value(new_line_y),
            goalpost_bottom.animate.set_value(new_goalpost_bottom),
            goalpost_top.animate.set_value(new_goalpost_top),
            target_low.animate.set_value(word_low),
            get_view_anim((last_low + last_high) / 2, math.log2(last_high - last_low), word_center),
            ruler_alpha.animate.set_value(1),
            layers_fade.animate.set_value(1),
            FadeOut(k_label, time_span=(0, 1.5)),
            width_fade.animate(time_span=(0, 1.5)).set_value(0),
            arrow_opacity.animate.set_value(1),
            highlight_fade.animate.set_value(1),
            tick_label_boost.animate(time_span=(0, 0.3)).set_value(1),
            run_time=1.5,
        )
        self.remove(width_brace, *ceil_targets, ceil_brackets)
        self.add(ceil_inequality)
        info_value.bits_gap = info_value[2].get_left()[0] - info_value[1].get_right()[0]
        info_value.add_updater(update_info_value)

        # Move the window across neighboring words
        neighbor_edges = get_layer(word[:-1]).edges
        word_index = CHAR_ALPHABET.index(word[-1])
        neighbor_scale = line_width / (last_high - last_low)
        visible = [
            j for j, (a, b) in enumerate(neighbor_edges)
            if j != word_index and (b - a) * (last_high - last_low) * neighbor_scale > 0.4
        ]
        neighbors = sorted(sorted(visible, key=lambda j: abs(j - word_index))[:3])
        for j in [*neighbors, word_index]:
            a, b = neighbor_edges[j]
            low = last_low + (last_high - last_low) * a
            high = last_low + (last_high - last_low) * b
            self.play(
                p_tracker.animate.set_value(high - low),
                target_low.animate.set_value((low + high) / 2 - p / 2),
                diagram_value.animate.set_value((low + high) / 2),
                run_time=1.5,
            )
            self.wait()

        # Name the quantity
        self.play(ceil_inequality[R"-\log_2(p)"].animate.set_color(TEAL))
        self.wait(2)
        information_text = TexText("Information", font_size=34).set_color(TEAL).next_to(ceil_inequality[R"-\log_2(p)"], UP, buff=0.2)
        self.play(Write(information_text))
        self.wait(2)

        # Bring in the bits
        p_value.clear_updaters()
        info_value.clear_updaters()
        self.play(
            FadeOut(information_text),
            FadeOut(info_value),
            FadeOut(p_value, shift=RIGHT * 0.8),
            p_label_shift.animate.set_value(0),
            ceil_inequality.animate.scale(0.5).move_to(np.array([0, frame.get_bottom()[1] + 0.4, 0]), DOWN),
            word_drop.animate.set_value(0),
            bit_fade.animate(time_span=(0.5, 1.5)).set_value(1),
            run_time=1.5,
        )
        self.wait()

        # Show a luckier position
        scale = get_scale()
        half_width = p * scale / 2
        word_x = value_to_x(word_center)
        x_min = word_x - 6
        x_max = word_x - 2 * half_width
        desired_x = interpolate(word_x, x_min, 0.6)
        candidates = []
        for level in range(1, len(word_bits)):
            denom = 2**level
            for numer in range(math.ceil((view_center.get_value() + x_min / scale) * denom), denom + 1):
                x = value_to_x(numer / denom)
                if x > x_max:
                    break
                if numer % 2 == 1:
                    candidates.append((level, numer / denom, x))
        if not candidates:
            raise ValueError("No tick with fewer bits is visible to the left of the target")
        lucky_level, lucky_value, lucky_x = min(
            candidates,
            key=lambda c: (abs(c[2] - desired_x) > 1.5, c[0], abs(c[2] - desired_x)),
        )

        original_arrow = value_arrow.copy().clear_updaters().set_opacity(0.3)
        self.add(original_arrow)
        word_tracker.frozen_value = get_arrow_value()
        self.play(
            layers_fade.animate(run_time=0.7).set_value(0.2),
            highlight_fade.animate(run_time=0.7).set_value(0.2),
            word_fade.animate(run_time=0.7).set_value(0.2),
            target_low.animate(run_time=2.5).set_value(lucky_value - p / 2),
            goalpost_color.animate(run_time=1, time_span=(1.5, 2.5)).set_value(1)
        )
        self.wait()
        self.play(
            target_low.animate.set_value(word_low),
            goalpost_color.animate.set_value(0),
            layers_fade.animate.set_value(1),
            highlight_fade.animate.set_value(1),
            word_fade.animate.set_value(1),
            run_time=2,
        )
        word_tracker.frozen_value = None
        self.play(FadeOut(original_arrow))

        # Slide the number down to zero
        value_tracker.set_value(get_arrow_value())
        modes["bits"] = "value"
        modes["diagram"] = "arrow"
        zero_low, zero_high = decode(0, len(word))[1][-1]
        start_value = value_tracker.get_value()
        start_center = view_center.get_value()
        start_log_width = view_log_width.get_value()
        final_center = (zero_low + zero_high) / 2
        final_log_width = math.log2(zero_high - zero_low)
        zoom_out_time = 3
        slide_start = 1
        zoom_in_start = zoom_out_time
        follow_time = 2.5
        follow_start = 0.8
        finish_boost = 15
        finish_ease = 0.12
        settle_time = zoom_in_start + follow_time
        settle_log_width = max(final_log_width, min(6 - n_shown_bits, -2))
        extra_log_width = settle_log_width - final_log_width
        follow_speed = (2 - follow_start) * -settle_log_width / follow_time
        peak_speed = finish_boost * follow_speed
        if extra_log_width > 0.5:
            finish_time = extra_log_width / (
                (1 - finish_ease) * (follow_speed + peak_speed) / 2 + finish_ease * peak_speed / 2
            )
        else:
            settle_log_width = final_log_width
            finish_time = 0
        total_time = settle_time + finish_time

        def get_log_width(t):
            tau = t - zoom_in_start
            if finish_time == 0:
                return final_log_width * smooth(clip(tau / follow_time, 0, 1))
            if tau <= follow_time:
                x = clip(tau / follow_time, 0, 1)
                end_slope = 2 - follow_start
                ramp = 2 * (1 - 1 / end_slope)
                if ramp <= 0:
                    return settle_log_width * x
                if x < ramp:
                    u = x / ramp
                    return settle_log_width * end_slope * ramp * (u**3 - u**4 / 2)
                return settle_log_width * end_slope * (x - ramp / 2)
            u = min(tau - follow_time, finish_time)
            ramp_time = (1 - finish_ease) * finish_time
            if u <= ramp_time:
                dist = follow_speed * u + (peak_speed - follow_speed) * u**2 / (2 * ramp_time)
            else:
                r = u - ramp_time
                dist = (follow_speed + peak_speed) * ramp_time / 2 + peak_speed * r - peak_speed * r**2 / (2 * finish_ease * finish_time)
            return settle_log_width - dist

        dots_alpha = ValueTracker(0)
        bit_dots = VGroup(bit_string[0].copy().set_color(GREY_D) for _ in range(3))

        def update_bit_dots(dots):
            last_x = bit_slots[-1][0].get_x()
            for j, dot in enumerate(dots):
                dot.set_x(last_x + (0.75 + 0.45 * j) * char_advance)
                dot.match_y(bit_string[0])
                dot.set_opacity(clip(dots_alpha.get_value() - j, 0, 1))

        bit_dots.add_updater(update_bit_dots)
        bit_dots.update()
        self.add(bit_dots)

        def update_slide(mob, alpha):
            t = alpha * total_time
            if t < zoom_in_start:
                set_view(start_center, start_log_width, 0.5, 0, word_center, smooth(min(t / zoom_out_time, 1)))
                zoom_factor = 1
            else:
                set_view(0.5, 0, final_center, final_log_width, 0, get_log_width(t) / final_log_width)
                zoom_factor = 2**view_log_width.get_value()
            x = clip((t - slide_start) / (settle_time - slide_start), 0, 1)
            slide_alpha = 3 * x**2 - 2 * x**3
            value_tracker.set_value(start_value * (1 - slide_alpha) * zoom_factor)
            dots_alpha.set_value(3 * clip((t - settle_time + 3.5) / 3.5, 0, 1))
            other_label_fade.set_value(1 - smooth(clip((t - settle_time + 2) / 2, 0, 1)))

        self.play(
            UpdateFromAlphaFunc(view_center, update_slide, rate_func=linear, run_time=total_time),
            tick_label_boost.animate(time_span=(0, 2)).set_value(0),
            p_brace_fade.animate(time_span=(0, 1.5)).set_value(0),
            FadeOut(ceil_inequality, time_span=(0, 1.5)),
        )
        self.remove(p_brace)
        dots_alpha.set_value(3)
        other_label_fade.set_value(0)
        self.wait(2)


class LuckyVsRoundUp(InteractiveScene):
    candidate_words = [
        "math", "info", "bits", "shannon", "entropy", "code", "binary", "signal", "noise", "channel",
        "message", "compression", "is", "intelligence", "encode", "decode", "symbol", "byte", "data",
        "probability", "predict", "token", "model", "language", "arithmetic", "interval", "fraction", "decimal", "zero",
        "one", "huffman", "ascii", "text", "string", "letter", "word", "prefix", "average", "expected",
        "surprise", "logarithm", "number", "precision", "decoder", "encoder", "lossless", "lossy", "file", "zip",
        "transmit", "theorem", "bound", "optimal", "claude", "gpt", "context", "next",
    ]
    lucky_color = GREEN
    round_up_color = RED
    box_size = 0.4
    row_left = -5.8
    word_y = 1.8
    row_y = -0.8
    dash_margin = 0.2

    def construct(self):
        # Compute the examples
        examples = [self.get_example(word) for word in self.candidate_words]
        examples = [example for example in examples if example is not None]

        # Set up the row of boxes
        size = self.box_size
        n_boxes = math.ceil((FRAME_WIDTH / 2 - self.row_left) / size) + 1
        boxes = VGroup(*(Square(size) for _ in range(n_boxes)))
        boxes.arrange(RIGHT, buff=0)
        boxes.set_fill(BLACK, 1)
        boxes.set_stroke(WHITE, 2)
        boxes.move_to(np.array([self.row_left, self.row_y, 0]), LEFT)
        arrow = Arrow(
            np.array([self.row_left - 0.15, self.word_y, 0]),
            boxes[0].get_left() + 0.15 * LEFT,
            path_arc=0.6 * PI,
            buff=0.1,
        )
        self.add(boxes, arrow)

        # Cycle through the examples
        for example in examples:
            shown = self.get_example_mobjects(example, boxes)
            self.add(shown)
            self.wait(1)
            self.remove(shown)

    def get_example(self, word):
        if any(char not in CHAR_ALPHABET for char in word):
            return None
        low, high = 0.0, 1.0
        for i, char in enumerate(word):
            dist = cached_next_char_distribution(" " + word[:i]).copy()
            dist /= dist.sum()
            index = CHAR_ALPHABET.index(char)
            start = dist[:index].sum()
            low, high = low + (high - low) * start, low + (high - low) * (start + dist[index])
        try:
            bits = ArithmeticCodingDiagram.get_binary_code(low, high)
        except ValueError:
            return None
        return dict(word=word, bits=bits, n_bits=len(bits), info=-math.log2(high - low))

    def get_example_mobjects(self, example, boxes):
        word = Text(example["word"], font_size=72)
        word.move_to(np.array([self.row_left, self.word_y, 0]), LEFT)

        color = self.lucky_color if example["n_bits"] < example["info"] else self.round_up_color
        digits = VGroup()
        for digit, box in zip(example["bits"], boxes):
            char = Text(digit, font="Consolas")
            char.set_height(0.55 * self.box_size)
            char.move_to(box)
            digits.add(char)
        digits.set_color(color)

        bottom_left = boxes.get_corner(DL)
        info_width = example["info"] * self.box_size
        dash_half_height = 1.5 * (self.box_size / 2 + self.dash_margin)
        dash_x = bottom_left[0] + info_width
        dash = DashedLine(
            np.array([dash_x, self.row_y - dash_half_height, 0]),
            np.array([dash_x, self.row_y + dash_half_height, 0]),
        )
        dash.set_stroke(WHITE, 4)

        brace = Brace(Line(bottom_left, bottom_left + info_width * RIGHT), DOWN, buff=0)
        brace.shift((dash.get_bottom()[1] - brace.get_top()[1]) * UP)
        brace_label = Tex(R"-\log_2(p)", font_size=40)
        brace_label.next_to(brace, DOWN, buff=0.15)

        return VGroup(word, digits, brace, brace_label, dash)


class ShowEncodingScene(InteractiveScene):
    text = "Euclid's Elements"
    highlight = None
    model_name = "qwen"
    qwen_start_text = "\n"
    nanogpt_start_text = " "
    nanogpt_alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,'!?"
    column_width = 6
    area_top = 2.5
    area_bottom = -2.6
    max_raw_font_size = 40
    max_bit_font_size = 36
    context_char_time = 0.04
    plain_char_time = 0.05
    highlight_afterwards = False
    two_pass = False
    keep_highlight_on_second_pass = False
    counter_font_size = 31
    message_length_bits = 8
    message_length_scale = 0.75

    def construct(self):
        # Compute the encoding
        text = " ".join(self.text.split())
        if self.model_name == "qwen":
            codes, char_ends = self.get_qwen_codes(text)
        elif self.model_name == "nanogpt":
            codes, char_ends = self.get_nanogpt_codes(text)
        else:
            raise ValueError(f"Unknown model {self.model_name!r}, use 'qwen' or 'nanogpt'")
        max_bits = max(len(code) for code in codes)

        highlight = " ".join(self.highlight.split()) if self.highlight else ""
        highlight_start = text.rfind(highlight) if highlight else -1
        has_highlight = highlight_start >= 0
        if has_highlight:
            highlight_token = max(t for t, end in enumerate(char_ends) if end <= highlight_start)
        else:
            highlight_start = len(text)
            highlight_token = 0

        # Fit the text to the columns
        area_height = self.area_top - self.area_bottom
        left_x = -self.column_width - 0.6
        right_x = 0.6

        defer_highlight = has_highlight and self.highlight_afterwards
        raw_glyphs, char_glyphs = self.get_raw_glyphs(
            text, left_x, area_height, len(text) if defer_highlight else highlight_start,
        )

        probe = Text("00", font="Consolas", font_size=48)
        advance_48 = probe[1].get_x() - probe[0].get_x()
        height_48 = probe[0].get_height()
        bit_size = self.max_bit_font_size
        while bit_size > 10:
            bit_advance = advance_48 * bit_size / 48
            bit_row_height = 1.6 * height_48 * bit_size / 48
            bits_per_row = int(self.column_width / bit_advance) - 1
            if math.ceil(max_bits / bits_per_row) * bit_row_height <= area_height:
                break
            bit_size -= 1
        bit_dot, bit_slots = self.get_bit_slots(
            max_bits, bit_size, right_x, bits_per_row, bit_row_height, height_48 * bit_size / 48,
        )

        # Set up the columns
        raw_title = Text("Raw", font_size=48)
        encoded_title = Text("Encoded", font_size=48)
        raw_title.move_to(np.array([left_x + self.column_width / 2, 3.25, 0]))
        encoded_title.move_to(np.array([right_x + self.column_width / 2, 3.25, 0]))
        divider = Line(FRAME_HEIGHT * 0.5 * UP, FRAME_HEIGHT * 0.5 * DOWN).set_stroke(GREY_B, 2)
        arrow = Arrow(0.45 * LEFT, 0.45 * RIGHT, buff=0, thickness=4)
        arrow.set_y((self.area_top + self.area_bottom) / 2)

        font_size = self.counter_font_size
        counter_y = self.area_bottom - 0.8
        baseline = counter_y - 0.12
        char_word = Text("characters", font_size=font_size)
        bit_word = Text("bits", font_size=font_size)
        self.char_counter = self.get_counter(font_size, left_x, baseline, "left", char_word)
        self.bit_counter = self.get_counter(font_size, right_x, baseline, "left", bit_word)
        char_count = VGroup(self.char_counter["digits"], char_word)
        bit_count = VGroup(self.bit_counter["digits"], bit_word)
        self.set_counter(self.char_counter, 0)
        self.set_counter(self.bit_counter, 0)

        n_tokens = len(codes) - 1
        n_length_bits = max(self.message_length_bits, n_tokens.bit_length())
        widest = Text(f"Message length: {n_tokens} = " + "0" * n_length_bits, font_size=font_size)
        bit_count_width = Text(f"{max_bits} bits", font_size=font_size).get_width()
        length_scale = min(self.message_length_scale, (self.column_width - bit_count_width - 0.5) / widest.get_width())
        length_font_size = font_size * length_scale
        buff = 0.15 * length_scale
        length_baseline = baseline

        zeros = Text("0" * n_length_bits, font="Consolas", font_size=length_font_size)
        ones = Text("1" * n_length_bits, font="Consolas", font_size=length_font_size)
        zeros.shift((right_x + self.column_width + 0.35 - zeros.get_right()[0]) * RIGHT)
        zeros.shift((length_baseline - zeros.get_bottom()[1]) * UP)
        for zero, one in zip(zeros, ones):
            one.move_to(zero)
            one.shift((length_baseline - one.get_bottom()[1]) * UP)
        equals = Text("=", font_size=length_font_size)
        equals.next_to(zeros, LEFT, buff=buff)
        number_right = equals.get_left()[0] - buff
        self.length_counter = self.get_counter(length_font_size, number_right, length_baseline, "right", None)
        number_width = len(str(n_tokens)) * self.length_counter["advance"]
        length_label = Text("Message length:", font_size=length_font_size)
        length_label.shift((number_right - number_width - buff - length_label.get_right()[0]) * RIGHT)
        length_label.shift((length_baseline - length_label[0].get_bottom()[1]) * UP)
        equals.set_y(length_label[0].get_y())
        length_unit = Text("(characters)" if self.model_name == "nanogpt" else "(tokens)", font_size=16)
        length_unit.set_color(GREY_B)
        length_unit.next_to(length_label, DOWN, buff=0.08)
        self.length_bits = (zeros, ones)
        message_length = VGroup(length_label, self.length_counter["digits"], equals, zeros, ones)
        self.message_length = message_length
        self.set_message_length(0)

        encoded_side = VGroup(arrow, encoded_title, bit_count, message_length, length_unit)
        self.reveal_mobs = encoded_side if self.two_pass else VGroup()
        self.add(raw_title, divider, char_count)
        if not self.two_pass:
            self.add(encoded_side)
        self.wait()

        # Type out the text
        n_tracker = ValueTracker(0)
        added_start = len(codes[highlight_token]) if has_highlight else None
        encoding_group = VGroup(raw_glyphs, bit_dot, bit_slots)
        bits_added_start = None if defer_highlight else added_start
        encoding_group.add_updater(self.get_encoding_updater(
            n_tracker, codes, char_ends, char_glyphs, bit_dot, bit_slots, char_count, bit_count,
            bits_added_start, show_bits=not self.two_pass,
        ))
        encoding_group.update()
        self.encoding_group = encoding_group
        self.add(encoding_group)

        self.highlight_mobs = VGroup()
        if defer_highlight:
            self.highlight_mobs.add(*(glyph for glyph in char_glyphs[highlight_start:] if glyph is not None))
            self.highlight_mobs.add(*bit_slots[added_start:len(codes[-1])])

        char_time = self.context_char_time if has_highlight else self.plain_char_time
        if highlight_token > 0 and not defer_highlight:
            self.play(
                n_tracker.animate.set_value(highlight_token),
                rate_func=linear,
                run_time=char_ends[highlight_token] * char_time,
            )
            self.wait()
        start_token = int(n_tracker.get_value())
        self.play(
            n_tracker.animate.set_value(len(codes) - 1),
            rate_func=linear,
            run_time=(len(text) - char_ends[start_token]) * char_time,
        )
        if self.two_pass:
            self.encode_by_letter(
                codes, char_ends, char_glyphs, raw_glyphs, bit_dot, bit_slots, bit_count, encoding_group,
                added_start if has_highlight and self.keep_highlight_on_second_pass else bits_added_start,
                char_time, highlight_token if has_highlight and not defer_highlight else None,
                highlight_start if has_highlight and self.keep_highlight_on_second_pass else len(text),
            )
        self.wait(2)
        self.finish_encoding(char_count, bit_count)

    def encode_by_letter(self, codes, char_ends, char_glyphs, raw_glyphs, bit_dot, bit_slots, bit_count, encoding_group, added_start, char_time, pause_token, yellow_start):
        # Encode the text again letter by letter
        self.wait()
        encoding_group.clear_updaters()
        base_colors = [
            None if glyph is None else (YELLOW if i >= yellow_start else glyph.get_fill_color())
            for i, glyph in enumerate(char_glyphs)
        ]
        self.play(raw_glyphs.animate.set_fill(opacity=0.2))
        self.add(self.reveal_mobs)

        def set_token_style(n, highlighted):
            for i in range(char_ends[n - 1], char_ends[n]):
                if char_glyphs[i] is not None:
                    char_glyphs[i].set_fill(YELLOW if highlighted else base_colors[i], opacity=1)

        token_time = char_ends[-1] * char_time / (len(codes) - 1)
        for n in range(1, len(codes)):
            if n > 1:
                set_token_style(n - 1, False)
            set_token_style(n, True)
            self.set_bits(codes[n], bit_dot, bit_slots, bit_count, added_start)
            self.set_message_length(n)
            bit_slots[len(codes[n - 1]):len(codes[n])].set_fill(YELLOW)
            self.wait(token_time)
            if n == pause_token:
                self.wait()
        set_token_style(len(codes) - 1, False)
        self.set_bits(codes[-1], bit_dot, bit_slots, bit_count, added_start)

    def finish_encoding(self, char_count, bit_count):
        pass

    def play_highlight(self, run_time=1):
        if len(self.highlight_mobs) > 0:
            self.play(self.highlight_mobs.animate.set_color(YELLOW), run_time=run_time)

    def get_counter(self, font_size, x, baseline, align, word):
        counter = dict(
            digits=VGroup(), font_size=font_size, x=x, baseline=baseline, align=align, word=word,
            buff=0.15 * font_size / self.counter_font_size,
            bar_height=Text("|", font_size=font_size)[0].get_height(),
        )
        probe = self.get_counter_glyphs(counter, "00")
        counter["advance"] = probe[1].get_x() - probe[0].get_x()
        return counter

    def get_counter_glyphs(self, counter, string):
        full = Text(f"|{string}|", font_size=counter["font_size"])
        full.scale(counter["bar_height"] / full[0].get_height())
        return VGroup(*full[1:-1])

    def set_counter(self, counter, n):
        glyphs = self.get_counter_glyphs(counter, str(n))
        n_digits = len(glyphs)
        advance = counter["advance"]
        start = counter["x"] if counter["align"] == "left" else counter["x"] - n_digits * advance
        for i, glyph in enumerate(glyphs):
            glyph.move_to(np.array([start + (i + 0.5) * advance, 0, 0]))
            glyph.shift((counter["baseline"] - glyph.get_bottom()[1]) * UP)
        counter["digits"].set_submobjects(list(glyphs))
        word = counter["word"]
        if word is not None:
            word.shift((start + n_digits * advance + counter["buff"] - word.get_left()[0]) * RIGHT)
            word.shift((counter["baseline"] - word.get_bottom()[1]) * UP)

    def set_message_length(self, n):
        self.set_counter(self.length_counter, n)
        zeros, ones = self.length_bits
        for bit, zero, one in zip(format(n, "b").zfill(len(zeros)), zeros, ones):
            zero.set_fill(opacity=float(bit == "0"))
            one.set_fill(opacity=float(bit == "1"))

    def set_bits(self, code, bit_dot, bit_slots, bit_count, added_start):
        bit_dot.set_fill(opacity=float(len(code) > 0))
        for i, (zero, one) in enumerate(bit_slots):
            bit = code[i] if i < len(code) else None
            color = YELLOW if added_start is not None and i >= added_start else WHITE
            zero.set_fill(color, opacity=float(bit == "0"))
            one.set_fill(color, opacity=float(bit == "1"))
        self.set_counter(self.bit_counter, len(code))

    def get_encoding_updater(self, n_tracker, codes, char_ends, char_glyphs, bit_dot, bit_slots, char_count, bit_count, added_start, show_bits=True):
        state = {"n": None}

        def update_encoding(group):
            n = int(n_tracker.get_value() + 1e-6)
            if n == state["n"]:
                return
            state["n"] = n
            n_chars = char_ends[n]
            for i, glyph in enumerate(char_glyphs):
                if glyph is not None:
                    glyph.set_fill(opacity=float(i < n_chars))
            self.set_bits(codes[n] if show_bits else "", bit_dot, bit_slots, bit_count, added_start)
            self.set_message_length(n if show_bits else 0)
            self.set_counter(self.char_counter, n_chars)

        return update_encoding

    def get_code(self, low, high, n_bits):
        while True:
            scale = 2**n_bits
            numer = math.ceil(low * scale)
            if numer < high * scale:
                return (format(numer, "b").zfill(n_bits) if n_bits > 0 else ""), n_bits
            n_bits += 1

    def get_qwen_codes(self, text):
        import torch
        import _2026.cross_entropy.next_char as next_char

        next_char._ensure_qwen_loaded()
        tokenizer = next_char._qwen_tokenizer
        model = next_char._qwen_model
        start_ids = tokenizer.encode(self.qwen_start_text, add_special_tokens=False)
        text_ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = [tokenizer.decode([token_id]) for token_id in text_ids]
        if "".join(pieces) != text:
            raise ValueError("The tokens do not decode back to the text")
        char_ends = [0]
        for piece in pieces:
            char_ends.append(char_ends[-1] + len(piece))

        low = Fraction(0)
        width = Fraction(1)
        codes = [""]
        n_bits = 0
        for i, token_id in enumerate(text_ids):
            input_ids = torch.tensor([start_ids + text_ids[:i]])
            with torch.no_grad():
                logits = model(input_ids).logits[0, -1].double()
            probs = torch.softmax(logits, dim=-1)
            total = Fraction(float(probs.sum()))
            low += width * Fraction(float(probs[:token_id].sum())) / total
            width *= Fraction(float(probs[token_id])) / total
            code, n_bits = self.get_code(low, low + width, n_bits)
            codes.append(code)
        return codes, char_ends

    def get_nanogpt_codes(self, text):
        alphabet = self.nanogpt_alphabet
        missing = sorted(set(text) - set(alphabet))
        if missing:
            raise ValueError(f"Characters not in the nanoGPT alphabet: {missing}")

        low = Fraction(0)
        width = Fraction(1)
        codes = [""]
        n_bits = 0
        for i, char in enumerate(text):
            dist = [Fraction(float(x)) for x in get_next_char_distribution(self.nanogpt_start_text + text[:i], alphabet)]
            index = alphabet.index(char)
            if dist[index] == 0:
                raise ValueError(f"The model gives {char!r} zero probability, so check how next_char.py maps cases")
            total = sum(dist)
            low += width * sum(dist[:index]) / total
            width *= dist[index] / total
            code, n_bits = self.get_code(low, low + width, n_bits)
            codes.append(code)
        return codes, list(range(len(text) + 1))

    def get_raw_glyphs(self, text, left_x, area_height, highlight_start):
        source = Text(text, font_size=48)
        glyphs = list(source)
        words = text.split(" ")
        if len(glyphs) != sum(len(word) for word in words):
            raise ValueError("Glyph count does not match the text")

        word_glyphs = []
        word_starts = []
        index = 0
        char_index = 0
        for word in words:
            word_glyphs.append(glyphs[index:index + len(word)])
            word_starts.append(char_index)
            index += len(word)
            char_index += len(word) + 1
        word_lefts = [group[0].get_left()[0] for group in word_glyphs]
        word_widths = [group[-1].get_right()[0] - group[0].get_left()[0] for group in word_glyphs]
        gaps = [
            word_lefts[i + 1] - word_glyphs[i][-1].get_right()[0]
            for i in range(len(words) - 1)
        ]
        space_width = sum(gaps) / len(gaps) if gaps else 0
        line_height = 1.3 * source.get_height()

        def wrap(scale):
            lines = [[0]]
            width = word_widths[0] * scale
            for i in range(1, len(words)):
                new_width = width + (space_width + word_widths[i]) * scale
                if new_width > self.column_width:
                    lines.append([i])
                    width = word_widths[i] * scale
                else:
                    lines[-1].append(i)
                    width = new_width
            return lines

        font_size = self.max_raw_font_size
        while font_size > 12:
            scale = font_size / 48
            lines = wrap(scale)
            if len(lines) * line_height * scale <= area_height:
                break
            font_size -= 1
        scale = font_size / 48

        source.scale(scale, about_point=ORIGIN)
        word_lefts = [left * scale for left in word_lefts]
        word_widths = [width * scale for width in word_widths]
        top = source.get_top()[1]

        char_glyphs = [None] * len(text)
        for row, line in enumerate(lines):
            gap = space_width * scale
            x = left_x
            dy = self.area_top - top - row * line_height * scale
            for i in line:
                for j, glyph in enumerate(word_glyphs[i]):
                    glyph.shift((x - word_lefts[i]) * RIGHT + dy * UP)
                    color = YELLOW if word_starts[i] + j >= highlight_start else WHITE
                    glyph.set_fill(color, opacity=0)
                    char_glyphs[word_starts[i] + j] = glyph
                x += word_widths[i] + gap
        return VGroup(*glyphs), char_glyphs

    def get_bit_slots(self, max_bits, font_size, left_x, per_row, row_height, digit_height):
        zeros = Text("0" * max_bits, font="Consolas", font_size=font_size)
        ones = Text("1" * max_bits, font="Consolas", font_size=font_size)
        dot_source = Text(".0", font="Consolas", font_size=font_size)
        advance = self.column_width / (per_row + 1)
        top_y = self.area_top - digit_height
        dot = dot_source[0]
        dot.move_to(np.array([
            left_x + 0.5 * advance,
            top_y + dot_source[0].get_y() - dot_source[1].get_y(),
            0,
        ]))
        dot.set_fill(opacity=0)
        slots = VGroup()
        for i in range(max_bits):
            row, col = divmod(i, per_row)
            position = np.array([left_x + (col + 1.5) * advance, top_y - row * row_height, 0])
            zero = zeros[i].move_to(position)
            one = ones[i].move_to(position)
            slots.add(VGroup(zero, one))
        slots.set_fill(opacity=0)
        return dot, slots


# class EuclidAloneNanoGPT(ShowEncodingScene):
#     text = "Euclid's Elements"
#     highlight = "Euclid's Elements"
#     model_name = "nanogpt"


# class EuclidAloneQwen(ShowEncodingScene):
#     text = "Euclid's Elements"
#     highlight = "Euclid's Elements"
#     model_name = "qwen"


class EuclidInContextNanoGPT(ShowEncodingScene):
    text = """
        The concept of proof and its associated mathematical rigor began in
        ancient Greek mathematics, exemplified in Euclid's Elements
    """
    highlight = "Euclid's Elements"
    model_name = "nanogpt"
    highlight_afterwards = True
    two_pass = True

    def finish_encoding(self, char_count, bit_count):
        # Compare the bit count to the character count
        rect = SurroundingRectangle(bit_count, buff=0.15).set_stroke(TEAL, 3)
        self.play(ShowCreation(rect))
        bits_per_char = Tex(R"= 2 \text{ bits/char}", font_size=24).next_to(bit_count, UP)
        self.play(Write(bits_per_char), run_time=2)
        self.wait(2)
        self.play_highlight()


class EuclidInContextQwen(ShowEncodingScene):
    text = """
        The concept of proof and its associated mathematical rigor began in
        ancient Greek mathematics, exemplified in Euclid's Elements
    """
    highlight = "Euclid's Elements"
    model_name = "qwen"
    highlight_afterwards = True
    two_pass = True
    keep_highlight_on_second_pass = True

    def finish_encoding(self, char_count, bit_count):
        # Compare the bit count to the character count
        rect = SurroundingRectangle(bit_count, buff=0.15).set_stroke(TEAL, 3)
        self.play(ShowCreation(rect))
        bits_per_char = Tex(R"\approx 0.75 \text{ bits/char}", font_size=24).next_to(bit_count, UP)
        self.play(Write(bits_per_char), run_time=2)


class USConstitutionQwen(ShowEncodingScene):
    text = """
        We the People of the United States,
        in Order to form a more perfect Union,
        establish Justice, insure domestic Tranquility,
        provide for the common defence,
        promote the general Welfare,
        and secure the Blessings of Liberty to ourselves and our Posterity,
        do ordain and establish this Constitution for the United States of America.
    """
    highlight = """
        in Order to form a more perfect Union,
        establish Justice, insure domestic Tranquility,
        provide for the common defence,
        promote the general Welfare,
        and secure the Blessings of Liberty to ourselves and our Posterity,
        do ordain and establish this Constitution for the United States of America.
    """
    model_name = "qwen"


class Alphabets(InteractiveScene):
    def construct(self):
        # Show the alphabet with punctuation
        def get_row(string):
            return VGroup(*[
                VGroup(
                    Square(side_length=0.53, fill_opacity=1, fill_color=BLACK, stroke_width=1.6, stroke_color=WHITE).match_x(c),
                    c
                )
                for c in TexText(string, font_size=45).set_color(GREEN)
            ]).arrange(buff=0.1)

        lower = get_row("abcdefghijklmnopqrstuvwxyz")
        upper = get_row("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        punctuation = get_row(R"\_.,'!?")
        rows = VGroup(lower, upper, punctuation)
        rows.scale(FRAME_WIDTH * 0.95 / lower.get_width())
        rows.arrange(DOWN, buff=0.4)
        lower_position = lower.get_center().copy()
        others = VGroup(upper, punctuation)
        self.add(rows)

        # Drop the capital letters and punctuation
        self.wait(0.6)
        others.save_state()
        lower.save_state()
        self.play(
            others.animate.shift(DOWN * 0.2).fade(0.4).set_stroke(color=GREY),
            # FadeOut(others, shift=DOWN),
            # lower.animate.center(),
            run_time=2
        )
        self.wait()

        # Bring them back
        self.play(
            others.animate.restore(),
            lower.animate.restore(),
            run_time=2
        )
        self.wait()


class EOMCharacter(InteractiveScene):
    def construct(self):
        # Show the nanogpt alphabet
        def get_box(mob):
            box = Square(side_length=0.53, fill_opacity=1, fill_color=BLACK, stroke_width=1.6, stroke_color=WHITE)
            if mob.get_width() > 0.4:
                box.set_width(mob.get_width() + 0.15, stretch=True)
            box.match_x(mob)
            return VGroup(box, mob)

        chars = TexText(CHAR_ALPHABET.replace(" ", R"\_"), font_size=45).set_color(GREEN)
        row = VGroup(*(get_box(char) for char in chars)).arrange(buff=0.1)
        eom = get_box(Text("EOM", font="Consolas", font_size=40).set_color(YELLOW))
        target = VGroup(row.copy(), eom).arrange(buff=0.1)
        target.set_width(FRAME_WIDTH * 0.95)
        target.center()
        row.set_width(FRAME_WIDTH * 0.95)
        row.center()
        self.add(row)
        self.wait()

        # Add an end of message token
        self.play(
            Transform(row, target[0]),
            FadeIn(eom, shift=LEFT),
            run_time=2,
        )
        self.wait()


class LuckyAndVeryLucky(InteractiveScene):
    def construct(self):
        # Write "Lucky" and "Very Lucky"
        lucky = TexText("Lucky", font_size=55).set_color(GREEN)
        very_lucky = TexText("Very Lucky", font_size=55).set_color(PURE_GREEN)
        VGroup(lucky, very_lucky).arrange(DOWN, buff=3)
        very_lucky.to_edge(LEFT, buff=1)
        lucky.align_to(very_lucky, RIGHT)

        self.play(Write(lucky))
        self.wait(1)
        self.play(Write(very_lucky))
        self.wait(1)


class InfiniteZoom(InteractiveScene):
    zoom_point = 0.314159
    n_bits_zoomed = 30
    zoom_time = 30
    line_width = 12

    def construct(self):
        # Set up the number line
        frame = self.frame
        line_width = self.line_width
        view_center = ValueTracker(0.5)
        view_log_width = ValueTracker(0)

        def get_scale():
            return line_width / 2**view_log_width.get_value()

        def value_to_x(value):
            return (value - view_center.get_value()) * get_scale()

        number_line = Line(LEFT, RIGHT).set_stroke(GREY_B, 2)

        def update_number_line(line):
            left = max(value_to_x(0), frame.get_left()[0] - 1)
            right = min(value_to_x(1), frame.get_right()[0] + 1)
            line.put_start_and_end_on(np.array([left, 0, 0]), np.array([right, 0, 0]))

        number_line.add_updater(update_number_line)
        number_line.update()

        # Set up the ticks and endpoint labels
        ticks = VGroup(Line(ORIGIN, UP) for _ in range(400))
        ticks.set_stroke(GREY_B, 2)
        ticks.n_used = len(ticks)

        ref_spacing = 0.35
        max_height = 0.45
        height_ratio = 0.7
        max_depth = 5
        margin = 0.5

        def update_ticks(ticks):
            scale = get_scale()
            frame_width = frame.get_width()
            v_left = view_center.get_value() + (frame.get_left()[0] - margin) / scale
            v_right = view_center.get_value() + (frame.get_right()[0] + margin) / scale
            n_used = 0
            for level in range(64):
                depth = math.log2(ref_spacing * frame_width / (scale * 2.0**-level))
                if depth >= max_depth:
                    break
                opacity = clip(max_depth - depth, 0, 1)
                height = max_height * height_ratio**clip(depth, 0, 6)
                stroke_width = interpolate(1, 2.5, height / max_height)
                denom = 2**level
                for i in range(max(math.ceil(v_left * denom), 0), min(math.floor(v_right * denom), denom) + 1):
                    if (level > 0 and i % 2 == 0) or n_used >= len(ticks):
                        continue
                    x = value_to_x(i / denom)
                    tick = ticks[n_used]
                    tick.put_start_and_end_on(
                        np.array([x, -height / 2, 0]),
                        np.array([x, height / 2, 0]),
                    )
                    tick.set_stroke(width=stroke_width, opacity=opacity)
                    n_used += 1
            for tick in ticks[n_used:ticks.n_used]:
                tick.set_stroke(opacity=0)
            ticks.n_used = n_used

        ticks.add_updater(update_ticks)
        ticks.update()

        end_labels = VGroup(Tex("0", font_size=30), Tex("1", font_size=30))

        def update_end_labels(group):
            for value, label in zip((0, 1), group):
                label.move_to(np.array([value_to_x(value), -0.45, 0]))

        end_labels.add_updater(update_end_labels)
        end_labels.update()

        # Set up the width brace
        point = self.zoom_point
        brace_label_cache = dict()
        width_brace = VGroup(VMobject(), VGroup())
        width_brace.range = None

        def get_brace_label(level):
            if level not in brace_label_cache:
                label = Tex(Rf"2^{{-{level}}}", font_size=36)
                label.set_backstroke(BLACK, 3)
                brace_label_cache[level] = label
            return brace_label_cache[level]

        def update_width_brace(group, dt):
            level = max(math.ceil(math.log2(get_scale() / (0.5 * frame.get_width()))), 0)
            denom = 2**level
            index = min(max(math.floor(point * denom), 0), denom - 1)
            target = np.array([index / denom, (index + 1) / denom])
            if group.range is None:
                group.range = target
            else:
                group.range = group.range + (target - group.range) * min(1, dt / 0.12)
            low, high = group.range
            line = Line(np.array([value_to_x(low), 0, 0]), np.array([value_to_x(high), 0, 0]))
            group[0].become(Brace(line, UP, buff=0.3))
            label = get_brace_label(level)
            if group[1].submobjects != [label]:
                group[1].set_submobjects([label])
            label.next_to(group[0], UP, SMALL_BUFF)

        width_brace.add_updater(update_width_brace)
        width_brace.update(0)
        self.add(number_line, ticks, end_labels, width_brace)
        self.wait()

        # Zoom in forever
        point_x = value_to_x(point)

        def update_view(mob, alpha):
            log_width = -self.n_bits_zoomed * alpha
            view_log_width.set_value(log_width)
            view_center.set_value(point - point_x * 2**log_width / line_width)

        self.play(
            UpdateFromAlphaFunc(view_center, update_view),
            rate_func=linear,
            run_time=self.zoom_time,
        )
        self.wait()


class ExactDecimalNumber(DecimalNumber):
    def get_num_string(self, number):
        return format(number, f".{self.num_decimal_places}f")


class InfiniteZoomDecimal(InfiniteZoom):
    zoom_point = "0.31415926535897932384626433832795028841971693993751"
    n_bits_zoomed = 40
    zoom_time = 30
    max_tick_height = 0.45
    tick_height_ratio = 0.6
    tick_fade_spacing = (0.15, 0.45)
    label_fade_widths = (0.8, 1.6)
    label_buff = 0.1
    min_number_font_size = 16

    def construct(self):
        # Set up the number line
        decimal.getcontext().prec = 120
        frame = self.frame
        line_width = self.line_width
        line_width_dec = decimal.Decimal(line_width)
        view = dict(center=decimal.Decimal("0.5"), scale=line_width_dec)
        margin = 1

        def value_to_x(value):
            return float((value - view["center"]) * view["scale"])

        def get_view_bounds():
            x_left = decimal.Decimal(frame.get_left()[0] - margin)
            x_right = decimal.Decimal(frame.get_right()[0] + margin)
            return view["center"] + x_left / view["scale"], view["center"] + x_right / view["scale"]

        number_line = Line(LEFT, RIGHT).set_stroke(GREY_B, 2)

        def update_number_line(line):
            left = max(value_to_x(0), frame.get_left()[0] - margin)
            right = min(value_to_x(1), frame.get_right()[0] + margin)
            line.put_start_and_end_on(np.array([left, 0, 0]), np.array([right, 0, 0]))

        number_line.add_updater(update_number_line)
        number_line.update()

        # Set up the labels
        label_cache = dict()
        level_widths = dict()
        label_bottom = self.max_tick_height / 2 + self.label_buff

        def get_font_size(level):
            return 24 if level == 1 else max(24 - 2 * (level - 1), self.min_number_font_size)

        def get_label(level, index):
            key = (level, index)
            if key not in label_cache:
                value = decimal.Decimal(index).scaleb(-level)
                label = ExactDecimalNumber(value, num_decimal_places=level, font_size=get_font_size(level))
                label.value = value
                label_cache[key] = label
            return label_cache[key]

        def get_level_width(level):
            if level not in level_widths:
                sample = ExactDecimalNumber(decimal.Decimal(0), num_decimal_places=level, font_size=get_font_size(level))
                level_widths[level] = sample.get_width()
            return level_widths[level]

        # Set up the ticks
        def get_level_opacity(level):
            low, high = self.tick_fade_spacing
            if level > 0:
                width = get_level_width(level)
                low, high = max(low, self.label_fade_widths[0] * width), max(high, self.label_fade_widths[1] * width)
            spacing = float(view["scale"]) / 10**level
            return clip(inverse_interpolate(low, high, spacing), 0, 1)

        def get_level_indices(level):
            v_left, v_right = get_view_bounds()
            denom = 10**level
            return range(max(math.ceil(v_left * denom), 0), min(math.floor(v_right * denom), denom) + 1)

        ticks = VGroup(Line(ORIGIN, UP) for _ in range(400))
        ticks.set_stroke(GREY_B, 2)
        ticks.n_used = len(ticks)

        def update_ticks(ticks):
            frame_width = frame.get_width()
            n_used = 0
            for level in range(200):
                opacity = get_level_opacity(level)
                if opacity == 0:
                    break
                spacing = float(view["scale"]) / 10**level
                depth = math.log10(frame_width / spacing)
                height = self.max_tick_height * self.tick_height_ratio**clip(depth, 0, 6)
                stroke_width = interpolate(1, 2.5, height / self.max_tick_height)
                for i in get_level_indices(level):
                    if (level > 0 and i % 10 == 0) or n_used >= len(ticks):
                        continue
                    x = value_to_x(decimal.Decimal(i).scaleb(-level))
                    tick = ticks[n_used]
                    tick.put_start_and_end_on(
                        np.array([x, -height / 2, 0]),
                        np.array([x, height / 2, 0]),
                    )
                    tick.set_stroke(width=stroke_width, opacity=opacity)
                    n_used += 1
            for tick in ticks[n_used:ticks.n_used]:
                tick.set_stroke(opacity=0)
            ticks.n_used = n_used

        ticks.add_updater(update_ticks)
        ticks.update()

        labels = VGroup()

        def update_labels(group):
            active = []
            for level in range(1, 200):
                opacity = get_level_opacity(level)
                if opacity == 0:
                    break
                for i in get_level_indices(level):
                    if level > 1 and i % 10 == 0:
                        continue
                    label = get_label(level, i)
                    label.move_to(np.array([value_to_x(label.value), label_bottom, 0]), DOWN)
                    label.set_fill(opacity=opacity)
                    active.append(label)
            group.set_submobjects(active)

        labels.add_updater(update_labels)
        labels.update()

        self.add(number_line, ticks, labels)
        self.wait()

        # Zoom in forever
        point = decimal.Decimal(self.zoom_point)
        point_x = decimal.Decimal(value_to_x(point))
        two = decimal.Decimal(2)

        def update_view(mob, alpha):
            width_factor = two ** decimal.Decimal(-self.n_bits_zoomed * alpha)
            view["scale"] = line_width_dec / width_factor
            view["center"] = point - point_x * width_factor / line_width_dec

        self.play(
            UpdateFromAlphaFunc(Mobject(), update_view),
            rate_func=linear,
            run_time=self.zoom_time,
        )
        self.wait()


class USConstitutionWithDiagram(InteractiveScene):
    text = """
        We the People of the United States,
        in Order to form a more perfect Union,
        establish Justice, insure domestic Tranquility,
        provide for the common defence,
        promote the general Welfare,
        and secure the Blessings of Liberty to ourselves and our Posterity,
        do ordain and establish this Constitution for the United States of America.
    """
    qwen_start_text = "\n"
    top_n = 300
    neighbor_window = 3000
    neighbor_min_ratio = 1e-3
    number_line_width = 12
    number_line_y = 1.8
    bar_height = 0.5
    row_buff = 0.1
    zoom_width = 9
    fade_rows = 3
    top_row_opacity = 0.1
    bottom_limit = -3.6
    sliver_width = 0.1
    merge_width = 0.02
    min_label_bar_width = 0.12
    other_bar_opacity = 0.35
    label_font_size = 20
    text_font_size = 28
    text_y = 3.5
    bits_y = 2.85
    text_left = -6.6
    max_tick_height = 0.45
    tick_height_ratio = 0.6
    tick_fade_spacing = (0.15, 0.45)
    label_fade_widths = (0.8, 1.6)
    min_number_font_size = 16
    slow_steps = 3
    slow_step_time = 1.0
    fast_step_time = 0.4
    char_labels = False
    skip_coarse_levels = False
    max_label_level = None
    max_text_chars = None
    max_bits_chars = None
    label_extra_chars = ""

    def construct(self):
        # Compute the token intervals and codes
        D = decimal.Decimal
        frame = self.frame
        text = " ".join(self.text.split())
        steps, pieces = self.get_token_steps(text)
        total_bits = sum(-math.log2(step["target_prob"] / step["total"]) for step in steps)
        decimal.getcontext().prec = max(120, int(0.31 * total_bits) + 80)

        def to_decimal(value):
            return D(value)

        intervals = [(D(0), D(1))]
        codes = [""]
        n_bits = 0
        for step in steps:
            low, width = intervals[-1]
            total = D(step["total"])
            low += width * D(step["target_start"]) / total
            width *= D(step["target_prob"]) / total
            intervals.append((low, width))
            code, n_bits = self.get_code(low, low + width, n_bits)
            codes.append(code)

        # Set up the view
        line_y = self.number_line_y
        view_state = dict(
            start=(D("0.5"), D(self.number_line_width)),
            end=(D("0.5"), D(self.number_line_width)),
            current=(D("0.5"), D(self.number_line_width)),
        )
        zoom_alpha = ValueTracker(1)

        def interpolate_view(view0, view1, alpha):
            (c0, s0), (c1, s1) = view0, view1
            if alpha <= 0:
                return view0
            if alpha >= 1:
                return view1
            ratio = s1 / s0
            if abs(ratio - 1) < D("1e-9"):
                return (c0 + (c1 - c0) * D(alpha), s0 + (s1 - s0) * D(alpha))
            scale = s0 * ratio ** D(alpha)
            fixed = (c1 * s1 - c0 * s0) / (s1 - s0)
            fixed_x = (fixed - c0) * s0
            return (fixed - fixed_x / scale, scale)

        def value_to_x(value):
            center, scale = view_state["current"]
            return float((value - center) * scale)

        def get_zoom_animations(interval):
            low, width = interval
            new_scale = D(self.zoom_width) / to_decimal(width)
            if new_scale <= view_state["current"][1]:
                return []
            view_state["start"] = view_state["current"]
            view_state["end"] = (to_decimal(low + width / 2), new_scale)
            zoom_alpha.set_value(0)
            return [zoom_alpha.animate.set_value(1)]

        # Set up the number line
        margin = 1
        number_line = Line(LEFT, RIGHT).set_stroke(GREY_B, 2)
        ticks = VGroup(Line(ORIGIN, UP) for _ in range(400))
        ticks.set_stroke(GREY_B, 2)
        ticks.n_used = len(ticks)
        number_labels = VGroup()
        number_label_cache = dict()
        level_widths = dict()
        number_label_bottom = line_y + self.max_tick_height / 2 + 0.1

        def get_number_font_size(level):
            return 24 if level == 1 else max(24 - 2 * (level - 1), self.min_number_font_size)

        def get_number_label(level, index):
            key = (level, index)
            if key not in number_label_cache:
                value = D(index).scaleb(-level)
                label = ExactDecimalNumber(value, num_decimal_places=level, font_size=get_number_font_size(level))
                label.value = value
                number_label_cache[key] = label
            return number_label_cache[key]

        def get_level_width(level):
            if level not in level_widths:
                sample = ExactDecimalNumber(D(0), num_decimal_places=level, font_size=get_number_font_size(level))
                level_widths[level] = sample.get_width()
            return level_widths[level]

        def has_level_labels(level):
            return self.max_label_level is None or level <= self.max_label_level

        def get_level_opacity(level):
            low, high = self.tick_fade_spacing
            if level > 0 and has_level_labels(level):
                width = get_level_width(level)
                low = max(low, self.label_fade_widths[0] * width)
                high = max(high, self.label_fade_widths[1] * width)
            spacing = min(float(view_state["current"][1].scaleb(-level)), 1e300)
            return clip(inverse_interpolate(low, high, spacing), 0, 1)

        def get_level_indices(level, x_left, x_right):
            center, scale = view_state["current"]
            v_left = center + D(x_left) / scale
            v_right = center + D(x_right) / scale
            denom = 10**level
            return range(max(math.ceil(v_left * denom), 0), min(math.floor(v_right * denom), denom) + 1)

        def update_number_line(x_left, x_right):
            left = max(value_to_x(0), x_left)
            right = min(value_to_x(1), x_right)
            number_line.put_start_and_end_on(np.array([left, line_y, 0]), np.array([right, line_y, 0]))

            frame_width = frame.get_width()
            scale = view_state["current"][1]
            n_used = 0
            active_labels = []
            start_level = 0
            if self.skip_coarse_levels:
                start_level = max(0, scale.adjusted() - math.ceil(math.log10(frame_width)))
            for level in range(start_level, start_level + 200):
                opacity = get_level_opacity(level)
                if opacity == 0:
                    break
                spacing = min(float(scale.scaleb(-level)), 1e300)
                depth = math.log10(frame_width / spacing)
                height = self.max_tick_height * self.tick_height_ratio**clip(depth, 0, 6)
                stroke_width = interpolate(1, 2.5, height / self.max_tick_height)
                for i in get_level_indices(level, x_left, x_right):
                    is_new_tick = level == start_level or i % 10 != 0
                    has_label = level == max(start_level, 1) or (level > 1 and i % 10 != 0)
                    has_label = has_label and has_level_labels(level)
                    if not (is_new_tick or has_label):
                        continue
                    x = value_to_x(D(i).scaleb(-level))
                    if is_new_tick and n_used < len(ticks):
                        tick = ticks[n_used]
                        tick.put_start_and_end_on(
                            np.array([x, line_y - height / 2, 0]),
                            np.array([x, line_y + height / 2, 0]),
                        )
                        tick.set_stroke(width=stroke_width, opacity=opacity)
                        n_used += 1
                    if has_label:
                        label = get_number_label(level, i)
                        label.move_to(np.array([x, number_label_bottom, 0]), DOWN)
                        label.set_fill(opacity=opacity)
                        active_labels.append(label)
            for tick in ticks[n_used:ticks.n_used]:
                tick.set_stroke(opacity=0)
            ticks.n_used = n_used
            number_labels.set_submobjects(active_labels)

        # Set up the layers
        row_step = self.bar_height + self.row_buff
        first_y = line_y - 0.3 - self.bar_height / 2
        scroll = ValueTracker(0)
        label_templates = dict()

        def get_fade_strength():
            return clip(scroll.get_value() / row_step, 0, 1)

        def get_position_opacity(y):
            strength = get_fade_strength()
            top_opacity = interpolate(1, self.top_row_opacity, strength)
            t = (first_y - y) / (self.fade_rows * row_step)
            if t < 0:
                return top_opacity * clip(1 + t * self.fade_rows, 0, 1)
            gradient = 1 - (1 - self.top_row_opacity) * (1 - min(t, 1))**1.5
            return interpolate(1, gradient, strength)

        def get_layer_y(index):
            if index < 0:
                return line_y + self.bar_height / 2
            layer = layers[index]
            return first_y - index * row_step + scroll.get_value() + 0.15 * (1 - layer.appear.get_value())

        def get_label(segment):
            if "label" not in segment:
                token = segment["token"]
                if token not in label_templates:
                    display = token.replace("\n", "\\n").replace("\t", "\\t").replace(" ", "_")
                    if display and all(32 <= ord(char) < 127 or char in self.label_extra_chars for char in display):
                        if self.char_labels:
                            full = Text(f"|{display}|", font_size=self.label_font_size)
                            template = VGroup(*full[1:-1])
                            template.y_offset = template.get_y() - full[0].get_y()
                        else:
                            template = Text(display, font_size=self.label_font_size)
                            template.y_offset = 0
                        label_templates[token] = template
                    else:
                        label_templates[token] = None
                template = label_templates[token]
                segment["label"] = None if template is None else template.copy()
                if template is not None:
                    segment["label"].ref_width = template.get_width()
                    segment["label"].ref_height = template.get_height()
                    segment["label"].y_offset = template.y_offset
            return segment["label"]

        def make_layer(index):
            step = steps[index]
            low, width = intervals[index]
            total = step["total"]
            vocab_size = step["vocab_size"]
            target_id = step["target_id"]

            def get_color(token_index):
                return interpolate_color(BLUE_E, TEAL_E, clip(token_index / (vocab_size - 1), 0, 1))

            segments = []
            prev_end = 0.0
            prev_id = -1
            for token_id, token, start, end in step["drawn"]:
                if token_id == target_id:
                    start = step["target_start"]
                    end = start + step["target_prob"]
                if start > prev_end:
                    segments.append(dict(
                        f0=prev_end / total, f1=start / total,
                        color=get_color((prev_id + token_id) / 2),
                        token=None, is_target=False, is_dense=True,
                    ))
                segments.append(dict(
                    f0=start / total, f1=end / total,
                    color=get_color(token_id),
                    token=token, is_target=token_id == target_id, is_dense=False,
                ))
                prev_end = max(prev_end, end)
                prev_id = token_id
            if prev_end < total:
                segments.append(dict(
                    f0=prev_end / total, f1=1.0,
                    color=get_color((prev_id + vocab_size) / 2),
                    token=None, is_target=False, is_dense=True,
                ))

            next_low, next_width = intervals[index + 1]
            layer = VGroup()
            layer.segments = segments
            layer.starts = [segment["f0"] for segment in segments]
            layer.low = to_decimal(low)
            layer.width = to_decimal(width)
            layer.target_range = (to_decimal(next_low), to_decimal(next_low + next_width))
            layer.rects = []
            layer.lines = []
            layer.appear = ValueTracker(0)
            layer.selected = ValueTracker(0)
            return layer

        def get_layer_rect(layer, n):
            while len(layer.rects) <= n:
                layer.rects.append(Rectangle(1, self.bar_height))
            return layer.rects[n]

        def get_layer_line(layer, n):
            while len(layer.lines) <= n:
                layer.lines.append(Line(LEFT, RIGHT).set_stroke(WHITE, 1))
            return layer.lines[n]

        def update_layer(layer, index, x_left, x_right):
            y = get_layer_y(index)
            position_opacity = get_position_opacity(y)
            opacity = layer.appear.get_value() * position_opacity
            if opacity <= 0:
                return False
            selected = layer.selected.get_value()
            other_opacity = interpolate(1, self.other_bar_opacity, selected)
            screen_left = frame.get_left()[0]
            screen_right = frame.get_right()[0]
            half_height = self.bar_height / 2

            layer_x = value_to_x(layer.low)
            layer_width = float(layer.width * view_state["current"][1])
            f_left = (x_left - layer_x) / layer_width
            f_right = (x_right - layer_x) / layer_width
            i0 = max(bisect.bisect_right(layer.starts, f_left) - 1, 0)
            i1 = bisect.bisect_left(layer.starts, f_right)

            pieces = []
            run = None
            for segment in layer.segments[i0:i1]:
                if segment["is_target"]:
                    x0, x1 = map(value_to_x, layer.target_range)
                else:
                    x0 = layer_x + segment["f0"] * layer_width
                    x1 = layer_x + segment["f1"] * layer_width
                x0 = clip(x0, x_left, x_right)
                x1 = clip(x1, x_left, x_right)
                if x1 - x0 < 1e-4:
                    continue
                is_thin = not segment["is_target"] and (segment["is_dense"] or x1 - x0 < self.merge_width)
                if is_thin:
                    if run is None:
                        run = [x0, x1, segment["color"]]
                    else:
                        run[1] = x1
                    continue
                if run is not None:
                    pieces.append((*run, None))
                    run = None
                pieces.append((x0, x1, segment["color"], segment))
            if run is not None:
                pieces.append((*run, None))

            rects = []
            lines = []
            labels = []
            edge_alphas = []

            def add_line(start, end, alpha):
                if alpha <= 0:
                    return
                line = get_layer_line(layer, len(lines))
                line.put_start_and_end_on(start, end)
                line.set_stroke(opacity=alpha * opacity)
                lines.append(line)

            for n, (x0, x1, color, segment) in enumerate(pieces):
                rect = get_layer_rect(layer, n)
                rect.set_points_as_corners([
                    np.array([x0, y - half_height, 0]),
                    np.array([x1, y - half_height, 0]),
                    np.array([x1, y + half_height, 0]),
                    np.array([x0, y + half_height, 0]),
                    np.array([x0, y - half_height, 0]),
                ])
                is_target = segment is not None and segment["is_target"]
                bar_opacity = opacity * (1 if is_target else other_opacity)
                rect.set_fill(color, bar_opacity)
                rect.set_stroke(color, 1, opacity=bar_opacity)
                rects.append(rect)

                edge_alphas.append(0 if segment is None else clip((x1 - x0) / self.sliver_width, 0, 1))

                visible_left = max(x0, screen_left)
                visible_right = min(x1, screen_right)
                if segment is None or segment["token"] is None or visible_right - visible_left < self.min_label_bar_width:
                    continue
                label = get_label(segment)
                if label is None:
                    continue
                if self.char_labels:
                    label_scale = 1
                    fit = clip(inverse_interpolate(1.1, 1.5, (visible_right - visible_left) / label.ref_width), 0, 1)
                else:
                    label_scale = min(1, 0.85 * (visible_right - visible_left) / label.ref_width)
                    fit = clip(inverse_interpolate(0.45, 0.6, label_scale), 0, 1)
                if fit == 0:
                    continue
                if not self.char_labels:
                    label.set_height(label.ref_height * label_scale)
                label.move_to(np.array([(visible_left + visible_right) / 2, y + label.y_offset, 0]))
                label_opacity = layer.appear.get_value() * position_opacity**3 * (1 if is_target else other_opacity)
                label.set_fill(opacity=fit * label_opacity)
                labels.append(label)

            if pieces:
                for edge_y in (y - half_height, y + half_height):
                    add_line(np.array([pieces[0][0], edge_y, 0]), np.array([pieces[-1][1], edge_y, 0]), 1)
            for n in range(len(pieces) + 1 if pieces else 0):
                x = pieces[n][0] if n < len(pieces) else pieces[-1][1]
                if n == 0 or n == len(pieces):
                    alpha = 1
                else:
                    alpha = max(edge_alphas[n - 1], edge_alphas[n])
                add_line(np.array([x, y - half_height, 0]), np.array([x, y + half_height, 0]), alpha)
            layer.set_submobjects([*rects, *lines, *labels])
            return True

        layers = [make_layer(index) for index in range(len(steps))]
        layer_group = VGroup()

        # Set up the goalposts, the code cell, and the dots
        goal_state = dict(start=(D(0), D(1), -1), end=(D(0), D(1), -1))
        goal_alpha = ValueTracker(1)
        goal_opacity = ValueTracker(0)
        goalposts = VGroup(DashedLine(UP, DOWN), DashedLine(UP, DOWN))
        goalposts.set_stroke(WHITE, 3)

        cell_state = dict(start=(D(0), D(1)), end=(D(0), D(1)))
        cell_alpha = ValueTracker(1)
        cell_red = ValueTracker(0)
        cell_opacity = ValueTracker(0)
        cell_line = Line(LEFT, RIGHT).set_stroke(YELLOW, 5)

        dots = Tex(R"\vdots", font_size=48)
        dots.set_height(1.5 * row_step)

        def get_goal_values():
            alpha = goal_alpha.get_value()
            (a0, b0, i0), (a1, b1, i1) = goal_state["start"], goal_state["end"]
            low = a0 + (a1 - a0) * D(alpha)
            high = b0 + (b1 - b0) * D(alpha)
            bottom = interpolate(get_layer_y(i0), get_layer_y(i1), alpha) - self.bar_height / 2
            return low, high, bottom

        def get_goal_animation(index):
            low, width = intervals[index + 1]
            goal_state["start"] = goal_state["end"]
            goal_state["end"] = (to_decimal(low), to_decimal(low + width), index)
            goal_alpha.set_value(0)
            return goal_alpha.animate.set_value(1)

        def update_extras(x_left, x_right):
            low, high, bottom = get_goal_values()
            xs = [clip(value_to_x(value), x_left, x_right) for value in (low, high)]
            opacity = goal_opacity.get_value()
            for line, x in zip(goalposts, xs):
                new_line = DashedLine(np.array([x, bottom, 0]), np.array([x, line_y, 0]))
                new_line.set_stroke(WHITE, 3, opacity=opacity)
                line.become(new_line)

            alpha = cell_alpha.get_value()
            (c0, w0), (c1, w1) = cell_state["start"], cell_state["end"]
            cell_low = c0 + (c1 - c0) * D(alpha)
            cell_high = cell_low + w0 + (w1 - w0) * D(alpha)
            left = clip(value_to_x(cell_low), x_left, x_right)
            right = max(clip(value_to_x(cell_high), x_left, x_right), left + 1e-3)
            cell_line.put_start_and_end_on(np.array([left, line_y, 0]), np.array([right, line_y, 0]))
            cell_line.set_stroke(interpolate_color(YELLOW, RED, cell_red.get_value()), opacity=cell_opacity.get_value())

            dots.move_to(np.array([frame.get_x(), first_y + self.bar_height / 2, 0]), UP)
            dots.set_fill(opacity=get_fade_strength())

        def get_cell(bits):
            numer = int(bits, 2) if bits else 0
            return (D(numer) / D(2**len(bits)), D(1) / D(2**len(bits)))

        def get_cell_animation(bits):
            alpha = cell_alpha.get_value()
            (c0, w0), (c1, w1) = cell_state["start"], cell_state["end"]
            cell_state["start"] = (c0 + (c1 - c0) * D(alpha), w0 + (w1 - w0) * D(alpha))
            cell_state["end"] = get_cell(bits)
            cell_alpha.set_value(0)
            return cell_alpha.animate.set_value(1)

        # Combine everything into one updated diagram
        diagram = Group(layer_group, number_line, ticks, number_labels, cell_line, goalposts, dots)

        def update_diagram(group):
            view_state["current"] = interpolate_view(view_state["start"], view_state["end"], zoom_alpha.get_value())
            x_left = frame.get_left()[0] - margin
            x_right = frame.get_right()[0] + margin
            update_number_line(x_left, x_right)
            visible = []
            index_low = max(0, math.floor(scroll.get_value() / row_step) - 2)
            index_high = min(len(layers), math.ceil((first_y - frame.get_bottom()[1] + scroll.get_value()) / row_step) + 2)
            for index in range(index_low, index_high):
                if update_layer(layers[index], index, x_left, x_right):
                    visible.append(layers[index])
            layer_group.set_submobjects(visible)
            update_extras(x_left, x_right)

        diagram.add_updater(update_diagram)
        diagram.update()

        # Set up the text and bits
        text_right = -self.text_left

        def get_shift_transitions(old, new, entering_shift=ORIGIN, kept_color=None):
            offset = new.abs_start - old.abs_start
            kept = VGroup()
            entering = VGroup()
            delta = ORIGIN
            for k, glyph in enumerate(new):
                j = k + offset
                if 0 <= j < len(old):
                    kept.add(old[j])
                    delta = glyph.get_center() - old[j].get_center()
                else:
                    entering.add(glyph)
            leaving = old[:max(min(offset, len(old)), 0)]
            anims = []
            if len(kept) > 0:
                if kept_color is not None:
                    anims.append(kept.animate.shift(delta).set_fill(kept_color))
                elif np.linalg.norm(delta) > 1e-6:
                    anims.append(kept.animate.shift(delta))
            if len(entering) > 0:
                anims.append(FadeIn(entering, shift=entering_shift))
            if len(leaving) > 0:
                anims.append(FadeOut(leaving))
            new.transition_groups = [kept, entering]
            return anims

        bar_heights = dict()

        def get_line_text(string, y, font=None):
            kwargs = dict(font_size=self.text_font_size)
            if font is not None:
                kwargs["font"] = font
            if font not in bar_heights:
                bar_heights[font] = Text("|", **kwargs)[0].get_height()
            full = Text(f"|{string}|", **kwargs)
            full.scale(bar_heights[font] / full[0].get_height())
            full.shift((y - full[0].get_y()) * UP)
            return VGroup(*full[1:-1])

        def get_text_mob(n_tokens):
            string = "".join(pieces[:n_tokens])
            window_start = 0
            if self.max_text_chars is not None:
                window_start = max(len(string) - self.max_text_chars, 0)
            abs_start = len("".join(string[:window_start].split()))
            string = string[window_start:]
            if not string.strip():
                mob = VGroup()
                mob.abs_start = abs_start
                return mob
            mob = get_line_text(string, self.text_y)
            mob.abs_start = abs_start
            if n_tokens > 0:
                n_new = len("".join(pieces[n_tokens - 1].split()))
                if n_new > 0:
                    mob[-n_new:].set_color(YELLOW)
            if mob.get_width() < text_right - self.text_left:
                mob.align_to(self.text_left * RIGHT, LEFT)
            else:
                mob.align_to(text_right * RIGHT, RIGHT)
                for glyph in mob:
                    glyph.set_opacity(clip((glyph.get_left()[0] - self.text_left) / 1.5, 0, 1))
            return mob

        def get_bits_mob(bits):
            if self.max_bits_chars is not None and len(bits) > self.max_bits_chars:
                window_start = len(bits) - self.max_bits_chars
                mob = get_line_text(bits[window_start:], self.bits_y, font="Consolas")
                mob.abs_start = window_start
            else:
                mob = get_line_text("." + bits, self.bits_y, font="Consolas")
                mob.abs_start = -1
            mob.shift((self.text_left - mob.get_left()[0]) * RIGHT)
            if self.max_bits_chars is not None and mob.get_width() > text_right - self.text_left:
                mob.align_to(text_right * RIGHT, RIGHT)
                for glyph in mob:
                    glyph.set_opacity(clip((glyph.get_left()[0] - self.text_left) / 1.5, 0, 1))
            return mob

        text_mob = get_text_mob(0)
        bits_mob = get_bits_mob("")
        bits_mob.set_opacity(0)

        self.add(diagram, text_mob, bits_mob)
        self.play(layers[0].appear.animate.set_value(1))
        self.wait()

        # Encode one token at a time
        shown_bits = ""
        for index, step in enumerate(steps):
            run_time = self.slow_step_time if index < self.slow_steps else self.fast_step_time
            layer = layers[index]
            if index > 0:
                needed_scroll = self.bottom_limit + self.bar_height / 2 - (first_y - index * row_step)
                self.play(
                    layer.appear.animate.set_value(1),
                    scroll.animate.set_value(max(scroll.get_value(), needed_scroll)),
                    run_time=run_time,
                )

            code = codes[index + 1]
            bit_steps = [code[:n] for n in range(len(shown_bits) + 1, len(code) + 1)]
            if not bit_steps and code != shown_bits:
                bit_steps = [code]

            new_text = get_text_mob(index + 1)
            select_anims = [
                layer.selected.animate.set_value(1),
                get_goal_animation(index),
                goal_opacity.animate.set_value(1),
                *get_shift_transitions(text_mob, new_text, entering_shift=0.1 * DOWN, kept_color=WHITE),
            ]
            is_last = index == len(steps) - 1
            if not bit_steps and not is_last:
                select_anims.extend(get_zoom_animations(intervals[index + 1]))
            self.play(*select_anims, run_time=run_time)
            self.remove(text_mob, *new_text.transition_groups)
            text_mob = new_text
            self.add(text_mob)

            if not bit_steps:
                continue

            bit_time = run_time if len(bit_steps) <= 2 else 0.25
            self.play(cell_red.animate.set_value(1), run_time=0.5 * run_time)
            for step_bits in bit_steps:
                if cell_red.get_value() < 1:
                    self.play(cell_red.animate.set_value(1), run_time=0.5 * bit_time)
                new_bits = get_bits_mob(step_bits)
                new_bits.transition_groups = [new_bits]
                if shown_bits:
                    bit_anims = get_shift_transitions(bits_mob, new_bits)
                else:
                    self.remove(bits_mob)
                    bit_anims = [FadeIn(new_bits)]
                self.play(
                    get_cell_animation(step_bits),
                    cell_red.animate.set_value(0 if len(bit_steps) <= 2 or step_bits == code else 1),
                    cell_opacity.animate.set_value(1),
                    *bit_anims,
                    run_time=bit_time,
                )
                self.remove(bits_mob, *new_bits.transition_groups)
                bits_mob = new_bits
                self.add(bits_mob)
                shown_bits = step_bits

            zoom_anims = [] if is_last else get_zoom_animations(intervals[index + 1])
            if zoom_anims:
                self.play(*zoom_anims, run_time=run_time)

        self.wait(2)

        # Show lines
        self.clear()
        layer = layer_group[-1]
        length = number_line.get_y() - layer.get_y(DOWN) + 0.5
        lines = VGroup(
            Line(ORIGIN, length * UP).move_to(rect.get_corner(DL), DOWN).set_stroke(RED, 1)
            for rect in layer
            if isinstance(rect, Rectangle)
        )

        self.play(Write(lines, stroke_color=RED, lag_ratio=0.1, run_time=6))
        self.wait()

    def get_code(self, low, high, n_bits):
        while True:
            scale = 2**n_bits
            numer = math.ceil(low * scale)
            if numer < high * scale:
                return (format(numer, "b").zfill(n_bits) if n_bits > 0 else ""), n_bits
            n_bits += 1

    def get_token_steps(self, text):
        import hashlib
        import json
        import os

        key = json.dumps([self.qwen_start_text, text, self.top_n, self.neighbor_window, self.neighbor_min_ratio])
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"qwen_token_steps_{digest}.json")
        if os.path.exists(cache_path):
            with open(cache_path) as fp:
                data = json.load(fp)
            return data["steps"], data["pieces"]

        import torch
        import _2026.cross_entropy.next_char as next_char

        next_char._ensure_qwen_loaded()
        tokenizer = next_char._qwen_tokenizer
        model = next_char._qwen_model
        prompt_ids = tokenizer.encode(self.qwen_start_text, add_special_tokens=False)
        text_ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = [tokenizer.decode([token_id]) for token_id in text_ids]
        if "".join(pieces) != text:
            raise ValueError("The tokens do not decode back to the text")

        steps = []
        for i, token_id in enumerate(text_ids):
            input_ids = torch.tensor([prompt_ids + text_ids[:i]])
            with torch.no_grad():
                logits = model(input_ids).logits[0, -1].double()
            probs = torch.softmax(logits, dim=-1)
            target_prob = float(probs[token_id])
            probs_np = probs.numpy()
            cum = np.cumsum(probs_np)
            keep = set(np.argsort(-probs_np)[:self.top_n].tolist())
            lo_id = max(token_id - self.neighbor_window, 0)
            hi_id = min(token_id + self.neighbor_window, len(probs_np))
            nearby = np.arange(lo_id, hi_id)[probs_np[lo_id:hi_id] >= target_prob * self.neighbor_min_ratio]
            keep.update(nearby.tolist())
            keep.add(token_id)
            steps.append(dict(
                vocab_size=len(probs_np),
                total=float(probs.sum()),
                target_id=token_id,
                target_start=float(probs[:token_id].sum()),
                target_prob=target_prob,
                drawn=[
                    [j, tokenizer.decode([j]), float(cum[j - 1]) if j > 0 else 0.0, float(cum[j])]
                    for j in sorted(int(j) for j in keep)
                ],
            ))

        with open(cache_path, "w") as fp:
            json.dump(dict(steps=steps, pieces=pieces), fp)
        return steps, pieces


class HamletWithDiagram(USConstitutionWithDiagram):
    text = """
        To be, or not to be, that is the question:
        Whether 'tis nobler in the mind to suffer
        The slings and arrows of outrageous fortune,
        Or to take arms against a sea of troubles
        And by opposing end them. To die—to sleep,
        No more; and by a sleep to say we end
        The heart-ache and the thousand natural shocks
        That flesh is heir to: 'tis a consummation
        Devoutly to be wish'd.
    """
    nanogpt_start_text = " "
    nanogpt_alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,;:'!?-\u2014"
    min_char_prob = 1e-6
    label_extra_chars = "\u2014"
    char_labels = True
    skip_coarse_levels = True
    max_label_level = 12
    max_text_chars = 140
    max_bits_chars = 120

    def get_token_steps(self, text):
        import hashlib
        import json
        import os

        alphabet = self.nanogpt_alphabet
        missing = sorted(set(text) - set(alphabet))
        if missing:
            raise ValueError(f"Characters not in the alphabet: {missing}")

        key = json.dumps([self.nanogpt_start_text, text, alphabet, self.min_char_prob])
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"nanogpt_char_steps_{digest}.json")
        if os.path.exists(cache_path):
            with open(cache_path) as fp:
                data = json.load(fp)
            return data["steps"], data["pieces"]

        steps = []
        for i, char in enumerate(text):
            probs = np.array(get_next_char_distribution(self.nanogpt_start_text + text[:i], alphabet), dtype=float)
            probs = probs / probs.sum()
            probs = np.maximum(probs, self.min_char_prob)
            probs = probs / probs.sum()
            cum = np.cumsum(probs)
            index = alphabet.index(char)
            steps.append(dict(
                vocab_size=len(alphabet),
                total=float(cum[-1]),
                target_id=index,
                target_start=float(cum[index - 1]) if index > 0 else 0.0,
                target_prob=float(probs[index]),
                drawn=[
                    [j, alphabet[j], float(cum[j - 1]) if j > 0 else 0.0, float(cum[j])]
                    for j in range(len(alphabet))
                ],
            ))

        pieces = list(text)
        with open(cache_path, "w") as fp:
            json.dump(dict(steps=steps, pieces=pieces), fp)
        return steps, pieces


class HamletWithDiagramQwen(USConstitutionWithDiagram):
    text = HamletWithDiagram.text


class MathWikipedia(USConstitutionWithDiagram):
    text = """
        Mathematics is a field of knowledge concerned with abstract concepts such as numbers,
        geometric shapes, sets, functions, and probabilities. It uses logical reasoning and proof
        to study and establish their properties, often expressed as theorems, formulas, and equations.
        Mathematics is widely used to model and solve problems in science, engineering, technology,
        economics, and everyday life.
        There are many areas of mathematics, including number theory (the study of integers and
        their properties), algebra (the study of operations and the structures they form), geometry
        (the study of shapes and spaces that contain them), analysis (the quantitative study of
        approximation and convergence), and set theory (presently used as a foundation for all mathematics).
        Mathematics involves the description and manipulation of abstract objects that are either
        abstractions from nature or purely abstract entities that are stipulated to have certain
        properties, called axioms. Mathematics uses pure reason to prove the properties of objects
        through proofs, which consist of a succession of applications of deductive rules to already
        established results. These results, called theorems, include previously proved theorems,
        axioms, and, in case of abstraction from nature, some basic properties that are considered
        true starting points of the theory under consideration.
    """
    skip_coarse_levels = True
    max_label_level = 12
    max_text_chars = 140
    max_bits_chars = 120


class AaronName(HamletWithDiagram):
    text = "aaron"
    nanogpt_start_text = " "
    nanogpt_alphabet = "abcdefghijklmnopqrstuvwxyz"


class InitialConstitutionExample(InteractiveScene):
    bits_per_row = 10
    n_white_rows = 2

    def construct(self):
        # Write the first part of the preamble
        frame = self.frame
        first_str = "We the People of the United States,"
        rest_str = " ".join("""
            in Order to form a more perfect Union,
            establish Justice, insure domestic Tranquility,
            provide for the common defence,
            promote the general Welfare,
            and secure the Blessings of Liberty to ourselves and our Posterity,
            do ordain and establish this Constitution for the United States of America.
        """.split())

        line_width = Text(first_str).get_width()
        lines = [first_str]
        current = []
        for word in rest_str.split():
            if current and Text(" ".join([*current, word])).get_width() > line_width:
                lines.append(" ".join(current))
                current = []
            current.append(word)
        lines.append(" ".join(current))

        paragraph = Text("\n".join(lines), alignment="LEFT")
        n_first = len("".join(first_str.split()))
        first_part = paragraph[:n_first]
        rest_part = paragraph[n_first:]
        rest_part.set_color(YELLOW)
        paragraph.set_width(FRAME_WIDTH - 1)
        paragraph.shift(-first_part.get_center())

        self.play(ShowIncreasingSubsets(first_part, rate_func=linear, run_time=2.5))
        self.wait()

        # Zoom out while writing the rest
        def get_fit_scale(mob, margin=1.0):
            return max(
                (mob.get_width() + 2 * margin) / FRAME_WIDTH,
                (mob.get_height() + 2 * margin) / FRAME_HEIGHT,
            )

        para_scale = get_fit_scale(paragraph)
        self.play(
            frame.animate.set_height(para_scale * FRAME_HEIGHT).move_to(paragraph).set_anim_args(time_span=(0, 2.5)),
            ShowIncreasingSubsets(rest_part, rate_func=linear, run_time=8),
        )
        self.remove(first_part, rest_part)
        self.add(paragraph)
        self.wait()

        # Show the probability of the yellow part
        brace = Brace(rest_part, RIGHT, buff=0.25 * para_scale)
        brace.stretch(para_scale, 0)
        label_size = 48 * para_scale

        def get_chance_label(tex):
            label = Tex(Rf"\approx\ {tex} \text{{ chance}}", font_size=label_size, isolate=[R"\approx", tex, R"\text{ chance}"])
            label.next_to(brace, RIGHT, buff=0.25 * para_scale)
            label.prob_part = label[tex]
            return label

        def get_bit_equation(frac_tex, relation_tex, unit_tex):
            pieces = [R"-\log_2\Big(", frac_tex, R"\Big)", relation_tex, unit_tex]
            equation = Tex(" ".join(pieces), font_size=label_size, isolate=pieces)
            equation.next_to(chance_label, DOWN, buff=0.5 * para_scale, aligned_edge=LEFT)
            equation.pieces = [equation[piece] for piece in pieces]
            return equation

        chance_label = get_chance_label(R"50\%")
        half_label = get_chance_label(R"\frac{1}{2}")
        small_label = get_chance_label(R"\frac{1}{1000}")
        half_equation = get_bit_equation(R"\frac{1}{2}", R"= 1", R"\text{ bit}")
        small_equation = get_bit_equation(R"\frac{1}{1000}", R"\approx 10", R"\text{ bits}")

        full_group = Group(paragraph, brace, chance_label, half_label, small_label, half_equation, small_equation)
        full_scale = get_fit_scale(full_group, margin=0.75)
        self.play(
            frame.animate.set_height(full_scale * FRAME_HEIGHT).move_to(full_group),
            GrowFromCenter(brace),
            first_part.animate.set_opacity(0.35),
            FadeIn(chance_label, shift=0.25 * para_scale * RIGHT),
            run_time=1.5,
        )
        self.wait()

        # Switch to a fraction
        self.play(
            ReplacementTransform(chance_label[R"\approx"], half_label[R"\approx"]),
            ReplacementTransform(chance_label[R"\text{ chance}"], half_label[R"\text{ chance}"]),
            FadeOut(chance_label.prob_part),
            FadeIn(half_label.prob_part)
        )
        self.remove(chance_label)
        self.add(half_label)
        self.wait()

        # Write the number of bits
        frac_ids = {id(mob) for mob in half_equation.pieces[1].family_members_with_points()}
        written_part = VGroup(*(mob for mob in half_equation if id(mob) not in frac_ids))
        frac_start = next(i for i, mob in enumerate(half_equation) if id(mob) in frac_ids)
        write_time = 2.0
        frac_time = write_time * frac_start / len(half_equation)
        self.play(
            Write(written_part, run_time=write_time),
            TransformFromCopy(
                half_label.prob_part, half_equation.pieces[1],
                time_span=(max(frac_time - 0.3, 0), frac_time + 0.9),
            ),
        )
        self.remove(written_part, half_equation.pieces[1])
        self.add(half_equation)
        self.wait(2)

        # Make the probability much smaller
        self.play(
            ReplacementTransform(half_label[R"\approx"], small_label[R"\approx"]),
            ReplacementTransform(half_label[R"\text{ chance}"], small_label[R"\text{ chance}"]),
            FadeOut(half_label.prob_part),
            FadeIn(small_label.prob_part),
            ReplacementTransform(half_equation.pieces[0], small_equation.pieces[0]),
            FadeOut(half_equation.pieces[1]),
            FadeIn(small_equation.pieces[1]),
            ReplacementTransform(half_equation.pieces[2], small_equation.pieces[2]),
            FadeOut(half_equation.pieces[3]),
            FadeIn(small_equation.pieces[3]),
            FadeOut(half_equation.pieces[4]),
            FadeIn(small_equation.pieces[4])
        )
        self.remove(half_label, half_equation)
        self.add(small_label, small_equation)
        self.wait(2)
        self.play(FadeOut(VGroup(brace, small_label, small_equation)))

        # Move the text to the left
        frame_width = frame.get_width()
        frame_left = frame.get_left()[0]
        para_target = paragraph.copy()
        para_target.set_width(0.42 * frame_width)
        para_target.move_to(np.array([frame_left + 0.04 * frame_width + para_target.get_width() / 2, frame.get_y(), 0]))
        para_target[:n_first].set_opacity(1)
        arrow = Arrow(
            para_target.get_right() + 0.03 * frame_width * RIGHT,
            para_target.get_right() + 0.14 * frame_width * RIGHT,
            buff=0,
            thickness=4 * full_scale,
        )
        self.play(
            AnimationGroup(
                Transform(paragraph, para_target),
                GrowArrow(arrow),
                lag_ratio=0.4
            ),
            run_time=1.5
        )

        # Turn the text into bits
        self.turn_text_into_bits(paragraph, n_first, arrow)

    def turn_text_into_bits(self, paragraph, n_first, arrow):
        # Turn the text into bits
        frame = self.frame
        frame_width = frame.get_width()
        row_length = self.bits_per_row
        n_white = row_length * self.n_white_rows
        n_bits = n_white + row_length
        zeros = Text("0" * n_bits, font="Consolas")
        ones = Text("1" * n_bits, font="Consolas")
        bit_area_left = arrow.get_right()[0] + 0.03 * frame_width
        bit_area_width = frame.get_right()[0] - 0.04 * frame_width - bit_area_left
        char_advance = zeros[1].get_x() - zeros[0].get_x()
        row_height = 1.6 * zeros.get_height()
        for mob in (zeros, ones):
            for index, glyph in enumerate(mob):
                row, col = divmod(index, row_length)
                glyph.shift((col - index) * char_advance * RIGHT + row * row_height * DOWN)
            mob.refresh_bounding_box(recurse_down=True)
            mob.set_width(0.6 * bit_area_width)
            mob.move_to(np.array([bit_area_left + bit_area_width / 2, frame.get_y(), 0]))
        slots = VGroup(VGroup(zero, one) for zero, one in zip(zeros, ones))
        white_slots = slots[:n_white]
        yellow_slots = slots[n_white:]
        yellow_slots.set_color(YELLOW)
        bits = slots

        rng = np.random.default_rng(0)
        for slot in slots:
            slot.state = int(rng.integers(0, 2))
            slot.revealed = False
            slot.set_opacity(0)

        def show_slot(slot):
            slot[0].set_opacity(1 - slot.state)
            slot[1].set_opacity(slot.state)

        def randomize_bits():
            for slot in slots:
                if slot.revealed:
                    slot.state = int(rng.integers(0, 2))
                    show_slot(slot)

        flip_state = dict(time=0)

        def update_bits(mob, dt):
            flip_state["time"] += dt
            if flip_state["time"] > 0.1:
                flip_state["time"] = 0
                randomize_bits()

        def get_arrival(source, slot):
            starts = []
            ends = []
            for glyph in slot:
                start = source.copy()
                end = glyph.copy().set_opacity(1)
                start.align_data_and_family(end)
                starts.append(start)
                ends.append(end)

            def update(mob, alpha):
                mob.become(starts[slot.state])
                mob.interpolate(starts[slot.state], ends[slot.state], alpha)
                if alpha >= 1:
                    mob.set_opacity(0)
                    if not slot.revealed:
                        slot.revealed = True
                        show_slot(slot)

            return UpdateFromAlphaFunc(source.copy(), update)

        def get_arrivals(sources, targets):
            n = max(len(sources), len(targets))
            return [
                get_arrival(sources[k * len(sources) // n], targets[k * len(targets) // n])
                for k in range(n)
            ]

        white_arrivals = get_arrivals(paragraph[:n_first], white_slots)
        yellow_arrivals = get_arrivals(paragraph[n_first:], yellow_slots[:1])
        bits.add_updater(update_bits)
        self.add(bits)
        self.play(
            LaggedStart(*white_arrivals, lag_ratio=0.05, run_time=2),
            AnimationGroup(*yellow_arrivals, run_time=2),
        )
        self.remove(*(anim.mobject for anim in [*white_arrivals, *yellow_arrivals]))
        self.wait(3.8)

        # Fill out the yellow row
        for slot in yellow_slots[1:]:
            slot.revealed = True
            show_slot(slot)
            self.wait(0.13)
        self.wait(8)


class InitialConstitutionTokens(InitialConstitutionExample):
    corpus_chars = 5_000_000
    encode_time = 10
    token_gap = 0.8

    def construct(self):
        self.skip_animations = True
        super().construct()

    def turn_text_into_bits(self, paragraph, n_first, arrow):
        # Encode the text token by token
        self.skip_animations = False
        frame = self.frame
        frame_width = frame.get_width()
        frame_height = frame.get_height()
        text = " ".join("""
            We the People of the United States,
            in Order to form a more perfect Union,
            establish Justice, insure domestic Tranquility,
            provide for the common defence,
            promote the general Welfare,
            and secure the Blessings of Liberty to ourselves and our Posterity,
            do ordain and establish this Constitution for the United States of America.
        """.split())
        pieces, token_codes = self.get_token_data(text)

        glyph_ranges = []
        glyph_index = 0
        for piece in pieces:
            n_glyphs = len("".join(piece.split()))
            glyph_ranges.append((glyph_index, glyph_index + n_glyphs))
            glyph_index += n_glyphs
        if glyph_index != len(paragraph):
            raise ValueError("Token pieces do not line up with the paragraph glyphs")

        # Lay out the bits
        all_bits = "".join(token_codes)
        n_bits = len(all_bits)
        area_left = arrow.get_right()[0] + 0.04 * frame_width
        area_right = frame.get_right()[0] - 0.04 * frame_width
        area_width = area_right - area_left
        area_height = 0.68 * frame_height
        probe = Text("0000000000", font="Consolas")
        advance = (probe[-1].get_x() - probe[0].get_x()) / 9
        line_ratio = 1.6 * probe.get_height() / advance
        gap = self.token_gap
        code_lengths = [len(code) for code in token_codes]

        token_starts = set()
        bit_token_index = []
        for token_index, length in enumerate(code_lengths):
            token_starts.add(len(bit_token_index))
            bit_token_index.extend([token_index] * length)

        per_row = 16
        while math.ceil(n_bits / per_row) * line_ratio * area_width / per_row > area_height:
            per_row += 1
        n_rows = math.ceil(n_bits / per_row)

        bit_lines = VGroup()
        row_gap_counts = []
        for row in range(n_rows):
            line = Text(all_bits[row * per_row:(row + 1) * per_row], font="Consolas")
            gap_counts = []
            n_gaps = 0
            for k in range(len(line)):
                if k > 0 and row * per_row + k in token_starts:
                    n_gaps += 1
                gap_counts.append(n_gaps)
            row_gap_counts.append(gap_counts)
            bit_lines.add(line)

        def get_natural_width(line, gap_counts):
            return line.get_width() + gap_counts[-1] * gap * advance

        full_rows = [row for row, line in enumerate(bit_lines) if len(line) == per_row]
        justified_width = max((get_natural_width(bit_lines[row], row_gap_counts[row]) for row in full_rows), default=0)
        for row, (line, gap_counts) in enumerate(zip(bit_lines, row_gap_counts)):
            extra = justified_width - get_natural_width(line, gap_counts) if row in full_rows else 0
            n_gaps = gap_counts[-1]
            for k, (glyph, count) in enumerate(zip(line, gap_counts)):
                shift = count * gap * advance
                if n_gaps > 0:
                    shift += count * extra / n_gaps
                elif len(line) > 1:
                    shift += k * extra / (len(line) - 1)
                glyph.shift(shift * RIGHT)
            line.refresh_bounding_box(recurse_down=True)
        line_step = line_ratio * advance
        for row, line in enumerate(bit_lines):
            line.move_to(np.array([0, -row * line_step, 0]), DL)
        bit_lines.refresh_bounding_box(recurse_down=True)
        bit_scale = min(area_width / bit_lines.get_width(), area_height / bit_lines.get_height())
        bit_lines.scale(bit_scale)
        bit_lines.move_to(np.array([area_left, frame.get_y(), 0]), LEFT)

        bit_glyphs = [glyph for line in bit_lines for glyph in line]
        token_bit_glyphs = [VGroup() for _ in token_codes]
        for glyph, token_index in zip(bit_glyphs, bit_token_index):
            token_bit_glyphs[token_index].add(glyph)
        bit_block = VGroup(*token_bit_glyphs)
        bit_block.set_color(WHITE)
        paragraph.set_color(WHITE)
        paragraph.set_opacity(0.1)
        paragraph.shift(UP * 0.5)
        bit_lines.align_to(paragraph, UP)

        # Encode one token at a time
        step_time = self.encode_time / len(token_codes)
        previous = None
        for (g0, g1), token_bits in zip(glyph_ranges, token_bit_glyphs):
            if previous is not None:
                previous.set_color(WHITE)
            paragraph[g0:g1].set_opacity(1)
            current = VGroup(paragraph[g0:g1], token_bits)
            current.set_color(YELLOW)
            self.add(token_bits)
            previous = current
            self.wait(step_time)
        previous.set_color(WHITE)
        self.remove(*token_bit_glyphs)
        self.add(bit_block)

        # Show the total number of bits
        count_label = Text(f"{n_bits:,} bits", font_size=48 * frame_height / FRAME_HEIGHT)
        count_label.next_to(bit_block, DOWN, buff=0.05 * frame_height)
        count_label.match_x(bit_block)
        self.play(FadeIn(count_label, shift=0.02 * frame_height * DOWN))
        self.wait()

        # Highlight everything after the first comma
        comma_index = text.index(",")
        piece_starts = np.cumsum([0, *map(len, pieces[:-1])])
        rest_indices = [i for i, start in enumerate(piece_starts) if start > comma_index]
        rest_text = VGroup(*(paragraph[slice(*glyph_ranges[i])] for i in rest_indices))
        rest_bits = VGroup(*(token_bit_glyphs[i] for i in rest_indices))
        self.play(
            rest_text.animate.set_color(YELLOW),
            rest_bits.animate.set_color(YELLOW),
        )
        self.wait()

        # Compress the rest into a single bit
        last_white_glyph = token_bit_glyphs[rest_indices[0] - 1][-1]
        bit_position = last_white_glyph.get_center() + (1 + gap) * advance * bit_scale * RIGHT
        bit_options = []
        for digit in "01":
            option = Text(digit, font="Consolas")
            option.scale(bit_scale)
            option.set_color(YELLOW)
            option.move_to(bit_position)
            bit_options.append(option)
        single_bit = bit_options[0].copy()
        single_bit.set_opacity(0)
        flicker_state = dict(time=0, active=False)

        def flicker(mob, dt):
            if not flicker_state["active"]:
                return
            flicker_state["time"] += dt
            if flicker_state["time"] > 1 / 12:
                flicker_state["time"] = 0
                mob.become(bit_options[np.random.randint(2)])

        rest_glyphs = rest_bits.family_members_with_points()

        def start_flicker():
            if flicker_state["active"]:
                return
            flicker_state["active"] = True
            self.remove(*rest_glyphs)
            single_bit.become(bit_options[np.random.randint(2)])

        new_count = n_bits - sum(code_lengths[i] for i in rest_indices) + 1
        count_font_size = 48 * frame_height / FRAME_HEIGHT
        ref_height = count_label[-4].get_height()

        def get_count_text(string):
            mob = Text(string, font_size=count_font_size)
            mob.scale(ref_height / mob[-5].get_height())
            return mob

        final_label = get_count_text(f"{new_count:,} bits?")
        final_label.set_color(TEAL)
        kept_bits = VGroup(*(token_bit_glyphs[i] for i in range(rest_indices[0])), single_bit)
        final_label.next_to(kept_bits, DOWN, buff=0.05 * frame_height)
        final_label.match_x(kept_bits)
        start_anchor = np.array([count_label.get_left()[0], count_label[-4].get_bottom()[1], 0])
        end_anchor = np.array([final_label.get_left()[0], final_label[-5].get_bottom()[1], 0])
        compress_time = 1.5
        lag = 0.5
        count_delay = 0.25

        def update_count(mob, alpha):
            elapsed = alpha * (count_delay + compress_time)
            if elapsed >= lag * (len(rest_glyphs) - 1) / len(rest_glyphs) + compress_time - lag:
                start_flicker()
            t = clip((elapsed - count_delay) / compress_time, 0, 1)
            count = int(round(interpolate(n_bits, new_count, t)))
            new_mob = get_count_text(f"{count:,} bits?")
            new_mob.set_color(interpolate_color(WHITE, TEAL, t))
            new_mob[-1].set_opacity(clip((t - 0.4) / 0.4, 0, 1))
            anchor = interpolate(start_anchor, end_anchor, smooth(t))
            new_mob.shift(anchor - np.array([new_mob.get_left()[0], new_mob[-5].get_bottom()[1], 0]))
            mob.become(new_mob)

        single_bit.add_updater(flicker)
        self.add(single_bit)
        self.play(
            *(
                Transform(
                    glyph,
                    bit_options[0].copy(),
                    time_span=(lag * i / len(rest_glyphs), lag * i / len(rest_glyphs) + compress_time - lag),
                )
                for i, glyph in enumerate(rest_glyphs)
            ),
            UpdateFromAlphaFunc(count_label, update_count, run_time=count_delay + compress_time, rate_func=linear),
        )
        start_flicker()
        bit_block.remove(*rest_bits)
        self.remove(*rest_bits)
        self.remove(count_label)
        self.add(final_label)
        self.wait(1.2)

        # Add a handful more flickering bits
        def get_flicker_updater(center):
            state = dict(time=0)

            def update(mob, dt):
                state["time"] += dt
                if state["time"] > 1 / 12:
                    state["time"] = 0
                    mob.become(bit_options[np.random.randint(2)].copy().move_to(center))

            return update

        def set_count(count):
            new_mob = get_count_text(f"{count:,} bits?")
            new_mob.set_color(TEAL)
            new_mob.shift(np.array([0, final_label[-5].get_bottom()[1] - new_mob[-5].get_bottom()[1], 0]))
            new_mob.match_x(final_label)
            final_label.become(new_mob)

        shown_count = new_count
        step = advance * bit_scale
        row_left = bit_lines[0][0].get_x()
        row_right = max(line[-1].get_x() for line in bit_lines)
        position = bit_position.copy()
        kept_bottom = kept_bits.get_bottom()[1]
        for _ in range(6):
            position = position + step * RIGHT
            if position[0] > row_right + 0.5 * step:
                position = np.array([row_left, position[1] - line_step * bit_scale, 0])
            extra_bit = bit_options[np.random.randint(2)].copy().move_to(position)
            extra_bit.add_updater(get_flicker_updater(position.copy()))
            self.add(extra_bit)
            shown_count += 1
            set_count(shown_count)
            overlap = (kept_bottom - extra_bit.get_bottom()[1])
            if overlap > 0:
                final_label.shift(overlap * DOWN)
                kept_bottom -= overlap
            self.wait(0.08)
        self.wait(10)

    def get_token_data(self, text):
        import hashlib
        import json
        import os

        key = json.dumps([text, self.corpus_chars])
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"qwen_token_huffman_{digest}.json")
        if os.path.exists(cache_path):
            with open(cache_path) as fp:
                data = json.load(fp)
            return data["pieces"], data["codes"]

        import heapq
        import _2026.cross_entropy.next_char as next_char

        next_char._ensure_qwen_loaded()
        tokenizer = next_char._qwen_tokenizer
        text_ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = [tokenizer.decode([token_id]) for token_id in text_ids]
        if "".join(pieces) != text:
            raise ValueError("The tokens do not decode back to the text")

        corpus = next_char._wiki_char_text()[:self.corpus_chars]
        chunk = 100_000
        corpus_ids = []
        for i in range(0, len(corpus), chunk):
            corpus_ids.extend(tokenizer.encode(corpus[i:i + chunk], add_special_tokens=False))
        vocab_size = max(len(tokenizer), max(corpus_ids) + 1, max(text_ids) + 1)
        counts = np.bincount(np.array(corpus_ids), minlength=vocab_size) + 1

        parents = [-1] * (2 * vocab_size - 1)
        branch_bits = [0] * (2 * vocab_size - 1)
        heap = [(int(count), index) for index, count in enumerate(counts)]
        heapq.heapify(heap)
        next_index = vocab_size
        while len(heap) > 1:
            c0, i0 = heapq.heappop(heap)
            c1, i1 = heapq.heappop(heap)
            parents[i0], branch_bits[i0] = next_index, 0
            parents[i1], branch_bits[i1] = next_index, 1
            heapq.heappush(heap, (c0 + c1, next_index))
            next_index += 1

        def get_code(index):
            bits = []
            while parents[index] != -1:
                bits.append(str(branch_bits[index]))
                index = parents[index]
            return "".join(reversed(bits))

        codes = [get_code(token_id) for token_id in text_ids]
        with open(cache_path, "w") as fp:
            json.dump(dict(pieces=pieces, codes=codes), fp)
        return pieces, codes


class CharacterCodeScene(InteractiveScene):
    title = "Code"
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,'!?"
    chars_per_second = 22
    bits_per_line = 56
    bit_colors = (WHITE, GREY_C)
    table_color = TEAL
    text = " ".join("""
        We the People of the United States,
        in Order to form a more perfect Union,
        establish Justice, insure domestic Tranquility,
        provide for the common defence,
        promote the general Welfare,
        and secure the Blessings of Liberty to ourselves and our Posterity,
        do ordain and establish this Constitution for the United States of America.
    """.split())
    text_font_size = 24
    bit_font_size = 20

    def get_codes(self):
        raise NotImplementedError

    def construct(self):
        # Set up the code table
        codes = self.get_codes()
        alphabet = self.alphabet
        text = self.text

        columns = [
            [char for char in alphabet if char.islower()],
            [char for char in alphabet if char.isupper()],
            [char for char in alphabet if not char.isalpha()],
        ]
        n_rows = max(len(column) for column in columns)
        row_step = 6.4 / (n_rows - 1)
        col_step = 2.1
        row_by_char = dict()
        for col, column in enumerate(columns):
            for row, char in enumerate(column):
                baseline = 2.88 - row * row_step
                char_text = Text("x" + ("_" if char == " " else char), font_size=19)
                char_text.shift((baseline - char_text[0].get_bottom()[1]) * UP)
                char_mob = char_text[1]
                char_mob.set_x(col * col_step)
                code_mob = Text(codes[char], font="Consolas", font_size=20)
                code_mob.move_to(np.array([col * col_step + 0.3, 0, 0]), LEFT)
                code_mob.shift((baseline - code_mob.get_bottom()[1]) * UP)
                row_by_char[char] = VGroup(char_mob, code_mob)
        rows = VGroup(*(row_by_char[char] for char in alphabet))
        rows.set_color(self.table_color)
        rows.set_x((-FRAME_WIDTH / 2 - 0.9) / 2)

        title = Text(self.title, font_size=40)
        title.move_to(np.array([rows.get_x(), 3.55, 0]))
        divider = Line(4 * UP, 4 * DOWN).set_stroke(GREY_B, 1)
        divider.set_x(-0.9)
        self.add(title, divider, rows)
        self.codeword_group = VGroup(title, divider, rows)

        # Set up the text and bits
        right_center = (divider.get_x() + FRAME_WIDTH / 2) / 2
        right_width = 7.0
        lines = []
        current = []
        for word in text.split():
            if current and Text(" ".join([*current, word]), font_size=self.text_font_size).get_width() > right_width:
                lines.append(" ".join(current))
                current = []
            current.append(word)
        lines.append(" ".join(current))
        text_mob = Text("\n".join(lines), font_size=self.text_font_size, alignment="LEFT")
        text_mob.move_to(np.array([right_center, 3.6, 0]), UP)
        glyph_counts = [0]
        for char in text:
            glyph_counts.append(glyph_counts[-1] + (0 if char.isspace() else 1))

        arrow = Arrow(0.4 * UP, 0.4 * DOWN, buff=0, thickness=4)
        arrow.move_to(np.array([right_center, text_mob.get_bottom()[1] - 0.6, 0]))

        bit_string = "".join(codes[char] for char in text)
        bit_char_index = [index for index, char in enumerate(text) for _ in codes[char]]
        bit_ends = [0]
        for char in text:
            bit_ends.append(bit_ends[-1] + len(codes[char]))
        bit_lines = VGroup(
            Text(bit_string[i:i + self.bits_per_line], font="Consolas", font_size=self.bit_font_size)
            for i in range(0, len(bit_string), self.bits_per_line)
        )
        line_step = 1.6 * bit_lines[0].get_height()
        bits_top = arrow.get_bottom()[1] - 0.3
        if bit_lines[0].get_width() > right_width:
            line_step *= right_width / bit_lines[0].get_width()
            bit_lines.scale(right_width / bit_lines[0].get_width())
        bits_left = right_center - bit_lines[0].get_width() / 2
        for i, line in enumerate(bit_lines):
            line.move_to(np.array([bits_left, bits_top - i * line_step, 0]), UL)
        bit_glyphs = [glyph for line in bit_lines for glyph in line]
        for glyph, char_index in zip(bit_glyphs, bit_char_index):
            glyph.set_color(self.bit_colors[char_index % 2])
        glyph_lines = [i for i, line in enumerate(bit_lines) for _ in line]
        bit_count = Integer(0, font_size=30)
        bit_label = Text("bits").match_height(bit_count)
        count_group = VGroup(bit_count, bit_label)
        count_group.arrange(RIGHT, buff=0.15, aligned_edge=DOWN)
        count_group.move_to(np.array([right_center, -FRAME_HEIGHT / 2 + 0.45, 0]))
        count_baseline = bit_count[0].get_bottom()[1]
        bits_bottom = count_group.get_top()[1] + 0.3
        max_lines = int((bits_top - bits_bottom) / line_step)

        char_tracker = ValueTracker(0)
        scroll = dict(offset=0.0)
        text_display = VGroup()
        bits_display = VGroup()

        def update_text(mob):
            n_chars = int(char_tracker.get_value())
            mob.set_submobjects(list(text_mob[:glyph_counts[n_chars]]))

        def update_bits(mob, dt):
            n_chars = int(char_tracker.get_value())
            n_bits = bit_ends[n_chars]
            n_lines = math.ceil(n_bits / self.bits_per_line)
            target = max(n_lines - max_lines, 0) * line_step
            new_offset = scroll["offset"] + (target - scroll["offset"]) * min(1, 8 * dt)
            bit_lines.shift((new_offset - scroll["offset"]) * UP)
            scroll["offset"] = new_offset
            first_line = int(new_offset / line_step)
            visible = []
            for glyph, line_index in zip(bit_glyphs[:n_bits], glyph_lines[:n_bits]):
                if line_index >= first_line:
                    visible.append(glyph)
            for line in bit_lines[first_line:first_line + 2]:
                line.set_opacity(clip((bits_top + 0.5 * line_step - line.get_y()) / line_step, 0, 1))
            mob.set_submobjects(visible)
            bit_count.set_value(n_bits)
            bit_count.shift((count_baseline - bit_count[0].get_bottom()[1]) * UP)
            bit_label.next_to(bit_count, RIGHT, buff=0.15)
            bit_label.shift((count_baseline - bit_label[0].get_bottom()[1]) * UP)
            count_group.set_x(right_center)

        text_display.add_updater(update_text)
        bits_display.add_updater(update_bits)
        self.add(text_display, bits_display, count_group, arrow)
        self.text_display = text_display
        self.bits_display = bits_display
        self.text_to_bits_arrow = arrow
        self.count_group = count_group

        # Encode the text
        def get_highlight(char_index):
            row = rows[alphabet.index(text[char_index])]
            return SurroundingRectangle(row, buff=0.05).set_stroke(YELLOW, 2)

        def update_highlight(mob):
            n_chars = int(char_tracker.get_value())
            mob.become(get_highlight(max(n_chars - 1, 0)))
            mob.set_stroke(opacity=float(n_chars > 0))

        highlight = get_highlight(0)
        highlight.add_updater(update_highlight)
        self.add(highlight)
        for n_chars in range(1, len(text) + 1):
            char_tracker.set_value(n_chars)
            self.wait(1 / self.chars_per_second)
        highlight.clear_updaters()
        self.play(FadeOut(highlight))
        self.wait(3)


class ASCIIEncoding(CharacterCodeScene):
    title = "ASCII"

    def get_codes(self):
        return {char: format(ord(char), "08b") for char in self.alphabet}


class HuffmanEncoding(CharacterCodeScene):
    title = "Huffman code"
    lower_frequencies = dict(
        e=12.70, t=9.06, a=8.17, o=7.51, i=6.97, n=6.75, s=6.33, h=6.09, r=5.99,
        d=4.25, l=4.03, c=2.78, u=2.76, m=2.41, w=2.36, f=2.23, g=2.02, y=1.97,
        p=1.93, b=1.29, v=0.98, k=0.77, j=0.15, x=0.15, q=0.095, z=0.074,
    )
    upper_frequencies = dict(
        t=16.0, a=11.7, s=7.8, o=7.6, i=7.3, w=5.5, c=5.2, b=4.4, h=4.2, p=4.0,
        f=4.0, m=3.8, d=3.2, r=2.8, e=2.8, l=2.4, n=2.3, g=1.6, u=1.2, v=0.8,
        y=0.8, j=0.6, k=0.6, q=0.2, x=0.05, z=0.05,
    )
    other_frequencies = {" ": 0.18, ".": 0.0065, ",": 0.0061, "'": 0.0024, "!": 0.0003, "?": 0.0006}
    lowercase_share = 0.76
    uppercase_share = 0.025

    def get_codes(self):
        import heapq

        lower_total = sum(self.lower_frequencies.values())
        upper_total = sum(self.upper_frequencies.values())
        frequencies = dict(self.other_frequencies)
        for char, value in self.lower_frequencies.items():
            frequencies[char] = self.lowercase_share * value / lower_total
            frequencies[char.upper()] = self.uppercase_share * self.upper_frequencies[char] / upper_total

        codes = {char: "" for char in self.alphabet}
        groups = {index: [char] for index, char in enumerate(self.alphabet)}
        heap = [(frequencies[char], index) for index, char in enumerate(self.alphabet)]
        heapq.heapify(heap)
        next_index = len(heap)
        while len(heap) > 1:
            p0, i0 = heapq.heappop(heap)
            p1, i1 = heapq.heappop(heap)
            for char in groups[i0]:
                codes[char] = "0" + codes[char]
            for char in groups[i1]:
                codes[char] = "1" + codes[char]
            groups[next_index] = groups.pop(i0) + groups.pop(i1)
            heapq.heappush(heap, (p0 + p1, next_index))
            next_index += 1
        return codes


class AnyDataType(InteractiveScene):
    image_file = "images_and_videos/shannon.jpg"
    video_file = "images_and_videos/klein_bottle.mp4"
    item_height = 1.3
    item_x = -4.6
    bits_left = -0.2
    row_spacing = 1.8
    n_bits = 30
    bit_font_size = 30

    def construct(self):
        # Build the data types
        items = Group(
            self.get_text_item(),
            self.get_image_item(),
            self.get_video_item(),
            self.get_wave_item(),
        )
        for i, item in enumerate(items):
            item.move_to(np.array([self.item_x, (1.5 - i) * self.row_spacing, 0]))

        # Build the bits and arrows
        rng = np.random.default_rng(1)
        bit_strings = VGroup()
        arrows = VGroup()
        arrow_start_x = items[0].get_right()[0] + 0.3
        arrow_end_x = self.bits_left - 0.3
        for item in items:
            bit_string = "".join(rng.choice(["0", "1"], self.n_bits)) + "..."
            bits = Text(bit_string, font="Consolas", font_size=self.bit_font_size)
            bits.move_to(np.array([self.bits_left, item.get_y(), 0]), LEFT)
            arrow = Arrow(
                np.array([arrow_start_x, item.get_y(), 0]),
                np.array([arrow_end_x, item.get_y(), 0]),
                buff=0,
            )
            arrow.set_color(GREY)
            bit_strings.add(bits)
            arrows.add(arrow)

        # Show the data types
        self.play(LaggedStartMap(FadeIn, items, shift=0.25 * RIGHT, lag_ratio=0.25))
        self.wait()

        # Convert everything to bits
        for item, arrow, bits in zip(items, arrows, bit_strings):
            if isinstance(item, VMobject):
                self.play(
                    GrowArrow(arrow, run_time=0.8),
                    TransformFromCopy(item, bits, lag_ratio=0.03, run_time=1.3)
                )
                continue
            lag_ratio = 0.03
            total_time = 1.3
            piece_time = total_time / (1 + lag_ratio * (len(bits) - 1))
            self.play(
                GrowArrow(arrow, run_time=0.8),
                *(
                    FadeTransform(
                        item.copy(),
                        glyph,
                        time_span=(i * lag_ratio * piece_time, i * lag_ratio * piece_time + piece_time),
                    )
                    for i, glyph in enumerate(bits)
                ),
            )
        self.wait(3)

    def get_text_item(self):
        text = Text("To be, or not to be,\nthat is the question", font_size=28)
        text.set_max_width(3.0)
        return text

    def get_image_item(self):
        image = ImageMobject(self.image_file)
        image.set_height(self.item_height)
        border = SurroundingRectangle(image, buff=0)
        border.set_stroke(WHITE, 2)
        return Group(image, border)

    def get_video_item(self):
        video = VideoMobject(self.video_file, height=self.item_height, loop=True)
        video.play_from(0)
        border = SurroundingRectangle(video, buff=0)
        border.set_stroke(WHITE, 2)
        return Group(video, border)

    def get_wave_item(self):
        rng = np.random.default_rng(3)
        n_bars = 40
        xs = np.linspace(-1.5, 1.5, n_bars)
        envelope = 0.35 + 0.65 * np.exp(-0.8 * xs**2) * (0.75 + 0.25 * np.cos(3 * xs))
        heights = self.item_height * envelope * rng.uniform(0.15, 1.0, n_bars)
        wave = VGroup(*(
            Line(0.5 * height * DOWN, 0.5 * height * UP).shift(x * RIGHT)
            for x, height in zip(xs, heights)
        ))
        wave.set_stroke(BLUE, 4)
        return wave


class NegativeLogExpression(InteractiveScene):
    word = "mathematics"
    n_shown_terms = 5
    log_tex = R"\log"
    font_size = 36
    example_words = [
        "probability", "information", "entropy", "language", "prediction", "compression",
        "shannon", "arithmetic", "theorem", "encoding", "message", "symbol", "channel",
        "algorithm", "geometry", "function", "integer", "decimal",
    ]
    n_examples = 24

    def construct(self):
        # Build the full expression
        fs = self.font_size
        word = self.word
        indices = [*range(self.n_shown_terms), None, len(word) - 1]

        neg_log = Tex(R"-" + self.log_tex, font_size=48)
        lhs_rows = VGroup()
        rhs_rows = VGroup()
        for n, index in enumerate(indices):
            if index is None:
                lhs_rows.add(Tex(R"\vdots", font_size=fs))
                rhs_rows.add(Tex(R"\vdots", font_size=fs))
                continue
            is_last = n == len(indices) - 1
            lhs_row = VGroup(self.get_prob_tex(word, index))
            if not is_last:
                lhs_row.add(Tex(R"\times", font_size=fs))
            lhs_row.arrange(RIGHT, buff=0.15)
            lhs_rows.add(lhs_row)
            rhs_rows.add(self.get_log_row(word, index, plus=not is_last))
        lhs_rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lhs_rows[self.n_shown_terms].match_x(lhs_rows[0][0])

        lparen = Tex(R"\Bigg(", font_size=fs)
        rparen = Tex(R"\Bigg)", font_size=fs)
        for paren in (lparen, rparen):
            paren.stretch_to_fit_height(lhs_rows.get_height() + 0.4)
            paren.match_y(lhs_rows)
        lparen.next_to(lhs_rows, LEFT, buff=0.15)
        rparen.next_to(lhs_rows, RIGHT, buff=0.15)
        neg_log.next_to(lparen, LEFT, buff=0.15)
        equals = Tex("=", font_size=48)
        equals.next_to(rparen, RIGHT, buff=0.4)
        for lhs_row, rhs_row in zip(lhs_rows, rhs_rows):
            rhs_row.match_y(lhs_row)
        for rhs_row in rhs_rows:
            rhs_row.move_to(np.array([equals.get_right()[0] + 0.4, rhs_row.get_y(), 0]), LEFT)
        rhs_rows[self.n_shown_terms].match_x(rhs_rows[0][2])

        lhs = VGroup(neg_log, lparen, lhs_rows, rparen)
        full = VGroup(lhs, equals, rhs_rows)
        full.center()
        if full.get_width() > FRAME_WIDTH - 1:
            full.set_width(FRAME_WIDTH - 1)
        lhs_final = lhs.get_center().copy()

        # Show the negative log of the whole word
        intro = Tex(R"-" + self.log_tex + R"(P(\text{" + word + R"}))", font_size=48)
        n_log = len(Tex(R"-" + self.log_tex, font_size=48))
        self.play(Write(intro))
        self.wait()

        # Expand the probability as a product
        lhs.center()
        intro_p = intro[n_log + 1]
        intro_open = intro[n_log + 2]
        intro_letters = intro[n_log + 3:n_log + 3 + len(word)]
        intro_close = intro[n_log + 3 + len(word)]
        copy_anims = []
        fade_ins = []
        for index, row in zip(indices, lhs_rows):
            if index is None:
                fade_ins.append(row)
                continue
            prob = row[0]
            copy_anims.extend([
                TransformFromCopy(intro_p, prob[0]),
                TransformFromCopy(intro_open, prob[1]),
                TransformFromCopy(intro_letters[index], prob[2]),
                TransformFromCopy(intro_close, prob[-1]),
            ])
            if index > 0:
                fade_ins.append(prob[3])
                copy_anims.extend(
                    TransformFromCopy(intro_letters[j], prob[4 + j])
                    for j in range(index)
                )
            fade_ins.extend(row[1:])
        VGroup(intro_p, intro_open, intro_letters, intro_close).set_opacity(0)
        self.play(
            ReplacementTransform(intro[:n_log], neg_log),
            ReplacementTransform(intro[n_log], lparen),
            ReplacementTransform(intro[-1], rparen),
            *copy_anims,
            FadeIn(VGroup(*fade_ins), time_span=(1, 2)),
            run_time=2,
        )
        self.clear()
        self.add(lhs)
        self.wait()

        # Turn it into a sum of negative logs
        lhs_shift = lhs_final - lhs.get_center()
        move_time = 1.0
        piece_time = 1.0
        row_lag = 0.08
        total_time = row_lag * (len(rhs_rows) - 1) + piece_time

        def get_lhs_offset(alpha):
            return smooth(clip(alpha * total_time / move_time, 0, 1)) * lhs_shift

        lhs_state = dict(offset=np.zeros(3))

        def update_lhs(mob, alpha):
            offset = get_lhs_offset(alpha)
            mob.shift(offset - lhs_state["offset"])
            lhs_state["offset"] = offset

        def get_follow_animation(source, target, start_time):
            start = source.copy()
            end = target.copy()
            start.align_data_and_family(end)
            mover = start.copy()
            if hasattr(mover, "turn_off_interpolation_skip"):
                mover.turn_off_interpolation_skip()

            def update(mob, alpha):
                t = clip((alpha * total_time - start_time) / piece_time, 0, 1)
                moved_start = start.copy().shift(get_lhs_offset(alpha))
                for sm, sm1, sm2 in zip(mob.get_family(), moved_start.get_family(), end.get_family()):
                    sm.interpolate(sm1, sm2, smooth(t))

            return mover, UpdateFromAlphaFunc(mover, update, run_time=total_time, rate_func=linear)

        movers = []
        row_anims = []
        for n, (lhs_row, rhs_row) in enumerate(zip(lhs_rows, rhs_rows)):
            start_time = row_lag * n
            if isinstance(rhs_row, Tex):
                pairs = [(lhs_row, rhs_row)]
            else:
                pairs = [(neg_log, rhs_row[0]), (lhs_row[0], rhs_row[2])]
                row_anims.append(FadeIn(
                    VGroup(rhs_row[1], rhs_row[3], *rhs_row[4:]),
                    time_span=(start_time + 0.3 * piece_time, start_time + piece_time),
                ))
            for source, target in pairs:
                mover, anim = get_follow_animation(source, target, start_time)
                movers.append(mover)
                row_anims.append(anim)
        self.play(
            UpdateFromAlphaFunc(lhs, update_lhs, run_time=total_time, rate_func=linear),
            Write(equals, time_span=(0.2, 1.0)),
            *row_anims,
        )
        self.remove(*movers)
        self.clear()
        self.add(lhs, equals, rhs_rows)
        self.wait(2)

        # Focus on a single term
        focus_index = 3
        focus = rhs_rows[focus_index]
        others = VGroup(lhs, equals, *(row for row in rhs_rows if row is not focus))
        plus = focus[4:]
        self.play(
            FadeOut(VGroup(others, plus)),
            focus[:-1].animate(run_time=2).set_height(0.7).center()
        )
        focus = focus[:-1]
        self.wait()

        # Cycle through other single character predictions
        rng = np.random.default_rng(2)
        shown = focus
        for _ in range(self.n_examples):
            example_word = self.example_words[rng.integers(len(self.example_words))]
            index = int(rng.integers(len(example_word)))
            example = self.get_log_row(example_word, index, plus=False).match_height(shown).align_to(shown, LEFT)
            self.remove(shown)
            self.add(example)
            shown = example
            self.wait(1)
        self.wait()

    def get_prob_tex(self, word, index):
        char = word[index]
        if index == 0:
            return Tex(R"P(\text{" + char + R"})", font_size=self.font_size)
        return Tex(R"P(\text{" + char + R"} \mid \text{" + word[:index] + R"})", font_size=self.font_size)

    def get_log_row(self, word, index, plus=True):
        fs = self.font_size
        row = VGroup(
            Tex(R"-" + self.log_tex, font_size=fs),
            Tex("(", font_size=fs),
            self.get_prob_tex(word, index),
            Tex(")", font_size=fs),
        )
        if plus:
            row.add(Tex("+", font_size=fs))
        row.arrange(RIGHT, buff=0.08)
        if plus:
            row[-1].shift(0.12 * RIGHT)
        return row


class CompressionIsPrediction(InteractiveScene):
    passage_lines = ["Mathematics is a field of", " knowledge concerned with", " abstract concepts such as"]
    featured_token = " numbers"
    qwen_start_text = "\n"
    segment_min_prob = 0.0005
    candidate_min_prob = 0.002
    max_candidates = 25
    n_before_brace = 10
    n_before_diagram = 2
    n_low_examples = 5
    delta_example_rank = 2
    slow_example_time = 0.9
    fill_time = 10
    token_time = 0.3
    token_lag_ratio = 0.15
    bit_lag_ratio = 0.05
    text_font_size = 40
    bit_font_size = 36
    final_video_height = 1.8
    top_buff = 0.3
    shrink_time = 1.5
    bar_width = 12.5
    bar_height = 0.6
    bar_y = -2.0
    start_center_y = 0.3
    label_font_size = 20

    def construct(self):
        passage = "".join(self.passage_lines)
        data = self.get_data(passage)
        pieces = data["pieces"]
        codes = data["codes"]
        base_code = codes[-1]

        # Show the compressor
        video = VideoMobject(
            str(Path(self.file_writer.get_output_file_rootname().parent.parent, "Paul Assets", "compressor.mov")),
            height=0.6 * FRAME_HEIGHT,
            loop=True,
        ).shift(DOWN * 0.7)
        video.play_from(0)
        title = Text("Compressor", font_size=70)
        title.set_color(TEAL)
        title.next_to(video, UP, buff=0.3)
        self.play(FadeIn(video), Write(title))

        # Lay out the passage, the arrow and the bits
        compressor = Group(video, title)
        video_scale = self.final_video_height / video.get_height()
        video_center = video.get_center().copy()
        final_video_width = video.get_width() * video_scale
        scaled_top = video_center[1] + (compressor.get_top()[1] - video_center[1]) * video_scale
        compressor_shift = np.array([-video_center[0], FRAME_HEIGHT / 2 - self.top_buff - scaled_top, 0])
        arrow_y = video_center[1] + compressor_shift[1]

        arrow = Arrow(LEFT * 2, RIGHT * 2)
        arrow.set_color(GREY)
        arrow.shift(arrow_y * UP)

        text_left = -FRAME_WIDTH / 2 + 0.3
        text_right = arrow.get_left()[0] - 0.3
        lines = VGroup()
        top_offset = 0.375 * (len(self.passage_lines) - 1)
        for i, line in enumerate(self.passage_lines):
            glyphs = self.get_glyphs(line, self.text_font_size)
            glyphs.shift(np.array([-glyphs.get_left()[0], top_offset - 0.75 * i, 0]))
            lines.add(glyphs)
        text_scale = (text_right - text_left) / lines.get_width()
        lines.scale(text_scale, about_point=ORIGIN)
        self.bit_line_step = 0.75 * text_scale
        self.first_line_y = arrow_y + top_offset * text_scale
        lines.shift(np.array([text_left - lines.get_left()[0], arrow_y, 0]))

        top_layout_top = FRAME_HEIGHT / 2 - self.top_buff
        block_bottom = self.first_line_y - len(self.passage_lines) * self.bit_line_step - 0.25 * text_scale - 0.9
        start_drop = (top_layout_top + block_bottom) / 2 - self.start_center_y
        compressor_shift[1] -= start_drop
        arrow.shift(start_drop * DOWN)
        lines.shift(start_drop * DOWN)
        self.first_line_y -= start_drop
        all_glyphs = VGroup(*(glyph for line in lines for glyph in line))
        glyph_ranges = []
        n_glyphs = 0
        for piece in pieces:
            count = len("".join(piece.split()))
            glyph_ranges.append((n_glyphs, n_glyphs + count))
            n_glyphs += count
        if n_glyphs != len(all_glyphs):
            raise ValueError("Glyph count does not match the tokens")

        bits_left = arrow.get_right()[0] + 0.3
        probe = self.get_glyphs("00", self.bit_font_size, font="Consolas")
        advance = probe[1].get_x() - probe[0].get_x()
        available = FRAME_WIDTH / 2 - 0.3 - bits_left
        self.bits_per_line = max(1, math.ceil(len(base_code) / 3))
        self.fit_bit_font_size = self.bit_font_size * available / (self.bits_per_line * advance)
        bits_mob = VGroup()
        self.add(bits_mob)

        def show_bits(code, n_old, split=None):
            new_mob = self.get_bit_lines(code, n_old, bits_left, split)
            bits_mob.set_submobjects(list(new_mob))
            return new_mob

        # Shrink the compressor
        self.play(
            compressor.animate(run_time=self.shrink_time).scale(video_scale, about_point=video_center).shift(compressor_shift)
        )

        # Write the passage
        self.add(arrow)
        self.bring_to_back(arrow)
        write_start = 0.5 * self.shrink_time
        write_time = len(pieces) * self.token_time
        base_bits = show_bits(base_code, len(base_code))

        def get_lagged_fades(mobs, lag_ratio):
            piece_time = write_time / (1 + lag_ratio * (len(mobs) - 1))
            return [
                FadeIn(mob, time_span=(
                    write_start + i * lag_ratio * piece_time,
                    write_start + i * lag_ratio * piece_time + piece_time,
                ))
                for i, mob in enumerate(mobs)
            ]

        token_groups = [all_glyphs[g0:g1] for g0, g1 in glyph_ranges]
        self.remove(bits_mob)
        self.play(
            FadeIn(arrow, time_span=(1, 2)),
            *get_lagged_fades(token_groups, self.token_lag_ratio),
            *get_lagged_fades(list(base_bits), self.bit_lag_ratio),
        )
        self.remove(*token_groups, *base_bits)
        self.add(all_glyphs, bits_mob)
        self.wait(2)

        # Build the probability diagram
        segments = data["segments"]
        bar_group = self.get_distribution_bars(segments, data["total"])
        segment_mobs = {seg["id"]: mob for seg, mob in zip(segments, bar_group.segment_mobs)}
        shown_ids = set()

        # Choose example continuations
        rng = np.random.default_rng(4)
        displayable = [seg for seg in segments if self.get_display(seg["token"]) is not None]
        high = [seg for seg in displayable if len(segment_mobs[seg["id"]]) > 1]
        low = [
            seg for seg in displayable
            if len(segment_mobs[seg["id"]]) == 1 and seg["prob"] >= self.candidate_min_prob
        ]
        if not high:
            high = sorted(displayable, key=lambda seg: -seg["prob"])[:1]
        by_prob = sorted(displayable, key=lambda seg: -seg["prob"])
        delta_example = by_prob[min(self.delta_example_rank, len(by_prob) - 1)]
        opening_pool = low if len(low) >= self.n_before_brace - 1 else by_prob[len(high):] or by_prob
        opening = [opening_pool[i] for i in rng.permutation(len(opening_pool))[:self.n_before_brace - 1]]
        later_pool = [seg for seg in high if seg is not by_prob[0] and seg is not delta_example] or high
        if len(later_pool) >= self.n_before_diagram:
            later = [later_pool[i] for i in rng.permutation(len(later_pool))[:self.n_before_diagram]]
        else:
            later = [later_pool[i] for i in rng.integers(len(later_pool), size=self.n_before_diagram)]
        intro_order = [*opening, delta_example, *later]
        high_order = [seg for seg in (high[i] for i in rng.permutation(len(high))) if seg is not intro_order[-1]]
        low_order = [low[i] for i in rng.permutation(len(low))][:self.n_low_examples]
        featured = [seg for seg in displayable if seg["token"] == self.featured_token]
        if featured and featured[0] not in [intro_order[-1], *high_order, *low_order]:
            low_order.insert(int(rng.integers(len(low_order) + 1)), featured[0])
        used_ids = {seg["id"] for seg in [intro_order[-1], *high_order, *low_order]}
        rest_order = [seg for seg in (displayable[i] for i in rng.permutation(len(displayable))) if seg["id"] not in used_ids]

        candidate_mob = VGroup()
        delta_brace = VGroup()
        bar_brace = VGroup()
        above_label = VGroup()
        self.add(candidate_mob, above_label)

        def show_example(seg, show_delta, show_bar):
            code = seg["code"]
            delta = len(code) - len(base_code)
            word = self.get_glyphs(seg["token"].lstrip(" "), self.text_font_size)
            word.scale(text_scale, about_point=ORIGIN)
            word.shift(np.array([
                text_left - word.get_left()[0],
                self.first_line_y - len(self.passage_lines) * self.bit_line_step,
                0,
            ]))
            candidate_mob.set_submobjects(list(word))
            candidate_mob.set_color(YELLOW)
            new_bits = show_bits(code, len(base_code), split=len(base_code))
            if show_delta:
                extra = VGroup(*new_bits.digit_glyphs[len(base_code):])
                label = Tex(R"\Delta = " + str(delta), font_size=36)
                if len(extra) > 0:
                    brace = Brace(extra, DOWN, buff=0.1)
                    label.next_to(brace, DOWN, buff=0.1)
                else:
                    n_prefix_rows = math.ceil(len(base_code) / self.bits_per_line)
                    stand_in = self.get_glyphs("0", self.fit_bit_font_size, font="Consolas")
                    stand_in.shift(np.array([bits_left, self.first_line_y - n_prefix_rows * self.bit_line_step, 0]))
                    brace = Brace(stand_in, DOWN, buff=0.1).set_opacity(0)
                    prefix_bits = VGroup(*new_bits.digit_glyphs[:len(base_code)])
                    label.move_to(np.array([prefix_bits.get_x(), brace.get_y(), 0]))
                delta_brace.set_submobjects([brace, label])
            if show_bar:
                mob = segment_mobs[seg["id"]]
                if seg["id"] not in shown_ids:
                    shown_ids.add(seg["id"])
                    self.add(mob)
                brace = Brace(mob[0], DOWN, buff=0.1)
                label = Tex(R"\approx 2^{-" + str(delta) + "}", font_size=36)
                label.next_to(brace, DOWN, buff=0.1)
                bar_brace.set_submobjects([brace, label])
                if len(mob) == 1:
                    token_label = Text(self.get_display(seg["token"]), font_size=self.label_font_size)
                    token_label.next_to(mob[0], UP, buff=0.1)
                    above_label.set_submobjects([token_label])
                else:
                    above_label.set_submobjects([])

        # Flash through continuations
        index = 0
        for _ in range(self.n_before_brace):
            show_example(intro_order[index], False, False)
            self.wait(self.slow_example_time)
            index += 1
        show_example(intro_order[index - 1], True, False)
        self.play(GrowFromCenter(delta_brace[0]), FadeIn(delta_brace[1], 0.2 * DOWN))
        self.remove(*delta_brace)
        self.add(delta_brace)
        self.wait()
        for _ in range(self.n_before_diagram):
            show_example(intro_order[index], True, False)
            self.wait(self.slow_example_time)
            index += 1

        # Bring in the diagram
        current = intro_order[-1]
        show_example(current, True, True)
        current_mob = segment_mobs[current["id"]]
        self.remove(current_mob, bar_brace)
        lower_content = VGroup(all_glyphs, bits_mob, candidate_mob, delta_brace)
        bar_top = self.bar_y + self.bar_height / 2
        move_up = 1
        self.play(
            Group(compressor, arrow, lower_content).animate.shift(move_up * UP),
            FadeIn(current_mob, shift=UP * 0.2),
            GrowFromCenter(bar_brace[0]),
            FadeIn(bar_brace[1], 0.2 * DOWN),
        )
        self.remove(*bar_brace)
        self.add(bar_brace)
        self.first_line_y += move_up
        self.wait()

        # Tick off the likeliest tokens, then some less likely ones
        for seg in [*high_order, *low_order]:
            show_example(seg, True, True)
            self.wait(self.slow_example_time)

        # Rapidly fill in the rest
        fps = getattr(self.camera, "fps", 30)
        n_frames = max(1, min(len(rest_order), int(self.fill_time * fps)))
        for chunk in np.array_split(np.arange(len(rest_order)), n_frames):
            for i in chunk:
                seg = rest_order[i]
                shown_ids.add(seg["id"])
                self.add(segment_mobs[seg["id"]])
            if len(chunk) > 0:
                show_example(rest_order[chunk[-1]], True, True)
            self.wait(3 / fps)
        self.add(*(mob for seg_id, mob in segment_mobs.items() if seg_id not in shown_ids), bar_group.fillers)
        self.wait(4)

    def get_glyphs(self, string, font_size, font=None):
        kwargs = dict(font_size=font_size)
        if font is not None:
            kwargs["font"] = font
        reference = Text("|", **kwargs)[0].get_height()
        full = Text(f"|{string}|", **kwargs)
        full.scale(reference / full[0].get_height())
        full.shift(-full[0].get_center())
        return VGroup(*full[1:-1])

    def get_bit_lines(self, code, n_old, left_x, split=None):
        parts = [code] if split is None else [code[:split], code[split:]]
        per_line = self.bits_per_line
        rows = []
        for part in parts:
            rows.extend(part[i:i + per_line] for i in range(0, len(part), per_line))
        digit_glyphs = []
        for row_index, chunk in enumerate(rows):
            row = self.get_glyphs(chunk, self.fit_bit_font_size, font="Consolas")
            row.shift(np.array([left_x - row[0].get_left()[0], self.first_line_y - self.bit_line_step * row_index, 0]))
            digit_glyphs.extend(row)
        glyphs = VGroup(*digit_glyphs)
        digits = digit_glyphs
        for i, glyph in enumerate(digits):
            glyph.set_color(YELLOW if i >= n_old else WHITE)
        glyphs.digit_glyphs = digits
        return glyphs

    def get_display(self, token):
        display = token.replace(" ", "_")
        if display.strip("_") and all(32 <= ord(char) < 127 for char in display):
            return display
        return None

    def get_distribution_bars(self, segments, total):
        left_x = -self.bar_width / 2
        segment_mobs = []
        fillers = VGroup()
        prev_end = 0.0
        for seg in segments:
            start = seg["start"] / total
            end = (seg["start"] + seg["prob"]) / total
            if start > prev_end + 1e-9:
                filler = Rectangle(self.bar_width * (start - prev_end), self.bar_height)
                filler.move_to(np.array([left_x + self.bar_width * prev_end, self.bar_y, 0]), LEFT)
                fillers.add(filler)
            rect = Rectangle(self.bar_width * (end - start), self.bar_height)
            rect.move_to(np.array([left_x + self.bar_width * start, self.bar_y, 0]), LEFT)
            rect.set_fill(interpolate_color(BLUE_E, TEAL_E, seg["id"] / seg["vocab_size"]), 1)
            rect.set_stroke(WHITE, 1)
            mob = VGroup(rect)
            display = self.get_display(seg["token"])
            if display is not None:
                label = Text(display, font_size=self.label_font_size)
                if label.get_width() < 0.85 * rect.get_width():
                    label.move_to(rect)
                    mob.add(label)
            segment_mobs.append(mob)
            prev_end = end
        if prev_end < 1 - 1e-9:
            filler = Rectangle(self.bar_width * (1 - prev_end), self.bar_height)
            filler.move_to(np.array([left_x + self.bar_width * prev_end, self.bar_y, 0]), LEFT)
            fillers.add(filler)
        fillers.set_fill(BLUE_E, 1)
        fillers.set_stroke(WHITE, 0.5)
        result = VGroup(*segment_mobs, fillers)
        result.segment_mobs = segment_mobs
        result.fillers = fillers
        return result

    def get_code(self, low, high, n_bits):
        while True:
            scale = 2**n_bits
            numer = math.ceil(low * scale)
            if numer < high * scale:
                return (format(numer, "b").zfill(n_bits) if n_bits > 0 else ""), n_bits
            n_bits += 1

    def get_data(self, passage):
        import hashlib
        import json
        import os

        key = json.dumps([self.qwen_start_text, passage, self.segment_min_prob])
        digest = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"compression_prediction_{digest}.json")
        if os.path.exists(cache_path):
            with open(cache_path) as fp:
                return json.load(fp)

        import torch
        import _2026.cross_entropy.next_char as next_char

        next_char._ensure_qwen_loaded()
        tokenizer = next_char._qwen_tokenizer
        model = next_char._qwen_model
        start_ids = tokenizer.encode(self.qwen_start_text, add_special_tokens=False)
        text_ids = tokenizer.encode(passage, add_special_tokens=False)
        pieces = [tokenizer.decode([token_id]) for token_id in text_ids]
        if "".join(pieces) != passage:
            raise ValueError("The tokens do not decode back to the text")

        def get_probs(ids):
            with torch.no_grad():
                logits = model(torch.tensor([start_ids + ids])).logits[0, -1].double()
            return torch.softmax(logits, dim=-1).numpy()

        low = Fraction(0)
        width = Fraction(1)
        codes = [""]
        n_bits = 0
        for i, token_id in enumerate(text_ids):
            probs = get_probs(text_ids[:i])
            total = Fraction(float(probs.sum()))
            low += width * Fraction(float(probs[:token_id].sum())) / total
            width *= Fraction(float(probs[token_id])) / total
            code, n_bits = self.get_code(low, low + width, n_bits)
            codes.append(code)

        probs = get_probs(text_ids)
        total = float(probs.sum())
        cum = np.cumsum(probs)
        segments = []
        for token_id in np.nonzero(probs >= self.segment_min_prob)[0]:
            token_id = int(token_id)
            start = float(cum[token_id - 1]) if token_id > 0 else 0.0
            prob = float(probs[token_id])
            seg_low = low + width * Fraction(start) / Fraction(total)
            seg_width = width * Fraction(prob) / Fraction(total)
            code, _ = self.get_code(seg_low, seg_low + seg_width, n_bits)
            segments.append(dict(
                id=token_id, token=tokenizer.decode([token_id]), start=start, prob=prob,
                code=code, vocab_size=len(probs),
            ))

        data = dict(pieces=pieces, codes=codes, segments=segments, total=total)
        with open(cache_path, "w") as fp:
            json.dump(data, fp)
        return data