from manim_imports_ext import *


class ReactToAddingProbabilities(TeacherStudentsScene):
    def construct(self):
        # Test
        self.remove(self.background)
        morty = self.teacher
        stds = self.students
        screen = self.screen
        for pi in self.pi_creatures:
            pi.body.insert_n_curves(500)

        self.play(LaggedStart(
            stds[2].change("angry", look_at=screen),
            morty.change("guilty"),
            stds[1].change("hesitant", look_at=screen),
            stds[0].change("confused", look_at=screen),
            lag_ratio=0.2
        ))
        self.wait(3)

        # False equation
        eq = Tex(R"p + p + \cdots + p = \text{E.V.}")
        eq.next_to(stds[2].get_corner(UP), UP, MED_LARGE_BUFF)

        self.play(LaggedStart(
            stds[2].change("dance_1", look_at=morty.eyes),
            Write(eq),
            morty.change("tease"),
            stds[1].change("pondering", look_at=eq),
            stds[0].change("pondering", look_at=eq),
            lag_ratio=0.2
        ))
        self.wait(4)
        self.play(
            self.change_students('pondering', 'thinking', 'raise_left_hand', look_at=screen, run_time=3, lag_ratio=0.05),
            FadeOut(eq, 0.25 * DOWN),
        )
        self.wait(4)

        # Show example naive thoughts
        thoughts = VGroup(
            Tex(R"\log(1 + 2 + 3) = \log(1) + \log(2) + \log(3)"),
            Tex(R"(x + y)^p = x^p + y^p \quad \mod p"),
            Tex(R"\int_0^1 \frac{1}{x^x} = \sum_{n=1}^\infty \frac{1}{n^n}"),
        )
        thoughts.scale(0.75)
        thoughts.arrange(DOWN, buff=LARGE_BUFF, aligned_edge=LEFT)
        thoughts.to_corner(UR)

        self.play(
            LaggedStartMap(FadeIn, thoughts, lag_ratio=0.5, shift=0.25 * UP),
            morty.change("raise_right_hand", look_at=thoughts),
            self.change_students('erm', 'confused', 'hesitant', look_at=thoughts),
        )
        self.wait(4)

        # Write linearity of expectations
        loe = VGroup(
            Text("Linearity of Expectations", font_size=60),
            Tex(R"\mathds{E}[X + Y] = \mathds{E}[X] + \mathds{E}[Y]", t2c={"X": BLUE, "Y": YELLOW})
        )
        loe.arrange(DOWN, buff=MED_LARGE_BUFF)
        loe.to_corner(UR).shift(DOWN)

        self.play(
            LaggedStartMap(FadeOut, thoughts, shift=RIGHT, lag_ratio=0.25, run_time=2),
            FadeIn(loe, UP),
            morty.change("speaking", loe),
            self.change_students("thinking", "pondering", "thinking", look_at=loe)
        )
        self.wait(3)


class WriteWordmark(InteractiveScene):
    def construct(self):
        wordmark = SVGMobject("/Users/grant/cs/3Blue1Brown.com/app/pages/talent/fei/wordmark-dark.svg")
        wordmark.sort(lambda p: p[0])
        self.play(Write(wordmark, run_time=3))
        self.wait()


class PatreonScroll(SideScrollEndScreen):
    scroll_time = 25
