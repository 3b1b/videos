from manim_imports_ext import *


class WriteExpression(InteractiveScene):
    def construct(self):
        self.play(Write(Tex(R"z^2 + c", font_size=96), run_time=3, lag_ratio=0.5))
        self.wait()


class MandelbrotZoom(InteractiveScene):
    def construct(self):
        # Plane and fractal
        frame = self.frame
        plane = ComplexPlane((-3, 2), (-1.5, 1.5))
        plane.set_height(FRAME_HEIGHT)
        plane.set_stroke(WHITE, opacity=0.25)

        mandelbrot = MandelbrotFractal(plane, n_steps=300)
        mandelbrot.set_n_steps(300)

        frame_height_exp = ValueTracker(0)
        frame_center = Point()

        def update_frame(frame):
            frame.set_height(FRAME_HEIGHT * np.exp(frame_height_exp.get_value()))
            frame.move_to(frame_center.get_center())

        frame.add_updater(update_frame)

        self.add(mandelbrot, plane)
        self.play(
            frame_center.animate(run_time=5).move_to([0.6799938, 1.9118925, 0.]),
            frame_height_exp.animate(run_time=10).set_value(-8),
        )
        self.wait()
