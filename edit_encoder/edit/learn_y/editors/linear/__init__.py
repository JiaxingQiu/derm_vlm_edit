"""Learned linear map on the frozen embedding."""

from edit_encoder.edit.learn_y.editors._common import LearnYEditor


class LinearEditor(LearnYEditor):
    def __init__(self):
        super().__init__("linear")
