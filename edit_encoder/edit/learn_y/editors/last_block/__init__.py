"""Every weight in the last transformer block."""

from edit_encoder.edit.learn_y.editors._common import LearnYEditor


class LastBlockEditor(LearnYEditor):
    def __init__(self):
        super().__init__("last_block")
