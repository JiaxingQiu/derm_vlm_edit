"""LoRA on the last block. The name is ``lora8``, ``lora16``, and so on."""

from edit_encoder.edit.learn_y.editors._common import LearnYEditor


class LoraEditor(LearnYEditor):
    def __init__(self, rank: int = 8):
        if int(rank) < 1:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        super().__init__(f"lora{int(rank)}")
