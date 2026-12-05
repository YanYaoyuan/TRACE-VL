"""Explicit ordered/symmetric native visual-value factories; no LM hooks or cache."""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import native
from .native_recent import NativePathVideoQALoss
from .ordered_visual_adapter import build_adapter

ARMS = ('F', 'T', 'S')
KINDS = {'F': 'none', 'T': 'ordered', 'S': 'symmetric'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OrderedNativeVideoQALoss(NativePathVideoQALoss):
    def __init__(self, backbone, arm, *, answer_end_token_id=None, expected_native_sha256):
        if arm not in ARMS or sha(native.__file__) != expected_native_sha256:
            raise ValueError('ordered factory arm or authenticated native source differs')
        super().__init__(backbone, mode='grid', pool_grid=(4, 4), recent_dense_steps=2,
                         answer_end_token_id=answer_end_token_id)
        self.ordered_arm = arm
        self.native_source_sha256 = expected_native_sha256
        if arm != 'F':
            self.temporal = build_adapter(backbone.hidden, KINDS[arm], device=backbone.device)

    def architecture_config(self):
        base = super().architecture_config()
        module = None if self.ordered_arm == 'F' else self.temporal.architecture_config()
        return {**base, 'architecture': 'native-ordered-visual-continuation-v1',
            'ordered_arm': self.ordered_arm, 'temporal_kind': KINDS[self.ordered_arm],
            'added_parameters': 0 if module is None else module['added_parameters'],
            'trainable_scope': 'LM LoRA only' if module is None else 'LM LoRA plus temporal.down/up FP32',
            'native_source_sha256': self.native_source_sha256,
            'ordered_module': module,
            'adapter_source_sha256': sha(Path(__file__).with_name('ordered_visual_adapter.py')),
            'factory_source_sha256': sha(__file__),
            'active_emitted_pairs': 'max(observed_blocks-3,0)',
            'calibration_context': None, 'new_tokens': 0, 'new_positions': 0,
            'official_protocol_admitted': False, 'method_benefit_established': False}


def make_ordered_qa(backbone, arm, *, answer_end_token_id=None, expected_native_sha256):
    return OrderedNativeVideoQALoss(backbone, arm, answer_end_token_id=answer_end_token_id,
                                   expected_native_sha256=expected_native_sha256)
