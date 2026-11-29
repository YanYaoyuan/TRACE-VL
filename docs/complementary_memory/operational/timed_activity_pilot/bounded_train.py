"""Bound the allocator before entering the unchanged scale-training algorithm."""
import os

import torch

from trace_vl.core_vlm.train_endpoint_scale import main

torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
torch.cuda.set_per_process_memory_fraction(.375)
main()
