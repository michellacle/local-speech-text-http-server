"""Throwaway export: can the reference Kokoro weights run through native LibTorch CUDA?"""
import sys

import torch
from kokoro import KModel


class AcousticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = KModel(repo_id="hexgrad/Kokoro-82M")

    def forward(self, ids, style, speed):
        return self.model.forward_with_tokens(ids, style, speed)


with torch.inference_mode():
    acoustic = AcousticModel().cuda().eval()
    for module in acoustic.modules():
        if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
            torch.nn.utils.remove_weight_norm(module)
    inputs = (
        torch.tensor([[0, 50, 83, 56, 0]], device="cuda"),
        torch.zeros((1, 256), device="cuda"),
        torch.tensor(1.0, device="cuda"),
    )
    traced = torch.jit.trace(acoustic, inputs, check_trace=False)
    traced.save(sys.argv[1])
    print("Exported Kokoro weights for a native CUDA smoke test")
