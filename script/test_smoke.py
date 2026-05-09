"""AnySplat smoke test: load model on GPU and report parameter count."""

from anysplat.model.model.anysplat import AnySplat
import torch

WEIGHTS_DIR = "/home/3dv_25/shared/hdd_vg/projects/lhjiang/anysplat"


def main() -> None:
    model = AnySplat.from_pretrained(WEIGHTS_DIR).cuda().eval()

    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters())
    dec = sum(p.numel() for p in model.decoder.parameters())
    bytes_total = sum(p.numel() * p.element_size() for p in model.parameters())

    p0 = next(model.parameters())
    print(f"!Total: {total / 1e6:.2f}M params ({bytes_total / 2**30:.3f} GiB)")
    print(f"!Encoder: {enc / 1e6:.2f}M")
    print(f"!Decoder: {dec / 1e6:.2f}M")
    print(f"!Device: {p0.device}, dtype: {p0.dtype}")
    print(f"!CUDA mem: {torch.cuda.memory_allocated() / 2**30:.3f} GiB allocated")


if __name__ == "__main__":
    main()
