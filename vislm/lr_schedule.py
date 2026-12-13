"""LR schedules: linear warmup + cosine decay (nanoGPT/Chinchilla-style default) and WSD (H-Net)."""
import math


def get_lr(step: int, max_lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def get_lr_wsd(step: int, max_steps: int, warmup_frac: float = 0.1, decay_frac: float = 0.2) -> float:
    """Warmup-stable-decay multiplier in [0, 1], as the H-Net paper trains (§3: "10% linear
    warmup and 20% inverse-square-root decay"). The decay is the 1 - sqrt cooldown of Hägele
    et al. (2024), the WSD paper the H-Net paper follows, down to 0 at max_steps."""
    warmup = max(int(warmup_frac * max_steps), 1)
    decay_start = max_steps - int(decay_frac * max_steps)
    if step < warmup:
        return (step + 1) / warmup
    if step < decay_start:
        return 1.0
    return 1.0 - math.sqrt(min((step - decay_start) / max(max_steps - decay_start, 1), 1.0))
