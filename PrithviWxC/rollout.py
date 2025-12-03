import torch
from contextlib import nullcontext
from torch import Tensor, nn


def _log_gpu(tag: str, device: torch.device | None = None, enabled: bool = False) -> None:
    if not enabled or device is None or device.type != "cuda":
        return
    used = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    print(f"[{tag}] mem used={used:.2f}GB reserved={reserved:.2f}GB")


def rollout_iter(
    nsteps: int,
    model: nn.Module,
    batch: dict[str, Tensor | int | float],
    *,
    use_autocast: bool = False,
    compute_dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    log_memory: bool = False,
) -> Tensor:
    """A helper function for performing autoregressive rollout.

    Args:
        nsteps (int): The number of rollout steps to take
        model (nn.Module): A model.
        batch (dict): A data dictionary common to the Prithvi models.

    Raises:
        ValueError: If the number of steps isn't positive.

    Returns:
        Tensor: the output of the model after nsteps autoregressive iterations.
    """
    if nsteps < 1:
        raise ValueError("'nsteps' shouold be a positive int.")

    base_model = model.module if hasattr(model, "module") else model

    device = device or next(base_model.parameters()).device
    autocast_dtype = compute_dtype if use_autocast else None

    xlast = batch["x"][:, 1].to(device)
    batch["lead_time"] = batch["lead_time"][..., 0].to(device)

    # Save the masking ratio to be restored later
    mask_ratio_tmp = getattr(base_model, "mask_ratio_inputs", None)

    for step in range(nsteps):
        # After first step, turn off masking
        if step > 0 and mask_ratio_tmp is not None:
            base_model.mask_ratio_inputs = 0.0

        batch["static"] = batch["statics"][:, step].to(device)
        batch["climate"] = batch["climates"][:, step].to(device)
        batch["y"] = batch["ys"][:, step].to(device)

        autocast_ctx = (
            torch.autocast(
                device_type="cuda",
                dtype=autocast_dtype or torch.float16,
                enabled=use_autocast and device.type == "cuda",
            )
            if use_autocast
            else nullcontext()
        )
        with autocast_ctx:
            out = model(batch)

        batch["x"] = torch.cat((xlast[:, None], out[:, None]), dim=1)
        xlast = out
        _log_gpu(f"rollout_step_{step}", device, enabled=log_memory)

    # Restore the masking ratio
    if mask_ratio_tmp is not None:
        base_model.mask_ratio_inputs = mask_ratio_tmp

    return xlast
