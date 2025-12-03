from pathlib import Path
path = Path('/mnt/data2/kyo/mamba/envs/Prithvi/lib/python3.10/site-packages/PrithviWxC/rollout.py')
text = path.read_text()
old = "    xlast = batch[\"x\"][:, 1]\n    batch[\"lead_time\"] = batch[\"lead_time\"][..., 0]\n\n    # Save the masking ratio to be restored later\n    mask_ratio_tmp = model.mask_ratio_inputs\n\n    for step in range(nsteps):\n        # After first step, turn off masking\n        if step > 0:\n            model.mask_ratio_inputs = 0.0\n"
new = "    base_model = model.module if hasattr(model, \'module\') else model\n\n    xlast = batch[\'x\'][:, 1]\n    batch[\'lead_time\'] = batch[\'lead_time\'][..., 0]\n\n    # Save the masking ratio to be restored later\n    mask_ratio_tmp = getattr(base_model, \'mask_ratio_inputs\', None)\n\n    for step in range(nsteps):\n        # After first step, turn off masking\n        if step > 0 and mask_ratio_tmp is not None:\n            base_model.mask_ratio_inputs = 0.0\n"
old2 = "    # Restore the masking ratio\n    model.mask_ratio_inputs = mask_ratio_tmp\n\n    return xlast\n"
new2 = "    # Restore the masking ratio\n    if mask_ratio_tmp is not None:\n        base_model.mask_ratio_inputs = mask_ratio_tmp\n\n    return xlast\n"
if old not in text or old2 not in text:
    raise SystemExit('patterns not found')
text = text.replace(old, new, 1)
text = text.replace(old2, new2, 1)
path.write_text(text)
print('patched site-packages rollout.py')
