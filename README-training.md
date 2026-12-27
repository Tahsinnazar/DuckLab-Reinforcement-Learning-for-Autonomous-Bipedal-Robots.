# Training and viewing
Extract into microduck_rl. Install research integration ZIP first for custom mode. From project root:
- `bash scripts/research/train.sh baseline 128 500`
- `bash scripts/research/train.sh custom 64 5` (smoke test)
- `bash scripts/research/train.sh custom 128 500` (pilot)
- In second terminal: `bash scripts/research/view.sh custom 4 native` (or baseline, or viser)
- Optional fourth viewer argument: explicit checkpoint path.
- `watch -n 2 nvidia-smi` for GPU monitoring.
W&B uses existing login; prefix training with WANDB_MODE=offline if needed. Viewer is a checkpoint snapshot, restart to refresh. No trained weights included; use your local checkpoints. No custom web dashboard included. Reduce environment count if GPU memory is exhausted.
