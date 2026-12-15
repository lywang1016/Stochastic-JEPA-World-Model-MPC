# Stochastic JEPA World Model and MPC

## Reproduce the results

Run from the repository root on Linux with Python 3.12 and a CUDA GPU. The reference training run used PyTorch `2.15.0+cu132` on an RTX 3090 Ti. Use a CUDA build compatible with your driver. Only the optional comparison requires a C++17 compiler (`g++`). The Pygame viewer requires a desktop session.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python generate_data.py
python train.py --device cuda
python compare.py --device cuda    # Optional
python gui.py --device cuda
```

Training uses K1, five history frames and a ten-step rollout. It stops at 6 epochs (12,288 updates) on the original 24-epoch learning rate schedule. Resume with `python train.py --device cuda --resume`.

Both the comparison and the viewer load `runs/k1/best.pt`. Results go to `runs/comparison/`. Run `python gui.py --device cuda --case 1377` to open a fixed scenario even if you skipped the comparison.

For less GPU memory, add `--micro 8 --chunk 32 --recompute` to training and `--batch 8` to the comparison.
