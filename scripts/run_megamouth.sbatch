#!/usr/bin/env bash
#SBATCH --job-name=megamouth-next-seed
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=megamouth-%j.out

set -euo pipefail
cd "$HOME/gender-bias-hate-speech"
source .venv/bin/activate

python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU visible:', torch.cuda.is_available()); assert torch.cuda.is_available()"
nvidia-smi
python scripts/run_megamouth.py
