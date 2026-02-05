#!/bin/bash

#SBATCH --job-name=0.5cellshare_grpo_train
#SBATCH --mail-user=pg8361@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=04:59:00
#SBATCH --export=ALL
#SBATCH --output=/home/pg8361/zebra/train_grpo_0.5cellshare.log

module purge
module load anaconda3/2024.6

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

srun python3 /home/pg8361/zebra/post_train_grpo.py --cell_share 0.5