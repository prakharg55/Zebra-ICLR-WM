#!/bin/bash

#SBATCH --job-name=sft_train
#SBATCH --mail-user=pg8361@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=02:30:00
#SBATCH --export=ALL
#SBATCH --output=/home/pg8361/zebra/train_sft.log

module purge
module load anaconda3/2024.6

python3 /home/pg8361/zebra/train_sft.py