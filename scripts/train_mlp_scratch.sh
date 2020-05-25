#! /usr/bin/env bash

cd /home/matteo/vikd

source "/home/matteo/anaconda3/etc/profile.d/conda.sh"
conda activate pytorch-latest

for seed in {42..44}; do
  python train.py --arch mlp \
                  --dataset cifar10 \
                  --augmentation \
                  --split 0.2 \
                  --split-seed 42 \
                  --shuffle \
                  --cuda \
                  --workers 4 \
                  --epochs 300 \
                  --batch-size 128 \
                  --lr 0.01 \
                  --lr-step 100 \
                  --lr-decay 0.1 \
                  --weight-decay 5e-4 \
                  --seed $seed \
                  --snapshot-every 10 \
                  --snapshot-all-until 10 \
                  --train-acc &
done
conda deactivate
