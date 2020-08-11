#! /usr/bin/env bash

cd /home/matteo/vikd

source "/home/matteo/anaconda3/etc/profile.d/conda.sh"
conda activate pytorch-latest

# --weight-decay 5e-4

for seed in {42..44}; do
  python train.py --arch mlp_bn \
                  --dataset cifar10 \
                  --models './models/sparse' \
                  --tb-logdir './tensorboard/sparse' \
                  --log 'train_sparse.log' \
                  --augmentation \
                  --shuffle \
                  --cuda \
                  --workers 4 \
                  --epochs 300 \
                  --batch-size 128 \
                  --lr 0.01 \
                  --lr-step 100 \
                  --lr-decay 0.1 \
                  --weight-decay 0 \
                  --l1 1e-5 \
                  --seed $seed \
                  --snapshot-every 10 \
                  --snapshot-all-until 10 \
                  --train-acc &
done
conda deactivate
