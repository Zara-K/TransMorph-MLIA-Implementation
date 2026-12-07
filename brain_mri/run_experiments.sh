#!/bin/bash
# Runs every experiment from the team's experiment doc, one setting changed at a time.
# Each run trains, then evaluates, and adds a row to brain_mri/results.csv.

cd /scratch/$USER/TransMorph-MLIA-Implementation
PY="apptainer run --nv $CONTAINERDIR/pytorch-2.13.0.sif"

run () {
    name=$1; epochs=$2; shift 2
    echo "===== $name ====="
    $PY brain_mri/train.py --epochs $epochs --run_name $name "$@"
    $PY brain_mri/evaluate.py --run_name $name --epoch $epochs
}

# Standard settings: MSE, 2 epochs, lr 1e-4, smoothness 0.1
run standard      2

# Loss functions
run loss_ncc      2 --loss ncc
run loss_ssim     2 --loss ssim

# Epochs
run epochs_5      5
run epochs_10     10

# Learning rate
run lr_1e-3       2 --lr 1e-3
run lr_1e-5       2 --lr 1e-5
run lr_1e-6       2 --lr 1e-6

# Smoothness weight (lambda)
run smooth_0      2 --smooth 0
run smooth_0.01   2 --smooth 0.01
run smooth_1      2 --smooth 1

echo "ALL DONE"