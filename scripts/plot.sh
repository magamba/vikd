#! /usr/bin/env /bin/bash
#
# Plot statistics for the specified model
#

source "/home/matteo/anaconda3/etc/profile.d/conda.sh"
conda activate pytorch-latest

cd "/home/matteo/vikd"

filename="$1"

if [ ! -f "$filename" ]; then
  echo "File not found: $filename"
  exit 1
fi

if [ -f "$filename" ]; then
  overfitting=$(echo $filename | cut -d '/' -f3)
  noise=$(echo $filename | cut -d '/' -f3)
  noisestr=$(echo $filename | cut -d '/' -f3 | cut -d '_' -f1)
  exp=$(echo $overfitting | tr -d [:digit:])
  if [[ "$overfitting" == "overfitting" ]]; then
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)
    nseeds=$(cat $filename | cut -d '/' -f6 | sort -u | wc -l)
    overfitting="overfitting/"
    nclasses="0"
    noise=""
    log="overfitting_"
  elif [[ "$noisestr" == "noise" ]] || [[ "$noisestr" == "pixel" ]]; then
    dataset=$(echo $filename | cut -d '_' -f5)
    arch=$(echo $filename | cut -d '_' -f6)
    nseeds=$(cat $filename | cut -d '/' -f6 | sort -u | wc -l)
    overfitting=""
    nclasses="0"
    noise=$noise"/"
  elif [[ "$overfitting" == "cont_lr" ]]; then
    dataset=$(echo $filename | cut -d '_' -f3)
    arch=$(echo $filename | cut -d '_' -f4)
    nseeds=$(cat $filename | cut -d '/' -f6 | sort -u | wc -l)
    overfitting="cont_lr/"
    nclasses="0"
    noise=""
    log="cont_lr_"
  elif [[ "$overfitting" == "positive_norm" ]]; then
    dataset=$(echo $filename | cut -d '_' -f3)
    arch=$(echo $filename | cut -d '_' -f4)
    nseeds=$(cat $filename | cut -d '/' -f6 | sort -u | wc -l)
    overfitting="positive_norm/"
    noise=""
    nclasses="0"
    log="positive_norm_"
  elif [[ "$exp" == "imagenet_" ]]; then
    dataset="imagenet"
    arch=$(echo $filename | cut -d '_' -f5)
    nseeds=$(cat $filename | cut -d '/' -f5 | sort -u | wc -l)
    overfitting=""
    noise=""
    log=""
    nclasses=$(echo $filename | cut -d '/' -f3 | cut -d '_' -f2)
  elif [[ "$overfitting" == "torchvision" ]]; then
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting="torchvision/"
    noise=""
  elif [[ "$overfitting" == "upscale" ]]; then
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting="upscale/"
    noise=""
  elif [[ "$overfitting" == "padding" ]]; then
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting="padding/"
    noise=""
  elif [[ "$overfitting" == "sparse" ]]; then
    dataset=$(echo $filename | cut -d '_' -f3)
    arch="mlp_bn"
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting="sparse/"
    noise=""
  elif [[ "$overfitting" == "fullyconnected" ]]; then
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting="fullyconnected/"
    noise=""
  elif [[ "$exp" == "wd_e-" ]]; then
    dataset=$(echo $filename | cut -d '_' -f3)
    arch=$(echo $filename | cut -d '_' -f4)
    nseeds=$(cat $filename | cut -d '/' -f 6 | sort -u | wc -l)
    nclasses="0"
    overfitting=$overfitting"/"
    noise=""
  else
    dataset=$(echo $filename | cut -d '_' -f2)
    arch=$(echo $filename | cut -d '_' -f3)"_"$(echo $filename | cut -d '_' -f4)
    #arch=$arch"_orig" # use for VGG19_orig
    nseeds=$(cat $filename | cut -d '/' -f 5 | sort -u | wc -l)
    nclasses="0"
    overfitting=""
    noise=""
  fi
fi
echo "Found $nseeds seeds."
echo "Dataset $dataset"
echo "Arch $arch"
if [[ "$nclasses" != "0" ]]; then
  echo "Classes: $nclasses"
  dataset=$dataset"_"$nclasses
fi

python plot.py --seeds $nseeds \
               --load-from $filename \
               --log 'plots.log' \
               --plots './plots/'$overfitting$noise \
               --save \
               --val-acc "./results/"$overfitting$noise$dataset"/"$arch"/val_acc.npy" \
               --train-loss "./results/"$overfitting$noise$dataset"/"$arch"/train_loss.npy" \
               --val-loss "./results/"$overfitting$noise$dataset"/"$arch"/val_loss.npy" \
               --train-acc "./results/"$overfitting$noise$dataset"/"$arch"/train_acc.npy" \
               --reg-loss "./results/"$overfitting$noise$dataset"/"$arch"/reg_loss.npy" \
               --lr-ticks "./results/"$overfitting$noise$dataset"/"$arch"/lr_ticks.npy"

conda deactivate
