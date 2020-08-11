#! /usr/bin/env /bin/bash
#
# Compute projection statistics for models in $1
#

source "/home/matteo/anaconda3/etc/profile.d/conda.sh"
conda activate pytorch-latest

cd "/home/matteo/vikd"

file_list="$1"

if [ ! -f "$file_list" ]; then
  echo "File not found: $file_list"
  exit 1
fi

# iterate over file list
while IFS= read -r filename; do
  if [ -f "$filename" ]; then
    overfitting=$(echo $filename | cut -d '/' -f3)
    noise=$(echo $filename | cut -d '/' -f4)
    noisestr=$(echo $filename | cut -d '/' -f4 | cut -d '_' -f1)
    exp=$(echo $overfitting | tr -d [:digit:])
    if [[ "$overfitting" == "overfitting" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="overfitting/"
      noise=""
      log="overfitting_"
      classes=""
      nclasses="0"
    elif [[ "$noisestr" == "noise" ]] || [[ "$noisestr" == "pixel" ]]; then
      dataset=$(echo $filename | cut -d '/' -f3)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting=""
      log=$noise"_"
      noise=$noise"/"
      classes=""
      nclasses="0"
    elif [[ "$overfitting" == "cont_lr" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="cont_lr/"
      noise=""
      log="cont_lr_"
      classes=""
      nclasses="0"
    elif [[ "$overfitting" == "positive_norm" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="positive_norm/"
      noise=""
      log="positive_norm_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "imagenet_" ]]; then
      dataset="imagenet"
      nclasses=$(echo $filename | cut -d '/' -f3 | cut -d '_' -f2)
      arch=$(echo $filename | cut -d '/' -f4)
      seed=$(echo $filename | cut -d '/' -f5)
      overfitting=""
      noise=""
      log=""
      classes="_"$nclasses
    elif [[ "$exp" == "torchvision" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="torchvision/"
      noise=""
      log="torchvision_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "sparse" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="sparse/"
      noise=""
      log="sparse_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "fullyconnected" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="fullyconnected/"
      noise=""
      log="fullyconnected_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "upscale" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="upscale/"
      noise=""
      log="upscale_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "padding" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      overfitting="padding/"
      noise=""
      log="padding_"
      classes=""
      nclasses="0"
    elif [[ "$exp" == "wd_e-" ]]; then
      dataset=$(echo $filename | cut -d '/' -f4)
      arch=$(echo $filename | cut -d '/' -f5)
      seed=$(echo $filename | cut -d '/' -f6)
      log=$overfitting"_"
      overfitting=$overfitting"/"
      noise=""
      classes=""
      nclasses="0"
    else
      dataset=$(echo $filename | cut -d '/' -f3)
      arch=$(echo $filename | cut -d '/' -f4)
      seed=$(echo $filename | cut -d '/' -f5)
      overfitting=""
      noise=""
      log=""
      classes=""
      nclasses="0"
   fi

    echo "Dataset: $dataset"
    echo "Arch: $arch"
    echo "Seed: $seed"
    if [[ "$nclasses" != "0" ]]; then
      echo "Classes: $nclasses"
    fi
    
    python positive_orthant.py --arch $arch \
                               --dataset $dataset \
                               --cuda \
                               --subsample-classes $nclasses \
                               --seed $seed \
                               --load-from $filename \
                               --normalize \
                               --histograms \
                               --with-linear \
                               --init-from "./models/"$overfitting$dataset$classes"/"$noise$arch"/"$seed"/"$arch"_init_0.pt" \
                               --results './results/'$overfitting$noise \
                               --plots './plots/'$overfitting$noise \
                               --log $log'positive_orthant.log'
  fi
done < "$file_list"

conda deactivate
