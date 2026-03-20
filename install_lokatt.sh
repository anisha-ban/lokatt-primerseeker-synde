#!/bin/bash

#module load cuda/11.5.0

TF_CFLAGS=( $(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))') )

TF_LFLAGS=( $(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))') )

export LD_LIBRARY_PATH=/usr/local/lib/python3.8/dist-packages/tensorflow/:$LD_LIBRARY_PATH

nvcc -std=c++11 -c -o lokatt/tensorflow_op/dnaseq_beam.cu.o lokatt/tensorflow_op/dnaseq_beam.cu ${TF_CFLAGS[@]} -D GOOGLE_CUDA=1 -x cu -Xcompiler -fPIC -O3 --use_fast_math -maxrregcount 32

export CUDA_HOME=/usr/local/cuda

g++  -shared lokatt/tensorflow_op/dnaseq_beam.cc lokatt/tensorflow_op/dnaseq_beam.cu.o -o lokatt/tensorflow_op/dnaseq_beam.so -fPIC -I /usr/local/cuda/include/ -I lokatt/tensorflow_op/conv_code/include -L /usr/local/cuda/lib64/ -lcudart ${TF_CFLAGS[@]} ${TF_LFLAGS[@]} -O2

pip install -r requirements.txt

#echo "Done!"
