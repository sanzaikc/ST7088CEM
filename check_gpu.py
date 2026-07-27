"""
Quick environment check. Run this FIRST and screenshot the output together
with `nvidia-smi` in the same terminal -- the assignment brief requires
screenshots that clearly show the device the experiments ran on, and this
gives you exactly that evidence.

Usage:
    python check_gpu.py
"""

import platform
import sys

import tensorflow as tf

print("=" * 60)
print("Python      :", sys.version.split()[0])
print("Platform    :", platform.platform())
print("Machine     :", platform.node())          # your PC's name -> device evidence
print("TensorFlow  :", tf.__version__)
print("Built w/CUDA:", tf.test.is_built_with_cuda())

gpus = tf.config.list_physical_devices("GPU")
print("GPUs found  :", gpus if gpus else "NONE (training will use CPU - slow!)")

if gpus:
    # Ask TF to only grab GPU memory as needed instead of all at once.
    # Prevents out-of-memory crashes when other apps use the GPU.
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print("Memory growth setting failed:", e)

    # Tiny computation to prove the GPU actually works end-to-end
    with tf.device("/GPU:0"):
        a = tf.random.normal((1000, 1000))
        b = tf.random.normal((1000, 1000))
        c = tf.matmul(a, b)
    print("GPU matmul  : OK, result shape", c.shape)

print("=" * 60)
