# Ep 3: expected output

Real run on 18 Dec 2026 (Python 3.13, PyTorch 2.16.0, NumPy 2.5.5, Matplotlib 3.11.2, Linux, CPU only). Both scripts use fixed random seeds, so a second run on the same machine prints exactly the same numbers. On another operating system, PyTorch build or a GPU, the training numbers can differ in the last digits, and the device line shows `cuda` or `mps` instead of `cpu`. The lesson's points stay the same: the loss falls, the validation loss levels off, the big network overfits, and the test accuracy is far above always guessing "fail".

## Run 1: the building blocks

Command:

```
python tiny_net.py
```

Output (exit code 0):

```
Ep 3: PyTorch building blocks
PyTorch 2.16.0+cu132

1. Tensors, shapes and the device
   one build: [12.0, 3.0, 1.0, 20.0]  shape (4,)
   three builds: shape (3, 4), dtype torch.float32
   column means: [15.33, 3.0, 1.0, 27.33]
   (3, 4) @ (4, 1) -> (3, 1)
   device: cpu  (tensors and models must be on the same device)

2. Autograd: PyTorch finds the slope for us
   w = 1.0, loss = 64.0, gradient = -64.0  (Ep 2 by hand: -64)
   backward() again without zeroing: gradient = -128.0  (added up!)
   after w.grad.zero_(): gradient = 0.0

3. One neuron: weights, bias, activation
   z = weights . x + bias = 2.42
   ReLU(z) = 2.42   sigmoid(z) = 0.9183
   ReLU(-2.0) = 0.0

4. TinyNet as an nn.Module
   hidden.weight  shape (16, 4)  64 learnable values
   hidden.bias    shape (16,)    16 learnable values
   output.weight  shape (1, 16)  16 learnable values
   output.bias    shape (1,)      1 learnable value
   total parameters: 97
   untrained scores for 2 builds: shape (2,)

5. Dataset
   600 builds, features (600, 4), labels (600,)
   first build: [35.0, 10.0, 3.0, 4.0] -> passed = 0
   share that passed: 45%

6. The most common shape error
   ValueError: Target size (torch.Size([4])) must be the same as input size (torch.Size([4, 1]))
   fixed with .squeeze(-1): loss = 0.6931

Saved outputs/tiny_net_basics.txt
```

## Run 2: training

Command:

```
python train_tiny_net.py
```

Output (exit code 0, about 5 seconds on a laptop CPU):

```
Ep 3: train TinyNet   (PyTorch 2.16.0+cu132, device: cpu)

1. Data
   train 420 builds, 46% passed
   val    90 builds, 43% passed
   test   90 builds, 44% passed

2. Scaling (from the training set only)
   mean [19.09, 4.96, 1.64, 36.01]
   std  [11.42, 3.15, 1.12, 20.96]

3. Training TinyNet (97 parameters, AdamW, lr 0.003, batch 32)
   epoch   1: train loss 0.6801   val loss 0.6532
   epoch   5: train loss 0.5816   val loss 0.5614
   epoch  10: train loss 0.4918   val loss 0.4724
   epoch  20: train loss 0.4527   val loss 0.4440
   epoch  40: train loss 0.4467   val loss 0.4445
   epoch  60: train loss 0.4446   val loss 0.4475
   best validation loss 0.4391 at epoch 48 -> keep those weights

4. Overfitting on purpose (1537 parameters, only 40 builds)
   epoch   1: train loss 0.6364   val loss 0.5135
   epoch   2: train loss 0.3743   val loss 0.4759
   epoch  50: train loss 0.0171   val loss 0.8252
   epoch 100: train loss 0.0031   val loss 1.0273
   epoch 200: train loss 0.0007   val loss 1.2642
   epoch 400: train loss 0.0001   val loss 1.5196
   lowest val loss at epoch 2; after that, train loss keeps falling while val loss climbs
   after epoch 400: train accuracy 100.0%, validation accuracy 80.0% (it memorised the 40 builds)

5. Test set (used once, at the end)
   TinyNet: loss 0.4793, accuracy 80.0%
   always guessing "fail": accuracy 55.6%

6. Saved to outputs/tiny_net.pt (3.5 KB), loaded back, same answers: True
   [3.0, 4.0, 0.0, 2.0] -> 95% chance to pass
   [35.0, 0.0, 2.0, 48.0] -> 2% chance to pass

Saved outputs/training_report.txt, outputs/training_results.json, outputs/loss_curves.png
```

Files written to `outputs/`: `tiny_net_basics.txt`, `training_report.txt`, `training_results.json`, `loss_curves.png` (both loss curves side by side) and `tiny_net.pt` (the saved model, about 3.5 KB; it is not committed to Git).

## Tests

Command:

```
pytest
```

Output:

```
6 passed in 2.32s
```
