# Ep 2: expected output

Real run of `math_basics.py` on 18 Dec 2026 (Python 3.13, NumPy 2.5.5, Matplotlib 3.11.2, Linux, CPU only). The script uses no random numbers, so your numbers should match these (at most a tiny difference in the last digit on some machines). The folder in the last line will be different.

## Run

Command:

```
python math_basics.py
```

Output (exit code 0):

```
Build Your Own LLM - Ep 2: the maths behind LLMs
==================================================

1. Dot product: how similar is 'compile' to each word?
   compile . build   dot = 0.81   cosine = 0.96
   compile . deploy  dot = 0.52   cosine = 0.45
   compile . lunch   dot = 0.02   cosine = 0.02

2. Matrix multiply: (2, 4) @ (4, 4) -> (2, 4), every pair at once
              compile    build   deploy    lunch
   compile       0.86     0.81     0.52     0.02
   lunch         0.02     0.03     0.08     0.82
   Same as the loop version: True

3. Shapes: (2, 4) @ (2, 4)
   ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 4)
   Fix: transpose the second one -> result shape (2, 2)

4. Softmax: scores -> probabilities for the next token
   Text so far: "The build failed because the"
   test        score   2.0  ->  probability 0.5136
   connection  score   1.4  ->  probability 0.2819
   package     score   1.0  ->  probability 0.1890
   banana      score  -1.5  ->  probability 0.0155
   Sum of probabilities: 1.0
   Scores x 500, naive softmax : [nan, 0.0, 0.0, 0.0]
   Scores x 500, stable softmax: [1.0, 0.0, 0.0, 0.0]

5. Cross-entropy loss = -log(probability of the correct token)
   if the correct token is test        prob 0.5136  loss 0.6662
   if the correct token is connection  prob 0.2819  loss 1.2662
   if the correct token is package     prob 0.1890  loss 1.6662
   if the correct token is banana      prob 0.0155  loss 4.1662

6. Gradient = slope. One review: 4 pages took 12 minutes, model minutes = w * pages
   At w = 1.0: slope from the formula -64.0, measured slope -64.0
   Gradient descent by hand (learning rate 0.01):
   step 1: w = 1.0000  loss =  64.0000  gradient = -64.0000  new w = 1.6400
   step 2: w = 1.6400  loss =  29.5936  gradient = -43.5200  new w = 2.0752
   step 3: w = 2.0752  loss =  13.6841  gradient = -29.5936  new w = 2.3711
   step 4: w = 2.3711  loss =   6.3275  gradient = -20.1236  new w = 2.5724
   step 5: w = 2.5724  loss =   2.9258  gradient = -13.6841  new w = 2.7092

7a. Gradient descent in NumPy: six reviews, minutes = w * pages + b
   step   0: loss 187.2500
   step   1: loss 67.2831
   step  10: loss 0.2808
   step 100: loss 0.0612
   step 499: loss 0.0532
   Learned: w = 3.029, b = 2.067, final loss 0.0532
   Exact best line: w = 3.029, b = 2.067
   Prediction for a 10-page report: 32.4 minutes
   With learning rate 0.1 instead, the loss grows: 187, 902, 4353, 21006, 101378, 489259, ...

7b. A tiny next-token model learns from what really came next
   test        seen 0.60 of the time  ->  model probability 0.5977
   connection  seen 0.30 of the time  ->  model probability 0.2976
   package     seen 0.10 of the time  ->  model probability 0.0974
   banana      seen 0.00 of the time  ->  model probability 0.0073
   Loss: step 0 1.3863, step 99 0.9053
Saved: <your course folder>/lessons/ep02-math-basics/outputs/math_basics_report.txt, math_basics_results.json, loss_curves.png
```

The file `outputs/loss_curves.png` shows both losses falling: the line-fit loss drops fast in the first 10 steps and then levels off near 0.053, and the next-token loss falls from 1.386 towards about 0.90.

## Tests

Command (inside `lessons/ep02-math-basics`):

```
pytest
```

Output:

```
.............                                                            [100%]
13 passed in 0.67s
```
