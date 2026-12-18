# Ep 3 quiz: answer key

**1. B.** The inner sizes (4 and 4) match, and the result takes the outer sizes: (3, 1), one score per build. A and C mix up the sizes. D would only happen if the inner sizes were different.

**2. C.** Each `backward()` adds its gradient to `w.grad`. The first gives -64, the second adds another -64, so -128. That is why every training loop calls `optimizer.zero_grad()`. A is the value after one call. B is the value after `w.grad.zero_()`.

**3. B.** A weighted sum of weighted sums is still one weighted sum, so without an activation, many layers are no better than one. ReLU adds the bend that lets the network learn curved patterns. A is wrong: activations are about what the network can learn, not speed. C describes sigmoid on the output, not the activation between layers. D is wrong: the weights can still be negative; ReLU acts on the layer's outputs.

**4. C.** The first layer has 4 x 16 = 64 weights and 16 biases (80). The second has 16 weights and 1 bias (17). 80 + 17 = 97. B counts only the first layer. D counts only its weights.

**5. B.** The error message gives both shapes: the labels are (32,) and the scores are (32, 1). Squeezing the last dimension makes the scores (32,), so the shapes match. A only hides the problem. C and D do not change any shape.

**6. C.** Forward, loss, clear old gradients, backward, step. Calling `zero_grad()` after `backward()` (as in A and B) would wipe the gradients before the step uses them. D steps before any gradient exists.

**7. B.** The validation and test sets must stay unseen. If their numbers go into the scaling, a little of them leaks into training, and their scores are no longer honest. A, C and D are wrong: the reason is information leaking, not exactness, errors or speed.

**8. B.** A training loss that keeps falling while the validation loss rises is overfitting: the model memorises the training examples. In the lesson, the big network on 40 builds reached 100% training accuracy while its validation loss climbed from 0.48 to 1.52. A is wrong: the training loss is already falling. C and D ignore the warning the validation loss gives.

**9. B.** `model.eval()` switches the model to evaluation mode, and `torch.no_grad()` stops autograd recording, which saves memory and time because no gradients are needed to measure. A is wrong: nothing is trained in `evaluate()`. C and D are wrong: neither line moves or resets the model.

**10. B.** The file holds the parameters, so you need a model of the same shape to load them into. TinyNet was trained on scaled inputs, so new inputs need the same mean and standard deviation, which is why we save them in the same file. A forgets the scaling. C and D are wrong: loading only restores the numbers; no data is stored and nothing is retrained.
