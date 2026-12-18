# Ep 3 quiz: PyTorch and Neural Networks: Train Your First Model

10 questions. Choose one answer for each. The answer key is in `quiz-answers.md`.

**1. `builds` is a tensor of shape (3, 4) and `weights` has shape (4, 1). What is the shape of `builds @ weights`?**
- A. (4, 4)
- B. (3, 1)
- C. (1, 3)
- D. It raises an error

**2. You create `w = torch.tensor(1.0, requires_grad=True)`, compute `loss = (w * 4 - 12) ** 2` and call `loss.backward()` twice (recomputing the loss each time) without zeroing. What is `w.grad`?**
- A. -64
- B. 0
- C. -128
- D. 64

**3. Why does a neural network need an activation function such as ReLU between its layers?**
- A. To make training faster on a GPU
- B. Without it, stacked linear layers collapse into one straight-line function and cannot learn curved patterns
- C. To turn the output into a probability
- D. To stop the weights from becoming negative

**4. A linear layer `nn.Linear(4, 16)` is followed by `nn.Linear(16, 1)`. How many parameters do the two layers have in total?**
- A. 20
- B. 80
- C. 97
- D. 64

**5. Your loss line raises `ValueError: Target size (torch.Size([32])) must be the same as input size (torch.Size([32, 1]))`. What is the simplest fix?**
- A. Change the batch size to 1
- B. Call `.squeeze(-1)` on the model's scores so they have shape (32,)
- C. Use `optimizer.zero_grad()` before the loss
- D. Move the labels to the GPU

**6. Which order is correct inside one training step?**
- A. `loss.backward()`, `scores = model(x)`, `optimizer.step()`, `optimizer.zero_grad()`
- B. `optimizer.step()`, `scores = model(x)`, `loss.backward()`, `optimizer.zero_grad()`
- C. `scores = model(x)`, `loss = loss_fn(scores, y)`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- D. `scores = model(x)`, `optimizer.step()`, `loss.backward()`

**7. Why do we calculate the mean and standard deviation for scaling from the training set only?**
- A. The training set is the biggest, so the numbers are more exact
- B. Using all the data would leak information from the validation and test sets into training
- C. PyTorch raises an error if you scale the test set with other numbers
- D. It makes the model train faster

**8. During training, the training loss keeps falling towards zero, but the validation loss reaches its lowest point at epoch 2 and then rises. What is happening, and what helps?**
- A. The learning rate is too small; raise it
- B. The model is overfitting; keep the best-validation weights, use more data, a smaller model or weight decay
- C. The validation set is broken; delete it
- D. Nothing is wrong; a falling training loss is all that matters

**9. Why does `evaluate()` use `model.eval()` and `torch.no_grad()`?**
- A. To train the model a little more on the validation data
- B. To switch the model to evaluation mode and stop autograd recording, because we only measure and do not learn
- C. To move the model to the CPU
- D. To reset the weights to their starting values

**10. You save a trained TinyNet with `torch.save` and later load it. Which statement is true?**
- A. You only need the state dict; the scaling numbers are not needed
- B. You must create a fresh TinyNet of the same size and call `load_state_dict`, and you also need the same scaling numbers for new inputs
- C. Loading the file retrains the model on the original data
- D. The saved file contains the training data
