# Problem 5: Data Augmentation — Full Technical & Mathematical Guide

## Overview

The goal is to **artificially expand the ReducedMNIST training set** using image augmentation, train a **LeNet-5** CNN on each combination of real + generated data, and measure how accuracy changes as you add more synthetic examples.

---

## Part 1 — Understanding Data Augmentation

### Why Augment?

A model trained on only 350 real images per digit is likely to overfit. Augmentation creates new, plausible training examples by applying label-preserving geometric and photometric transforms. The key insight stated in the assignment hint is:

> *"We increase the data generated as no labeling is needed, just computer time to generate."*

The augmented image receives the **same label** as its source image because the transforms do not change digit identity.

### Augmentation Transforms to Implement

#### 1. Rotation

Rotate the image by a random angle θ sampled from a uniform distribution:

```
θ ~ Uniform(−α, +α)      (e.g., α = 15°)
```

The rotation matrix applied to every pixel coordinate `(x, y)` around the image center `(cx, cy)` is:

```
| x' |   | cos θ  -sin θ | | x - cx |   | cx |
| y' | = | sin θ   cos θ | | y - cy | + | cy |
```

In practice, you use `scipy.ndimage.rotate(img, angle, reshape=False)` or `cv2.warpAffine`.

**Why it helps:** Handwritten digits appear at slight angles — training on rotated copies makes the model rotation-tolerant.

#### 2. Translation (Shift by Δx, Δy)

Shift the image by a random pixel offset:

```
Δx ~ Uniform(−d, +d)
Δy ~ Uniform(−d, +d)     (e.g., d = 3 pixels)
```

The affine translation matrix is:

```
| x' |   | 1  0  Δx | | x |
| y' | = | 0  1  Δy | | y |
| 1  |   | 0  0   1 | | 1 |
```

In code: `scipy.ndimage.shift(img, [Δy, Δx])`.

**Why it helps:** Digits are not always centered — shifted copies simulate natural variation in digit position.

#### 3. Adding White Noise

Add zero-mean Gaussian noise to each pixel:

```
x̃ = x + ε,    ε ~ N(0, σ²)
```

Clip the result to valid range `[0, 255]` (or `[0, 1]` if normalized):

```
x̃_clipped = clip(x̃, 0, 255)
```

Typical value: σ = 5–15 (in 0–255 scale), or σ = 0.02–0.06 (in 0–1 scale).

**Why it helps:** Makes the model robust to sensor noise and minor pixel-level variation.

#### 4. Combined Transform (Recommended)

Apply multiple transforms in sequence to one source image to get more diversity:

```
augmented = noise( translate( rotate(original, θ), Δx, Δy ) )
```

Each call to this pipeline with different random seeds produces a unique training example.

---

## Part 2 — The Experimental Setup (The Table)

The assignment defines a **3 × 4 grid** of experiments:

| | 350 real | 750 real | 1,000 real |
|---|---|---|---|
| **0 generated** | 350 | 750 | 1,000 |
| **+1,000 generated** | 350 + 1,000 = 1,350 | 750 + 1,000 = 1,750 | 1,000 + 1,000 = 2,000 |
| **+1,500 generated** | 350 + 1,500 = 1,850 | 750 + 1,500 = 2,250 | 1,000 + 1,500 = 2,500 |
| **+2,000 generated** | 350 + 2,000 = 2,350 | 750 + 2,000 = 2,750 | 1,000 + 2,000 = 3,000 |

Each cell = **one independent training run** on the same fixed test set (200 images per digit = 2,000 total). This controls for test variance so you can compare accuracy fairly.

---

## Part 3 — LeNet-5 Architecture (The Required Base Model)

LeNet-5 is a shallow CNN originally designed for MNIST. Here is the full architecture adjusted for **28×28 grayscale** input:

```
Input: 28×28×1

CONV1:  6 filters, 5×5 kernel, stride=1, padding=0  → 24×24×6
POOL1:  avg pooling, 2×2, stride=2                  → 12×12×6

CONV2: 16 filters, 5×5 kernel, stride=1, padding=0  → 8×8×16
POOL2:  avg pooling, 2×2, stride=2                  → 4×4×16

FLATTEN:                                             → 256

FC1:   120 neurons, activation = tanh (or ReLU)
FC2:    84 neurons, activation = tanh (or ReLU)
FC3 (output): 10 neurons, activation = softmax
```

### Mathematical Forward Pass

**Convolution layer output size formula:**

```
output_size = floor( (input_size − kernel_size) / stride ) + 1
```

For CONV1: `(28 − 5) / 1 + 1 = 24`  
For CONV2 (after 12×12 input): `(12 − 5) / 1 + 1 = 8`  
After POOL2 (after 8×8 input): `8 / 2 = 4`  
Flatten: `4 × 4 × 16 = 256`

**Convolution operation (single filter):**

```
Z[i,j] = Σ_m Σ_n  W[m,n] · X[i+m, j+n]  +  b
```

**Average pooling:**

```
Y[i,j] = (1 / (f×f))  Σ_{m=0}^{f-1}  Σ_{n=0}^{f-1}  X[i·s+m, j·s+n]
```

where `f` = pool size, `s` = stride.

**ReLU activation:**

```
σ(z) = max(0, z)
```

**Softmax output (for classification):**

```
p_k = exp(z_k) / Σ_{j=1}^{10} exp(z_j)
```

**Cross-entropy loss:**

```
L = − Σ_{k=1}^{10}  y_k · log(p_k)
```

where `y_k` is the one-hot true label.

---

## Part 4 — Step-by-Step Implementation Pipeline

### Step 1: Load ReducedMNIST

```python
import numpy as np
from torchvision import datasets, transforms
import random

# Load full MNIST
mnist_train = datasets.MNIST(root='./data', train=True, download=True,
                              transform=transforms.ToTensor())
mnist_test  = datasets.MNIST(root='./data', train=False, download=True,
                              transform=transforms.ToTensor())

def sample_reduced(dataset, n_per_class):
    """Randomly sample n_per_class examples for each of 10 digits."""
    indices = []
    labels = np.array(dataset.targets)
    for digit in range(10):
        digit_idx = np.where(labels == digit)[0]
        chosen = random.sample(list(digit_idx), n_per_class)
        indices.extend(chosen)
    return indices

train_350_idx  = sample_reduced(mnist_train, 350)   # 3,500 total
train_750_idx  = sample_reduced(mnist_train, 750)   # 7,500 total
train_1000_idx = sample_reduced(mnist_train, 1000)  # 10,000 total
test_idx       = sample_reduced(mnist_test,  200)   # 2,000 total (fixed)
```

### Step 2: Augmentation Functions

```python
import scipy.ndimage as ndi

def augment_image(img_array):
    """Apply random rotation + translation + noise. img_array shape: (28,28)"""
    # Rotation
    angle = np.random.uniform(-15, 15)
    img = ndi.rotate(img_array, angle, reshape=False)

    # Translation
    dx = np.random.randint(-3, 4)
    dy = np.random.randint(-3, 4)
    img = ndi.shift(img, [dy, dx])

    # Gaussian noise
    noise = np.random.normal(0, 0.05, img.shape)   # σ=0.05 for [0,1] range
    img = np.clip(img + noise, 0.0, 1.0)

    return img.astype(np.float32)

def generate_augmented_dataset(images, labels, n_generate):
    """
    images: numpy array (N, 28, 28)
    labels: numpy array (N,)
    n_generate: number of augmented images to create per digit
    """
    aug_images, aug_labels = [], []
    for digit in range(10):
        digit_mask = labels == digit
        digit_imgs = images[digit_mask]
        for _ in range(n_generate):
            src = digit_imgs[np.random.randint(len(digit_imgs))]
            aug_images.append(augment_image(src))
            aug_labels.append(digit)
    return np.array(aug_images), np.array(aug_labels)
```

### Step 3: Define LeNet-5 in PyTorch

```python
import torch
import torch.nn as nn

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6,  kernel_size=5)   # 28→24
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)  # 24→12
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)   # 12→8
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)  # 8→4
        self.fc1   = nn.Linear(16 * 4 * 4, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)
        self.relu  = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)    # flatten: (batch, 256)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)               # logits (softmax in loss)
        return x
```

### Step 4: Training Function

```python
import time

def train_and_evaluate(train_images, train_labels, test_images, test_labels,
                       epochs=20, batch_size=64, lr=0.001):
    """
    Returns (test_accuracy_%, training_time_ms, testing_time_ms)
    """
    model = LeNet5()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Build DataLoaders
    X_train = torch.tensor(train_images[:, None, :, :])  # add channel dim
    y_train = torch.tensor(train_labels, dtype=torch.long)
    X_test  = torch.tensor(test_images[:, None, :, :])
    y_test  = torch.tensor(test_labels, dtype=torch.long)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train, y_train),
        batch_size=batch_size, shuffle=True)

    # Training
    t_train_start = time.time()
    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
    t_train_end = time.time()
    train_time_ms = (t_train_end - t_train_start) * 1000

    # Testing
    t_test_start = time.time()
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        preds  = logits.argmax(dim=1)
        accuracy = (preds == y_test).float().mean().item() * 100
    t_test_end = time.time()
    test_time_ms = (t_test_end - t_test_start) * 1000

    return round(accuracy, 1), round(train_time_ms, 1), round(test_time_ms, 1)
```

### Step 5: Run All 12 Experiments

```python
results = {}   # key = (real_count, generated_count)

for real_n in [350, 750, 1000]:
    # Sample real data
    idx = sample_reduced(mnist_train, real_n)
    real_imgs   = mnist_train.data.numpy()[idx] / 255.0   # normalize
    real_labels = mnist_train.targets.numpy()[idx]

    for gen_n in [0, 1000, 1500, 2000]:
        if gen_n > 0:
            aug_imgs, aug_labels = generate_augmented_dataset(
                real_imgs, real_labels, gen_n)
            train_imgs   = np.concatenate([real_imgs, aug_imgs], axis=0)
            train_labels = np.concatenate([real_labels, aug_labels], axis=0)
        else:
            train_imgs   = real_imgs
            train_labels = real_labels

        acc, t_train, t_test = train_and_evaluate(
            train_imgs, train_labels, test_imgs, test_labels)

        results[(real_n, gen_n)] = (acc, t_train, t_test)
        print(f"Real={real_n:4d}, Gen={gen_n:4d} → Acc={acc:.1f}%  "
              f"Train={t_train:.1f}ms  Test={t_test:.1f}ms")
```

---

## Part 5 — Backpropagation in LeNet-5 (Mathematical Detail)

### Gradient of Cross-Entropy + Softmax

Let `z` be the logit vector and `p = softmax(z)`. The gradient of loss `L` w.r.t. logit `z_k` is:

```
∂L/∂z_k = p_k − y_k
```

This is the error signal fed back through the network.

### Gradient Through FC Layers

For a fully connected layer `a = W·h + b`:

```
∂L/∂W = δ · hᵀ
∂L/∂b = δ
∂L/∂h = Wᵀ · δ
```

where `δ = ∂L/∂a` (the upstream gradient).

### Gradient Through ReLU

```
∂L/∂z = ∂L/∂a · 1[z > 0]
```

(gradient is zero where the neuron was inactive).

### Gradient Through Avg Pooling

The gradient is **distributed equally** across all positions that contributed to the pool:

```
∂L/∂X[i·s+m, j·s+n] = (1 / f²) · ∂L/∂Y[i,j]
```

### Gradient Through Convolution

The gradient with respect to filter weights `W`:

```
∂L/∂W[m,n] = Σ_i Σ_j  δ[i,j] · X[i+m, j+n]
```

This is a cross-correlation of the input `X` with the upstream gradient `δ`.

Adam optimizer then updates each parameter using adaptive moment estimates:

```
m_t = β₁ · m_{t-1} + (1−β₁) · g_t          (1st moment)
v_t = β₂ · v_{t-1} + (1−β₂) · g_t²         (2nd moment)
m̂_t = m_t / (1 − β₁ᵗ)
v̂_t = v_t / (1 − β₂ᵗ)
θ_t = θ_{t-1} − η · m̂_t / (√v̂_t + ε)
```

Typical values: `β₁=0.9`, `β₂=0.999`, `η=0.001`, `ε=1e-8`.

---

## Part 6 — Results Table Template

Fill this after running the 12 experiments:

| Real \ Generated | 0 gen | +1,000 gen | +1,500 gen | +2,000 gen |
|---|---|---|---|---|
| **350 real** | _acc_ % | _acc_ % | _acc_ % | _acc_ % |
| **750 real** | _acc_ % | _acc_ % | _acc_ % | _acc_ % |
| **1,000 real** | _acc_ % | _acc_ % | _acc_ % | _acc_ % |

---

## Part 7 — Expected Observations and Comments to Write

1. **350 real → 350 + 2,000 generated:** You should see a clear accuracy gain. Augmentation compensates for the small dataset by increasing data diversity.

2. **1,000 real → 1,000 + 2,000 generated:** The gain will be smaller or negligible. With sufficient real data, extra synthetic copies add diminishing returns.

3. **Diminishing returns curve:** Plot accuracy vs. total training size (per digit). The curve should be concave — early augmented examples help more than later ones.

4. **Rotation quality matters:** Very large rotation angles (> 30°) can distort digit identity (e.g., a rotated 6 looks like a 9). Keep angles moderate.

5. **Noise level matters:** Too much noise (σ > 0.15) degrades image quality and hurts training. Too little (σ < 0.01) adds no diversity.

6. **Key conclusion:** Augmentation is most valuable when real data is scarce (350 per digit). When real data is abundant (1,000 per digit), augmentation is still useful but the gap between "with" and "without" narrows significantly.

---

## Quick Setup Checklist

- [ ] Install: `pip install torch torchvision scipy numpy matplotlib`
- [ ] Prepare fixed test set (200 per digit, sampled once, reused for all 12 runs)
- [ ] Implement `augment_image()` with rotation + shift + noise
- [ ] Implement `generate_augmented_dataset()` using the correct source pool
- [ ] Define `LeNet5` model matching the 28×28 input size
- [ ] Add `time.time()` stamps around training and testing loops
- [ ] Record accuracy to 1 decimal place, times in milliseconds to 1 decimal place
- [ ] Run all 12 combinations and fill the results table

---
---

## Deep Study Extension — Concepts Behind Every Decision

---

## Deep Dive A — Why Small Datasets Cause Overfitting: The Bias-Variance Tradeoff

### The Core Statistical Problem

When you train a neural network, you are trying to find a function `f(x)` that approximates the true unknown function `f*(x)` mapping images to digits. The **generalization error** of any learned model can be decomposed as:

```
E[(f(x) − f*(x))²] = Bias² + Variance + Irreducible Noise
```

- **Bias** = error from wrong assumptions in the model family (e.g., a linear model trying to fit a curved boundary). A too-simple model has high bias.
- **Variance** = how much `f(x)` changes when you retrain on a different sample from the same distribution. A too-complex model has high variance.
- **Irreducible noise** = inherent randomness in the labels that cannot be modeled.

### Why 350 Samples Causes High Variance

A deep neural network like LeNet-5 has thousands of parameters. With only 350 training samples per digit (3,500 total), the network has far more parameters than training examples. This means:

1. Many different parameter configurations can fit the training data perfectly.
2. The optimizer settles into one of them by chance.
3. A different random sample of 350 images would lead to a completely different solution.
4. The learned solution captures noise and idiosyncrasies of those 350 images, not the true digit structure.

This is overfitting: **training accuracy ≈ 100%, test accuracy is much lower**.

### How Augmentation Reduces Variance (Statistically)

Augmentation artificially increases the effective sample size. If you apply `k` different augmentation transforms to each image, you create `k` variants — but they are not truly independent samples from the data distribution. However, they do two important things:

1. **Inject invariances**: By training on rotated images with the same label, you explicitly tell the model "rotation should not affect the output." The model learns to be invariant to small rotations.
2. **Reduce effective degrees of freedom**: The augmented examples constrain the learned function to be smooth over the augmentation manifold, reducing the variance of the solution.

Formally, augmentation is equivalent to training with a **regularized loss**:

```
L_aug = (1 / |A|) Σ_{a ∈ A}  L(f(T_a(x)), y)
```

where `A` is the set of augmentation transforms and `T_a(x)` is the transformed image. This encourages the model to make consistent predictions across the augmentation orbit of each input.

### The Learning Curve

Plot test accuracy vs. training set size. It follows a **power law**:

```
error(n) ≈ C · n^(−α)    where α ≈ 0.3–0.5 for typical CNNs
```

Augmentation effectively shifts the curve — it is as if you have more real samples even though you don't.

---

## Deep Dive B — Convolutional Neural Networks from First Principles

### Why Fully Connected Networks Fail on Images

A 28×28 image has 784 pixels. A fully connected layer mapping this to 256 hidden units requires `784 × 256 = 200,704` weights — just for the first layer. Problems:

1. **Too many parameters** → overfitting on small datasets.
2. **Ignores spatial structure** → treats pixel (0,0) and pixel (27,27) as equally related, which is wrong.
3. **Not shift-invariant** → a "7" shifted 2 pixels right is treated as a completely different input.

### The Three Key Ideas in a CNN

#### 1. Local Connectivity (Receptive Fields)

Instead of connecting every neuron to every pixel, each neuron in a conv layer connects only to a small **local patch** (e.g., 5×5). This means:

- The neuron learns to detect a local feature (edge, curve) at a specific location.
- Far fewer parameters are needed.

#### 2. Weight Sharing (Translation Equivariance)

**The same filter** (set of weights) is applied at every spatial location. So if a filter detects a vertical edge, it detects that edge anywhere in the image. Mathematically:

```
If T_δ is a translation by δ pixels:
conv(T_δ(x), W) = T_δ(conv(x, W))
```

This is **equivariance** — shifting the input shifts the output by the same amount.

#### 3. Pooling (Translation Invariance)

After detecting features with conv, pooling discards the precise location and keeps only whether the feature was detected in a region. After enough pooling stages, the output becomes **approximately invariant** to small translations.

### The Receptive Field — What Each Neuron Actually Sees

The receptive field is the region of the original input that influences a given neuron's output. Understanding this tells you how large your filters need to be.

**LeNet-5 receptive field calculation:**

After CONV1 (5×5 filter): receptive field = 5×5 pixels  
After POOL1 (2×2 pool): receptive field = 10×10 pixels (each pooled position covers 2 original positions per dimension)  
After CONV2 (5×5 filter on pooled output): receptive field = 10 + (5−1)×2 = 18×18 pixels  
After POOL2: receptive field = 36×36 pixels (> 28×28, so fully covers the image)

This means: **by the time you reach the flatten layer, every feature was influenced by the entire input image**. The hierarchical receptive field growth is why CNNs learn global structure from local operations.

### Feature Hierarchy: What Each Layer Learns

This is one of the most important conceptual insights in deep learning:

| Layer | What it detects |
|---|---|
| CONV1 (early) | Oriented edges, color blobs, simple textures |
| POOL1 | Compressed edge maps |
| CONV2 (middle) | Curves, corners, T-junctions, digit strokes |
| POOL2 | Compressed stroke maps |
| FC1 | Combinations of stroke patterns → digit parts |
| FC2 | Abstract digit representations |
| FC3 (output) | Which digit class |

This is why CNN features generalize well: lower layers learn universal primitives (edges exist in any image), middle layers learn domain-specific parts (digit strokes), and upper layers learn class-specific patterns.

### The Convolution Operation in Full Tensor Form

For a layer with `C_in` input channels and `C_out` output filters, each output channel `k` is:

```
Z_k[i,j] = b_k  +  Σ_{c=1}^{C_in}  Σ_{m=0}^{K-1}  Σ_{n=0}^{K-1}  W_k[c,m,n] · X_c[i+m, j+n]
```

Where:
- `W_k` is the k-th filter, shape `(C_in, K, K)`
- `X_c` is the c-th input channel
- `K` is the kernel size
- `b_k` is the bias for filter k

In LeNet-5's CONV2, this is `C_in=6`, `C_out=16`, `K=5` — so the total number of weights in CONV2 is `6 × 16 × 5 × 5 = 2,400`.

### Max Pooling vs Average Pooling — Why LeNet Uses Average

**Max pooling** takes the maximum activation in each region:
```
Y[i,j] = max_{m,n}  X[i·s+m, j·s+n]
```

**Average pooling** takes the mean:
```
Y[i,j] = (1/f²) Σ_{m,n}  X[i·s+m, j·s+n]
```

LeNet-5 (original, 1998) uses **average pooling** followed by a learnable scale and bias. The reason: at the time, average pooling was thought to preserve more spatial information because it considers all activations, not just the maximum.

Modern networks (AlexNet, VGG, ResNet) use **max pooling** because:
- Max pooling provides stronger translation invariance (the exact position within the pool region is discarded).
- It creates sparser, more distinct activations (only the strongest feature survives).
- Empirically it performs better on natural image classification.

For MNIST digits, average pooling works fine because the digit strokes produce relatively uniform activations across the pooling region.

---

## Deep Dive C — Activation Functions: A Complete Comparison

Understanding why you choose an activation function is critical.

### Sigmoid

```
σ(z) = 1 / (1 + e^(−z))
```

- Output range: (0, 1)
- Gradient: `σ(z) · (1 − σ(z))` — maximum 0.25, goes to 0 for large |z|
- **Vanishing gradient problem**: In a deep network, multiplying gradients through many sigmoid layers shrinks them exponentially. A gradient of 0.25 multiplied 10 times = 0.25^10 ≈ 0.000001.

### Tanh

```
tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z)) = 2σ(2z) − 1
```

- Output range: (−1, 1)
- Gradient: `1 − tanh²(z)` — maximum 1.0, but still saturates for large |z|
- Better than sigmoid (zero-centered output means gradients are less skewed) but still suffers from vanishing gradients in very deep networks.

### ReLU (Rectified Linear Unit)

```
ReLU(z) = max(0, z)
```

- Output range: [0, ∞)
- Gradient: `1` if `z > 0`, `0` if `z ≤ 0` — does NOT saturate for positive values
- **Solves vanishing gradients** for positive activations
- **Dead neuron problem**: if a neuron always receives negative input, its gradient is always 0 and it never updates ("dies")

### Leaky ReLU

```
LeakyReLU(z) = z if z > 0, else α·z   (typically α = 0.01 or 0.2)
```

Solves the dead neuron problem by keeping a small gradient for negative activations.

### Why LeNet-5 Used Tanh Originally but ReLU is Better Today

LeNet-5 was published in 1998, before ReLU became standard. The assignment says to use ReLU (the modern choice). Compared to tanh, ReLU:
1. Trains faster (sparse activations, simpler gradient)
2. Performs better on deeper networks
3. Avoids vanishing gradients for positive activations

---

## Deep Dive D — The Full Backpropagation Algorithm (Step by Step)

Backpropagation is the algorithm that computes `∂L/∂θ` for every parameter `θ` in the network using the **chain rule** of calculus.

### The Chain Rule Foundation

If `L = f(g(h(x)))`, then:

```
dL/dx = (dL/df) · (df/dg) · (dg/dh) · (dh/dx)
```

In a neural network, each layer computes a function of the previous layer's output. The chain rule says: to get the gradient at layer k, multiply the gradient from layer k+1 by the local Jacobian of layer k.

### Notation

Define for each layer `l`:
- `a^l` = pre-activation (output before activation function), called the **logit**
- `h^l = activation(a^l)` = post-activation output
- `W^l`, `b^l` = weights and biases of layer l
- `δ^l = ∂L/∂a^l` = the **error signal** at layer l (how much the loss changes with pre-activation)

### Forward Pass (Layer by Layer)

```
a^l = W^l · h^(l-1) + b^l
h^l = activation(a^l)
```

### Backward Pass: Computing δ for Each Layer

**Output layer (softmax + cross-entropy):**

```
δ^L = p − y        (predicted probabilities minus one-hot true labels)
```

This elegant result comes from differentiating `−Σ y_k log(p_k)` through softmax.

**Hidden layer l (ReLU activation):**

```
δ^l = (W^(l+1))ᵀ · δ^(l+1)  ⊙  1[a^l > 0]
```

Where `⊙` is element-wise multiplication and `1[a^l > 0]` is the ReLU gate (1 where active, 0 where dead).

**Parameter gradients:**

```
∂L/∂W^l = δ^l · (h^(l-1))ᵀ        (outer product)
∂L/∂b^l = δ^l
```

### Why Backprop is Efficient

Naively computing `∂L/∂θ_i` for each parameter `θ_i` separately by finite differences would require one forward pass per parameter. A network with 60,000 parameters would need 60,000 forward passes. Backprop computes **all gradients in a single backward pass** — the same cost as one forward pass — by reusing intermediate computations (`δ^l` flows backward and is shared among all gradients at layer `l`).

### Numerical Gradient Check (How to Verify Your Backprop)

To verify backprop is correct, compare with the finite difference approximation:

```
∂L/∂θ_i ≈ [L(θ_i + ε) − L(θ_i − ε)] / (2ε)
```

If both agree to within ~1e-5, backprop is implemented correctly.

---

## Deep Dive E — The Adam Optimizer: Why It Works

Gradient descent update rule (basic):

```
θ_t = θ_{t-1} − η · ∇L(θ_{t-1})
```

**Problem with basic SGD:**
- The learning rate `η` is the same for all parameters.
- Parameters updated frequently (large gradient history) should take smaller steps.
- Parameters updated rarely should take larger steps.

### Momentum (SGD + Momentum)

Momentum accumulates past gradients to smooth the update direction:

```
v_t = γ · v_{t-1} + η · g_t
θ_t = θ_{t-1} − v_t
```

This dampens oscillations in steep directions and accelerates along shallow dimensions.

### Adam = Momentum + Adaptive Learning Rates

Adam (Adaptive Moment Estimation) maintains per-parameter adaptive learning rates based on:

```
m_t = β₁ · m_{t-1} + (1−β₁) · g_t           [1st moment: mean of gradients]
v_t = β₂ · v_{t-1} + (1−β₂) · g_t²          [2nd moment: mean of squared gradients]
```

Bias correction (compensates for zero initialization):

```
m̂_t = m_t / (1 − β₁ᵗ)
v̂_t = v_t / (1 − β₂ᵗ)
```

Update rule:

```
θ_t = θ_{t-1} − η · m̂_t / (√v̂_t + ε)
```

**Why this works:**
- `m̂_t` is the direction to move (smoothed gradient).
- `√v̂_t` is proportional to the historical magnitude of the gradient for this parameter.
- Dividing by `√v̂_t` normalizes the step size: parameters with large historical gradients get smaller steps, parameters with small historical gradients get larger steps.
- The result is a **self-tuning learning rate per parameter**.

### Hyperparameter Intuition

- `β₁ = 0.9`: The momentum coefficient. 90% of the previous direction is kept.
- `β₂ = 0.999`: The RMS history coefficient. 99.9% of past squared gradient history is retained.
- `η = 0.001`: The global learning rate.
- `ε = 1e-8`: Prevents division by zero.

---

## Deep Dive F — The LeNet-5 Parameter Count (Detailed)

Understanding parameter counts is important for gauging model capacity.

| Layer | Type | Input Shape | Output Shape | Parameters |
|---|---|---|---|---|
| CONV1 | Conv | (1, 28, 28) | (6, 24, 24) | 6×(1×5×5 + 1) = **156** |
| POOL1 | AvgPool | (6, 24, 24) | (6, 12, 12) | 0 |
| CONV2 | Conv | (6, 12, 12) | (16, 8, 8) | 16×(6×5×5 + 1) = **2,416** |
| POOL2 | AvgPool | (16, 8, 8) | (16, 4, 4) | 0 |
| FC1 | Linear | 256 | 120 | 256×120 + 120 = **30,840** |
| FC2 | Linear | 120 | 84 | 120×84 + 84 = **10,164** |
| FC3 | Linear | 84 | 10 | 84×10 + 10 = **850** |
| **Total** | | | | **44,426 parameters** |

With only 3,500 training images (350 per digit) and 44,426 parameters, you have roughly **12.7 images per parameter** — this is quite low and explains why overfitting occurs without augmentation. A common rule of thumb is 10–30 samples per parameter as the minimum for generalization.

With 3,500 + 20,000 augmented = 23,500 total, you get **0.52 images per parameter** — now the ratio is much healthier and the model can generalize.

---

## Deep Dive G — Overfitting Detection and Regularization Techniques

### How to Detect Overfitting During Training

Track both training loss and validation loss across epochs:

```
Epoch  1: train_loss=1.82, val_loss=1.79   ← both decreasing (underfitting)
Epoch 10: train_loss=0.31, val_loss=0.45   ← gap opening (slight overfitting)
Epoch 20: train_loss=0.08, val_loss=0.62   ← val_loss rising = overfitting
Epoch 30: train_loss=0.02, val_loss=0.85   ← severe overfitting
```

The optimal stopping point is where `val_loss` is minimum.

### Regularization Technique 1: L2 Weight Decay

Add a penalty proportional to the squared magnitude of all weights:

```
L_reg = L + λ · Σ_i  θ_i²
```

The gradient becomes:

```
∂L_reg/∂θ_i = ∂L/∂θ_i + 2λ · θ_i
```

This decays weights toward zero at each step, preventing any single weight from becoming too large. In PyTorch: `optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)`.

### Regularization Technique 2: Dropout

During training, randomly set each neuron output to zero with probability `p` (typically 0.5):

```
h̃_i = m_i · h_i   where  m_i ~ Bernoulli(1 − p)
```

At test time, all neurons are active but outputs are scaled by `(1 − p)` to maintain the same expected value.

**Why it works:** Dropout forces the network to learn redundant representations — no single neuron can rely on any other specific neuron being present. This is equivalent to training an ensemble of `2^N` sub-networks (where N is the number of neurons).

Augmentation and dropout are complementary: augmentation regularizes the input distribution, dropout regularizes the internal representations.

### Regularization Technique 3: Early Stopping

Monitor validation accuracy and stop training when it stops improving:

```python
best_val_acc = 0
patience = 5          # wait 5 epochs before stopping
no_improve_count = 0

for epoch in range(100):
    train_one_epoch(model, train_loader)
    val_acc = evaluate(model, val_loader)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve_count = 0
        torch.save(model.state_dict(), 'best_model.pt')
    else:
        no_improve_count += 1
    if no_improve_count >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

model.load_state_dict(torch.load('best_model.pt'))
```

---

## Deep Dive H — Additional Augmentation Techniques (Beyond the Basics)

### Elastic Distortion (State of the Art for Handwriting)

Elastic distortion simulates natural variation in handwriting by applying a smooth random displacement field to the image. This was the key technique in the original MNIST paper.

**How it works:**
1. Generate two random displacement fields `Δx[i,j]` and `Δy[i,j]` of the same size as the image.
2. Convolve each field with a Gaussian kernel `G(σ)` to make the displacements spatially smooth.
3. Scale the result by `α` (controls distortion intensity).
4. Use the resulting field to bilinearly interpolate the original image.

```python
from scipy.ndimage import gaussian_filter, map_coordinates

def elastic_distort(image, alpha=34, sigma=4):
    """Elastic distortion for handwriting augmentation."""
    h, w = image.shape
    dx = gaussian_filter(np.random.randn(h, w), sigma) * alpha
    dy = gaussian_filter(np.random.randn(h, w), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    indices = (np.clip(y + dy, 0, h-1), np.clip(x + dx, 0, w-1))
    return map_coordinates(image, indices, order=1).reshape(h, w)
```

This is the most effective single augmentation for MNIST because it matches the variability in human handwriting.

### Scaling (Zoom In / Out)

```python
def scale_image(img, scale_factor):
    """Scale then crop/pad back to 28×28."""
    h, w = img.shape
    new_h = int(h * scale_factor)
    new_w = int(w * scale_factor)
    scaled = cv2.resize(img, (new_w, new_h))
    # Center crop or pad to original size
    if scale_factor > 1:  # zoom in: crop center
        start_h = (new_h - h) // 2
        start_w = (new_w - w) // 2
        return scaled[start_h:start_h+h, start_w:start_w+w]
    else:  # zoom out: pad with zeros
        pad_h = (h - new_h) // 2
        pad_w = (w - new_w) // 2
        result = np.zeros_like(img)
        result[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = scaled
        return result
```

### Brightness and Contrast Adjustment

```python
def adjust_brightness_contrast(img, brightness=0.0, contrast=1.0):
    """img in [0,1]. brightness in [-0.3, 0.3], contrast in [0.7, 1.3]"""
    img = img * contrast + brightness
    return np.clip(img, 0.0, 1.0)
```

For grayscale digit images, this simulates variation in ink density and paper quality.

### Why the Assignment Specifies Specific Transforms

The assignment explicitly mentions:
- **Rotating right/left** → handles tilted handwriting
- **Moving by Δx, Δy** → handles off-center digits
- **5° increments** → systematic angle coverage
- **White noise** → handles sensor noise / low-quality scans

These are chosen because they match real sources of variation in the MNIST data collection process (different writers hold pens at different angles, write in different positions on the page).

---

## Deep Dive I — Understanding What "Label-Preserving" Means

A transform `T` is label-preserving for class `c` if:

```
For all x with label c:  T(x) also has label c
```

This is not always guaranteed. Examples where augmentation can break labels:

| Transform | Digit | Problem |
|---|---|---|
| Rotation +90° | 6 | Looks like a 9 |
| Rotation +90° | 9 | Looks like a 6 |
| Horizontal flip | 2 | Can look like a backward 2 |
| Horizontal flip | 3 | Looks like a mirrored 3 (invalid) |
| Horizontal flip | 5 | Looks like a 2 |

**Safe rotation range for MNIST:** ±15° is generally safe for all digits. Beyond ±30°, the 6/9 ambiguity becomes significant.

**This is why the assignment says:** "rotate like 5° right or left" — small angles only.

Always visually inspect your augmented images to verify label preservation before training.

---

## Deep Dive J — The Bias-Variance Tradeoff in the Results Table

When you fill the 3×4 table, here is the statistical story behind each pattern you should observe:

### Reading Down Each Column (Fixed Real Data, More Generated)

```
350 real + 0 gen    → baseline (high variance, may overfit)
350 real + 1000 gen → variance decreases significantly
350 real + 1500 gen → variance decreases further, diminishing returns
350 real + 2000 gen → minimal additional gain, plateau
```

The curve is concave because each additional augmented example is a transformed version of an already-seen image, adding less new information than the previous one.

### Reading Across Each Row (More Real Data, Fixed Generated Amount)

```
350 real  → accuracy lowest (insufficient real diversity)
750 real  → accuracy improves (more real diversity)
1000 real → accuracy highest (maximum real diversity)
```

Real data always provides more information than the same number of augmented copies because:
- Real images contain true distributional diversity.
- Augmented images are constrained to the orbit of the transforms you chose.
- If a transform you did not include (e.g., elastic distortion) is an important source of variation, augmentation won't help with it.

### The Interaction Effect

The **benefit of augmentation is largest when real data is small.** This is because:
- With 350 real images, the model is information-starved — augmentation fills a large gap.
- With 1000 real images, the model already has reasonable coverage — augmentation fills a smaller gap.

If you find that `acc(1000 real + 2000 gen)` is only slightly better than `acc(1000 real + 0 gen)`, this tells you that 1000 real images already provides sufficient intra-class diversity for LeNet-5 on MNIST.

---

## Deep Dive K — Cross-Entropy Loss: The Mathematical Motivation

### Why Not Use Mean Squared Error for Classification?

Mean squared error (MSE) for classification:

```
L_MSE = (1/N) Σ_i  ||y_i − p_i||²
```

**Problems:**
1. When the model is very wrong (p ≈ 0, y = 1), the gradient `∂L/∂p = 2(p − y) = −2` is bounded — it does not scale with confidence.
2. The loss surface is not well-suited to the probabilistic interpretation of softmax outputs.

### Cross-Entropy and Maximum Likelihood

Cross-entropy is the **negative log-likelihood** of the true labels under the model's predicted distribution:

```
L_CE = −log P(y | x; θ) = −Σ_k  y_k · log(p_k)
```

Training to minimize cross-entropy is equivalent to **maximum likelihood estimation** — you are finding the parameters θ that make the observed labels most probable.

### Numerical Stability — Log-Sum-Exp Trick

Computing `exp(z_k)` for large logits causes numerical overflow. The implementation uses the identity:

```
log softmax(z)_k = z_k − log(Σ_j exp(z_j))
                 = z_k − [max(z) + log(Σ_j exp(z_j − max(z)))]
```

Subtracting `max(z)` before exponentiating keeps values in a safe range. PyTorch's `nn.CrossEntropyLoss` does this automatically — it takes raw logits (not softmax outputs) as input.

---

## Deep Dive L — Batch Size, Epochs, and the Gradient Descent Variants

### Three Modes of Gradient Descent

**Batch Gradient Descent:**
- Compute gradient over the entire dataset before each update.
- `θ = θ − η · (1/N) Σ_{i=1}^N ∇L_i(θ)`
- Pros: Accurate gradient, stable convergence.
- Cons: Very slow for large datasets, cannot start learning until all data is seen.

**Stochastic Gradient Descent (SGD):**
- Compute gradient on a single example and update immediately.
- `θ = θ − η · ∇L_i(θ)`
- Pros: Very fast updates, can escape local minima due to noise.
- Cons: High variance in gradient estimates, noisy learning curve.

**Mini-Batch Gradient Descent (Used in Practice):**
- Compute gradient on a small batch of `B` examples (typically 32–256).
- `θ = θ − η · (1/B) Σ_{i=1}^B ∇L_i(θ)`
- Best of both worlds: reasonably accurate gradient, efficient GPU utilization.

### Epoch vs. Iteration

- **Iteration** = one mini-batch update (processes B images)
- **Epoch** = one complete pass through all training images

With 3,500 training images and batch size 64:
- Iterations per epoch = ⌈3,500 / 64⌉ = 55 iterations
- 20 epochs = 1,100 total parameter updates

### How to Choose the Number of Epochs

Too few epochs → underfitting (model not converged).  
Too many epochs → overfitting (model memorized training set).

For this problem, 20–50 epochs is typical for LeNet-5 on ReducedMNIST. Monitor the validation loss and use early stopping.

### The Role of Shuffling

Shuffling the training data before each epoch prevents the model from learning the order of the data instead of the content. Without shuffling, each batch always contains the same images in the same order — the model might oscillate between adapting to different digit groups rather than learning a unified representation.

In PyTorch `DataLoader(shuffle=True)` handles this automatically.

---

## Deep Dive M — Evaluating the Augmentation Pipeline: A Sanity Checklist

Before running all 12 experiments, verify your augmentation pipeline:

### Visual Check

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 6, figsize=(12, 6))
for row, digit in enumerate([3, 7, 9]):
    # Find one real image of this digit
    idx = np.where(real_labels == digit)[0][0]
    orig = real_imgs[idx]
    axes[row, 0].imshow(orig, cmap='gray')
    axes[row, 0].set_title(f'Digit {digit}\n(original)')
    for col in range(1, 6):
        aug = augment_image(orig)
        axes[row, col].imshow(aug, cmap='gray')
        axes[row, col].set_title(f'Aug {col}')

plt.tight_layout()
plt.savefig('augmentation_samples.png', dpi=100)
```

Verify that: (1) the digit is still recognizable, (2) each augmented copy looks different, (3) no copies are entirely black or white (noise level too high).

### Distribution Check

After augmentation, verify the training set remains class-balanced:

```python
from collections import Counter
counts = Counter(train_labels.tolist())
print(counts)
# Expected: {0: N, 1: N, 2: N, ..., 9: N}  (balanced)
```

An unbalanced training set would bias the model toward over-represented classes.

### Pixel Value Range Check

```python
print(f"Min: {train_imgs.min():.3f}, Max: {train_imgs.max():.3f}")
# Expected: Min: 0.000, Max: 1.000
```

If values are outside [0, 1] after augmentation (e.g., noise pushed them out), the model will receive unexpected inputs during inference (test images are normalized to [0, 1]).
