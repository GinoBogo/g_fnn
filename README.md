# Feedforward Neural Network
##### Personal notes and reflections

Used in thousands of applications, Feedforward Neural Networks are fundamental to deep learning. Their main advantage is structural flexibility, making them adaptable to various types of problems. A Feedforward Neural Network with at least one hidden layer and sufficient neurons can approximate any continuous function, demonstrating its versatility and power as a _universal approximator_ in modeling complex behaviors. Fully-connected Neural Networks are a subset of Feedforward Neural Networks and will be the focus of my notes. 

![Fig. 0](./resources/images/g_ffn_fig00.png)

Fully-connected Neural Networks, also referred to as Dense Neural Networks, are a type of artificial neural network where each neuron in one layer is connected to every neuron in the subsequent layer. However, this does not apply to the output layer, as its neurons are not connected to any following layer.

### Inputs of the $j$-th neuron

(1) $\ \ \ \ x_{ji}^{(k)} = y_{i}^{(k-1)}$

where:

- $0 \leq j \lt P_{k}$
- $0 \leq i \lt P_{k-1}$

and:

- $P_{k}$ is the number of neurons in layer $k$
- $P_{k-1}$ is the number of neurons in layer $k-1$

### Output of the $j$-th neuron

(2) $\ \ \ \ y_{j}^{(k)} = g^{k}(z_{j}^{(k)})$

where:

- $g^{(k)}$ is the **Activation Function** of layer $k$

and:

(3) $\ \ \ \ z_{j}^{(k)} = \sum_{i=0}^{P_{k-1}-1} w_{ji}^{(k)} \cdot y_{i}^{(k-1)} + b_{j}^{(k)}$

represents the linear combination of inputs, weights, and the **bias** term.

The bias is a constant term that allows the Activation Function to shift horizontally, either to the left or right, enabling the modeling of complex data patterns. Mathematically, it is equivalent to the product of the weight $w_{P_{k}j}^{(k)}$ and the virtual input $x_{P_{k}}^{(k)} = 1$.

Using (1) in (3) and writing the bias $b_{j}^{(k)}$ in terms of the weight $w_{P_{k}j}^{(k)}$ we have:

(4) $\ \ \ \ z_{j}^{(k)} = \sum_{i=0}^{P_{k-1}-1} w_{ji}^{(k)} \cdot x_{ji}^{(k)} + w_{jP_{k}}^{(k)} \cdot 1$

Follows a simple C code snippet that illustrates a way to implement the equation (4):

```C
/* Fully-connected Neural Network:
 * every neuron in one layer is connected to every neuron in the next layer.
 */

const int Ph = 7;  // number of neurons in layer h = k-1
const int Pk = 10; // number of neurons in layer k

float X[Pk][Ph];
float W[Pk][Ph + 1];
float Z[Pk];
float Y[Pk];

// Step 1: load X inputs (layer k) from Y outputs (layer k-1)
// ...

// Step 2: weighted sum of inputs and weights
for (int j = 0; j < Pk; ++j) {
    Z[j] = W[j][Ph];

    for (int i = 0; i < Ph; ++i) {
        Z[j] += W[j][i] * X[j][i];
    }
}

// Step 3: output calculation
for (int j = 0; j < Pk; ++j) {
    Y[j] = g(Z[j]);
}
```

Regarding the partial derivatives of $y$ and $z$ we have:

(5) $\ \ \ \ \frac{\partial y_{j}^{(k)}}{\partial z_{j}^{(k)}} = \frac{\partial g^{(k)}(z_{j}^{(k)})}{\partial z_{j}^{(k)}} = g'^{(k)}(z_{j}^{(k)})$


(6) $\ \ \ \ \frac{\partial z_{j}^{(k)}}{\partial w_{ji}^{(k)}} = y_{i}^{(k-1)}$

(7) $\ \ \ \ \frac{\partial z_{j}^{(k)}}{\partial y_{i}^{(k-1)}} = w_{ji}^{(k)}$

Their usefulness will become evident in the subsequent sections.

### Activation Functions
Activation Functions are mathematical equations that determine the output of a neural network's node and introduce non-linearity, enabling the network to model complex data patterns.

| Acronym | Full Name                            |
|---------|--------------------------------------|
| CNN     | Convolutional Neural Network         |
| FFN     | Feed-Forward Network                 |
| SFFN    | Shallow Feed-Forward Network         |
| RNN     | Recurrent Neural Network             |
| LSTM    | Long Short-Term Memory (network)     |

Some of the most commonly used Activation Functions and their layer-by-layer applicability are:

| Name       | Applicability                                |
|------------|----------------------------------------------|
| LINEAR     | for input layer (inputs value retaining)     |
| TANH       | for hidden layers (SFFN, RNN, LSTM)          |
| RELU       | for hidden layers (Deep FFN, CNN)            |
| LEAKY_RELU | for hidden layers (Deep FFN, CNN)            |
| PRELU      | for hidden layers (Deep FFN, CNN)            |
| SWISH      | for hidden layers (Deep FFN, CNN)            |
| ELU        | for hidden layers (Deep FFN, CNN)            |
| GELU       | for hidden layers (Deep FFN, Transformer)    |
| HARD_SWISH | for hidden layers (CNN, mobile models)       |
| SIGMOID    | for output layer (binary classification)     |
| SOFTMAX    | for output layer (multi-class classification)|

Normally, the input layer is considered a _virtual layer_, as its neurons do not physically exist in the real implementation of neural networks; instead, the inputs directly feed into the first hidden layer. In a rigorous mathematical representation, the input layer does exist and consists of neurons with a single input, weights of 1.0, no bias, and a LINEAR Activation Function.

An overview of the aforementioned Activation Functions, including their definitions and derivatives, for application in neural networks follows:

| Name | Definition | Derivative |
|--|-----|-----|
| LINEAR | $g(z) = z$ | $g'(z) = 1$ |
| TANH | $g(z) = \tanh(z)$ | $g'(z) = 1 - \tanh^2(z)$ |
| RELU | $g(z) = \max(0, z)$ | $g'(z) = 0 \ \ \ \text{if } z \leq 0; \ \ \ g'(z) = 1 \ \ \ \text{if } z > 0$ |
| LEAKY_RELU | $g(z) = \alpha z \ \ \ \text{if } z \leq 0; \ \ \ g(z) = z  \ \ \ \text{if } z > 0$ | $g'(z) = \alpha \ \ \ \text{if } z \leq 0; \ \ \ g'(z) = 1 \ \ \ \text{if } z > 0$ |
| PRELU | $g(z) = \beta z \ \ \ \text{if } z \leq 0; \ \ \ g(z) = z \ \ \ \text{if } z > 0$ | $g'(z) = \beta \ \ \ \text{if } z \leq 0; \ \ \ g'(z) = 1 \ \ \ \text{if } z > 0$ |
| SWISH | $g(z) = z \cdot \sigma(z)$ | $g'(z) = g(z) + \sigma(z) [1 - g(z)]$ |
| ELU | $g(z) = \alpha (e^z - 1) \ \ \ \text{if } z \leq 0; \ \ \ g(z) = z \ \ \ \text{if } z > 0$ | $g'(z) = g(z) + \alpha \ \ \ \ \text{if } z \leq 0; \ \ \ g'(z) = 1 \ \ \ \text{if } z > 0$ |
| GELU | $g(z) = 0.5 z [1 + \tanh(\sqrt{2/\pi}(z + 0.044715 z^3))]$ | $g'(z) = 0.5 [1 + \tanh(u)] + 0.5 z [1 - \tanh^2(u)] \sqrt{2/\pi}(1 + 0.134145 z^2)$, with $u = \sqrt{2/\pi}(z + 0.044715 z^3)$ |
| HARD_SWISH | $g(z) = z \cdot \frac{\text{clip}(z + 3, 0, 6)}{6}$ | $g'(z) = 0 \ \text{if } z \leq -3; \ \frac{2z + 3}{6} \ \text{if } -3 < z < 3; \ 1 \ \text{if } z \geq 3$ |
| SIGMOID | $g(z) = \sigma(z) = \frac{1}{1 + e^{-z}}$ | $g'(z) = \sigma(z) [1 - \sigma(z)]$ |
| SOFTMAX | $g(z_j) = \frac{e^{(z_j -z_{max})}}{\sum_i e^{(z_i -z_{max})}}$ | $g'(z_j) = g(z_j) [1 - g(z_j)]$ |

Leaky ReLU and PReLU look identical at first, but Leaky ReLU uses a fixed small slope ($\alpha$, typically 0.01) for negative values, while PReLU learns the slope ($\beta$) during training, providing more flexibility. Softmax should be used for the output layer in conjunction with a cross-entropy loss function. GELU (tanh approximation) is a smooth hidden-layer activation that saturates to the identity branch for $z \geq 10$ and to zero for $z \leq -10$, avoiding overflow in its derivative; Hard Swish is the piecewise clamped variant of Swish, using the one-sided subgradient at the $z = \pm 3$ kinks.

### CNN runner

A convolutional neural network (CNN) stacks convolution and pooling layers,
then passes the result to a dense network for the final answer. This is the
usual layout for image recognition and similar tasks.

### Training

Training is a repeated loop: make a guess, measure the error, and adjust the
weights to reduce that error. This library trains **one sample at a time**
using stochastic gradient descent (SGD), with optional momentum and a
decaying learning rate.

## Training order

For each sample, call these steps in this exact order:

1. `Step_Forward` — run the network and produce a guess.
2. `Step_Errors` — compare the guess with the expected answer and compute
   the error plus output gradients.
3. `Step_Adjust` — update learning rates for the next weight change (for
   example, apply decay).
4. `Step_Backward` — propagate the error backwards and update the weights.

Out-of-order calls are ignored. This keeps the training loop safe even if
something is called at the wrong time.

## Activation functions

An activation function adds a curve to a neuron's output. Without it, a
network could only learn straight-line relationships. Each activation below
includes a simple description and common real-world uses.

### Input and general purpose

- **Linear** — Keeps the value unchanged.  
  *Typical uses:* the input layer, regression tasks such as predicting a
  price or temperature, and feeding raw measurements into a network.

### Hidden layers

- **Tanh** — Squashes values into the range -1 to 1, centered at zero.  
  *Typical uses:* shallow networks and recurrent models (RNNs, LSTMs) for
  time-series forecasting and speech processing.

- **ReLU** — Keeps positive values and turns negatives into zero. Cheap and
  widely used.  
  *Typical uses:* image classifiers, face recognition, medical scan analysis,
  recommendation systems, and fraud detection. In remote sensing and satellite
  imagery analysis, it is a common hidden-layer choice for land-cover
  classification and building detection.

- **Leaky ReLU** — Like ReLU, but lets a small part of negative values
  through. Helps keep neurons from going silent.  
  *Typical uses:* deep image recognition and object detection, including
  satellite image analysis where plain ReLU can stall training.

- **PReLU** — Like leaky ReLU, but the negative slope is learned during
  training.  
  *Typical uses:* face recognition and image classification models that need
  extra flexibility, such as satellite image classification and segmentation.

- **Swish** — A smooth curve that often trains better than ReLU.  
  *Typical uses:* deep image classification and object detection (for
  example, EfficientNet-style models), including satellite image
  classification and object detection.

- **ELU** — Smooth like Swish, with negative values settling near -1.  
  *Typical uses:* image classification and generative image models, as well
  as satellite image classification and segmentation.

- **Softplus** — A smooth version of ReLU.  
  *Typical uses:* generative and Bayesian models (BNNs, GANs, VAEs) for image
  generation, uncertainty estimation, and anomaly detection, including change
  detection and anomaly analysis in satellite imagery.

- **GELU** — A smooth, softly weighted ReLU. Common in transformers.  
  *Typical uses:* chatbots, machine translation, text generation, code
  assistants, and other LLM applications. Also used in vision transformers for
  remote sensing image analysis, land-use classification, and change
  detection.

- **Hard Swish** — A cheap approximation of Swish, made for low-power
  hardware.  
  *Typical uses:* real-time object detection and image classification on
  phones and embedded devices, and on-board satellite image analysis such as
  fire, smoke, or infrastructure detection on low-power hardware.

### Output layers

- **Sigmoid** — Squashes values into the range 0 to 1, useful as a
  probability for yes/no answers.  
  *Typical uses:* spam vs. not spam, fraud vs. normal transaction, and
  disease present vs. absent. In satellite imagery it suits binary screening:
  fire vs. no fire, smoke vs. clear sky, or building vs. background (for
  example, military or critical-infrastructure detection).

- **Softmax** — Turns a whole layer's values into probabilities that sum to 1.  
  *Typical uses:* multi-class classification such as digit or object
  recognition, and choosing the next token in language models. For satellite
  imagery it supports land-cover and land-use mapping, separating buildings,
  vehicles, vegetation, water, and burn scars.

Note: convolution layers accept only elementwise activations, so PReLU and
Softmax cannot be used there.

## Measuring error

The dense `g_mlp` network supports two loss functions:

- **Mean squared error (MSE)** — The average squared difference between the
  guess and the correct answer. The default; suits regression.
- **Cross-entropy** — Measures how far predicted probabilities are from the
  correct class. Pairs with a Softmax output for classification.

## Reproducibility

Weights start from random values. The library uses a global pseudo-random
generator with optional explicit seeds, so the same seed and layout produce
the same initial weights and results every run. This is useful for tests,
debugging, and comparing experiments.

## Hot weight updates

The library can replace trained weights in a running model, for example to
push an update from a ground station to a satellite. Updates stay in place
and never allocate or re-alias buffers.

- **API**: use `g_layer_set_weights`, `g_mlp_set_weights`,
  `g_mlp_set_layer_weights`, `g_conv_set_weights`, or
  `g_cnn_set_weights`. Read current weights back with the matching
  `*_get_weights` functions.
- **Layout**: dense layers store weights row-major with the bias in the last
  column of each row. A network buffer concatenates its layers in order. A
  convolution buffer stores `w` then `b`. A CNN buffer stores convolution
  stages in order (each `w` then `b`), then the dense layers.
- **Validated before writing**: the length must match exactly, pointers must
  be non-NULL, and every value must be finite. Failed updates leave all
  weights unchanged.
- **Only between samples**: setters are accepted only at a sample boundary
  (all step flags clear). Getters are also allowed while running. There is no
  locking; callers must coordinate single-threaded use.
- **Momentum reset**: successful dense-layer updates clear the momentum
  velocity buffers for those layers.

## Modules

| File | Purpose |
|------|---------|
| `g_page.*` | Shared data containers: vectors, matrices, tensors, and layer pages. |
| `g_random.*` | Seeded pseudo-random generator used to initialize weights. |
| `g_neuron.*` | One neuron: pre-activation, activation, and derivatives. |
| `g_layer.*` | A layer of neurons bound to one page. |
| `g_mlp.*` | A dense feed-forward network made of chained layers. |
| `g_conv.*` | 2-D convolution layer with training support. |
| `g_pool.*` | 2-D max-pooling layer. |
| `g_cnn.*` | CNN runner: convolution/pooling stages plus a dense head. |

Each module has a `.h` header describing its public API and a `.c` file with
the implementation.

## Pseudo-class docs

Simple, beginner-friendly docs for each module:

- [`g_neuron`](src/docs/g_neuron.md) — one neuron (smallest calculation unit)
- [`g_layer`](src/docs/g_layer.md) — a group of neurons (one layer)
- [`g_mlp`](src/docs/g_mlp.md) — a dense feed-forward network made of chained layers
- [`g_conv`](src/docs/g_conv.md) — 2D convolution layer (kernels/filters)
- [`g_pool`](src/docs/g_pool.md) — 2D max-pooling layer
- [`g_cnn`](src/docs/g_cnn.md) — CNN runner (conv/pool stages + dense head)
- [`g_page`](src/docs/g_page.md) — shared data containers and settings
- [`g_random`](src/docs/g_random.md) — random number helper (seeding/reproducibility)

## Basic usage flow

1. **Bind** — call the module's `*_bind()` function once to bind its function
   pointers (for example, `g_mlp_bind()`).
2. **Set up** — fill in the struct configuration and point its buffers at
   your own float arrays.
3. **Create** — call `Create()` to validate the layout and prepare internal
   state.
4. **Initialize weights** — call `Init_Weights()` or, for repeatable results,
   `Init_Weights_Seeded()`.
5. **Train** — for each sample, run the four training steps in order. Repeat
   over your data for as many epochs as needed.
6. **Clean up** — call `Destroy()` when finished.

---

Author: Gino Francesco Bogo
