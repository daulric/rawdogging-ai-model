Running head: MATH TO MODEL

<div align="center">

# Math to Model

Ulric Aird  
Independent Researcher  

**Author Note**  
Ulric Aird https://orcid.org/0009-0006-3886-6549  
The author conducted this work without any external funding and without affiliation with any institution or company.  

</div>

---

## Abstract

*Math to Model* documents a first-principles investigation of how neural networks work under the hood without relying on high-level abstractions such as TensorFlow's `model.fit()` or PyTorch's `torch.nn`. Starting from a single scalar equation ($y = mx + b$) and rectification ($\max(0, y)$) in TypeScript, the `rawdogging-ai-model` project was rebuilt in Rust and WebGPU (`wgpu`) to implement activation functions (ReLU, Sigmoid, Softmax, and GELU), dense layers, 2D convolutional and pooling layers, 11 gradient-based optimizers, subword tokenization, and a Generative Pre-trained Transformer (GPT). Using 108 Git commits, engineering notes, and dataset sources as an audit trail, this paper examines both the core mathematical primitives and the hardware constraints—such as host RAM ceilings and GPU workgroup limits—that shape model design. Combining these primitives produced working vision and language models, including a Cat vs. Dog image classifier and a conversational GPT, demonstrating that understanding math and hardware together turns unseen training failures into solvable engineering problems.

*Keywords:* neural networks, neuron, activation functions, Rust, WebGPU, convolutional neural networks, transformers, byte-pair encoding

---

## Math to Model

### Background

Artificial intelligence systems are taught and executed using abstractions—such as `model.fit()` in TensorFlow and `torch.nn` in PyTorch, which are machine learning frameworks in Python that use a C++ engine underneath, autograd engines, and prepackaged GPU kernels—that hide the underlying learning process. While these tools accelerate development on a production scale, they create a learning gap between knowing how to invoke a neural network and understanding how a neural network actually learns from raw numbers.

Over the 2026 winter vacation, the `rawdogging-ai-model` GitHub repository was created. As stated in the repository's description ([readme.md](../readme.md)), "it may look like im reinventing the wheel, but the purpose is to learn how ai and the math behind it works under the hood" (Aird, 2026). The project evolved from a singular neuron prototype computing $y = mx + b$ with $\max(0, y)$ in TypeScript to a Rust and WebGPU (`wgpu`) machine learning engine for system-level implementation. While working on the project, we implemented dense multi-layer perceptrons, 2D convolutional neural networks (CNNs) with max and global average pooling, gradient-based optimizers, subword tokenization, and a simple Generative Pre-trained Transformer (GPT) trained on hundreds of megabytes of corpora and fine-tuned for conversational question answering. Every failure, hardware limit, and breakthrough was recorded in real time through Git commit messages and engineering notes, turning the repository into an audit trail of how mathematics becomes a working model.

### Problem Statement

Modern machine learning frameworks condense computational differentiation, tensor memory layout, and GPU kernel execution. While convenient for production development, these wrappers hide why models fail to train, why initial cross-entropy loss starts at a predictable logarithmic constant, and why hardware limitations—such as GPU workgroup limits and a user's RAM limit—decide the model and data-pipeline design. Without building these basic tools yourself, you end up guessing at settings instead of fixing the real math or hardware problems when training fails.

### Thesis Statement

Building machine learning models from the ground up in Rust proves that performance relies as much on hardware limits such as RAM and GPU speed as it does on math. Seeing how both work together turns unseen failures into solvable engineering issues.

---

## Core Mathematical Building Blocks

### The Neuron and Matrix Generalization

Development began on December 14, 2026 (`ca44e2f`, `846528f`) with the simplest unit of a neural network: a single neuron computing a linear transformation followed by a rectification step. Conceptually, a single-input neuron follows the graph formula, while a multi-input neuron in code loops over every input-weight pair before adding the bias:

- **Graph Formula:** $y = mx + b, \quad a = \max(0, y)$
- **In Practice:** $y = \text{loop}(mx) + b, \quad a = \max(0, y)$

Here, $m$ is the weight, $x$ is the input, $b$ is the bias shift, and $\max(0, y)$ is the Rectified Linear Unit (ReLU). In [core/neuron.rs](../core/neuron.rs), each `Neuron` can take any number of inputs (`size`), looping over each input-weight pair to accumulate $z = b + \sum_i w_i x_i$ before applying the activation function to produce one output. To produce multiple outputs across many neurons at once—such as classifying images or predicting token probabilities—[core/layers/dense_layer.rs](../core/layers/dense_layer.rs) stacks multiple `Neuron` instances into a `Dense` layer, generalizing the equation to matrix-vector form:

$$\mathbf{a} = \text{ReLU}(W\mathbf{x} + \mathbf{b})$$

In [core/neuron.rs](../core/neuron.rs), each `Neuron` stores a weight vector (`weights: Matrix`), a scalar `bias: f64`, and caches its pre-activation (`last_z`) and post-activation (`last_output`) values so backpropagation can compute gradients. Weight initialization scales with input size: ReLU neurons use He scaling ($\sqrt{2 / \text{size}}$) to keep signal variance stable across rectified layers, while other activations use $\sqrt{1 / \text{size}}$ scaling.

### Activation Functions

Activation functions introduce non-linearity so stacked layers can learn complex patterns instead of collapsing into a single linear equation. Implemented in [core/activation.rs](../core/activation.rs), the codebase uses four core activations:

1. **ReLU:** $f(x) = \max(0, x)$, with derivative $f'(x) = \mathbb{I}(x > 0)$. Simple and fast, but its sharp cutoff at $0$ zeroes out negative values, which can cause inactive ("dead") neurons and lost information (`b9696c1`).
2. **Sigmoid:** $\sigma(x) = \frac{1}{1 + e^{-x}}$, with derivative $a(1 - a)$, mapping values smoothly into $(0, 1)$.
3. **Softmax:** $\text{softmax}(z_i) = \frac{e^{z_i - \max(\mathbf{z})}}{\sum_j e^{z_j - \max(\mathbf{z})}}$, introduced in commit `85a5e05` to convert raw output scores into a probability distribution over classes.
4. **GELU (Gaussian Error Linear Unit):** Added on December 27, 2026 (`b9696c1`) to replace ReLU's sharp turn with a smooth curve that keeps small negative values active:

$$\text{GELU}(x) \approx 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

Using GELU reduced neuron inactivity and helped stabilize text generation in the Transformer.

### Loss and the $\ln(C)$ Baseline

Before backpropagation adjusts any weights, a randomly initialized classifier assigns roughly equal probability ($1/C$) to each of its $C$ output classes. Under categorical cross-entropy loss, the initial loss is therefore predictable:

$$\mathcal{L}_{\text{init}} = -\sum_{i=1}^{C} y_i \ln\left(\frac{1}{C}\right) = \ln(C)$$

For example, in a binary classifier ($C = 2$), initial cross-entropy loss begins near $\ln(2) \approx 0.693$, while a 36-output classifier ($C = 36$) begins near $\ln(36) \approx 3.5835$ (`8a3a5ff`, December 22, 2026). Recognizing this identity confirmed that the forward pass and softmax math were working properly and that the optimizer—not the loss calculation—needed improvement.

### Layers, Optimizers, and Transformers

Building on individual neurons and activations, the codebase groups them into higher-level structures:

- **Dense Layers ([dense_layer.rs](../core/layers/dense_layer.rs)):** Stacks of neurons where every input connects to every neuron in the layer.
- **Convolutional & Pooling Layers ([convolutional_layer.rs](../core/layers/convolutional_layer.rs), [pooling_layer.rs](../core/layers/pooling_layer.rs)):** `Conv2DLayer` glides $3 \times 3$ filters across 3D image tensors (`[channels][height][width]`) to detect local edges and textures, while `MaxPool2DLayer` and `GlobalAvgPool2D` shrink spatial dimensions and reduce parameter count.
- **Optimizers ([core/optimizer/](../core/optimizer/)):** Eleven update rules behind a shared `Optimizer` trait (`sdg`, `momentum`, `nesterov`, `adagrad`, `rmsprop`, `adadelta`, `adam`, `adamw`, `nadam`, `lion`, and `linear`) that use backpropagated gradients to adjust weights and descend the loss curve.
- **Transformers & BPE ([core/transformer/](../core/transformer/), [core/gpt/](../core/gpt/)):** Attention blocks, feed-forward networks (FFNs), layer normalization, and a Byte-Pair Encoding (BPE) subword tokenizer (`af150a1`) that groups frequent character pairs into subword tokens.

### Moving to Rust and WebGPU (`wgpu`)

Early prototypes in TypeScript were rewritten in Rust (`612798d` – `c352ad7`, December 16, 2026) for speed and direct memory control. Because training on images and large text corpora sequentially on a CPU took too long (`8b1691c`), core operations were moved to WGSL compute shaders via `wgpu` (`0160fca`, `ebbd84a`), switching buffers from `f64` to `f32` (`7b1f118`) and streaming data in mini-batches and token chunks (`799c8c9`, `ac81ac7`) so training would not exhaust system RAM.

---

## Projects Built From These Primitives

**Table 1**  
*Summary of Projects Built, Core Building Blocks Used, and Data Sources*

| Project & Binary | Core Building Blocks | Dataset & Source | Key Outcome / Observation |
| :--- | :--- | :--- | :--- |
| **Cat vs. Dog Classifier** (`image_detection.rs`) | `Conv2DLayer`, `MaxPool2DLayer`, `GlobalAvgPool2D`, ReLU, Softmax, Dense head | Cat & dog image dataset (`laxmimerit`, n.d.) and Wikimedia Commons (`Wikimedia Commons`, n.d.), augmented to ~10,133 images via `distort_images.rs` and `low_quality_images.rs` | Baseline `8 -> 16 -> 32` CNN reached **68.1%** test / **68.4%** overall accuracy, showing capacity underfitting |
| **Natural Language GPT** (`text_generation.rs`) | BPE Tokenizer (`vocab.rs`), Causal Attention, GELU FFN, RMSNorm, `StreamingTokenLoader` | External English corpora (Mendeley Data, n.d.; Norvig, n.d.; Project Gutenberg, n.d.; roneneldan, n.d.; sh0416, n.d.; Tatoeba, n.d.; University of Leipzig Wortschatz, n.d.) | Trained 4-layer (`d_model=128`, `n_heads=8`, `ctx=1024`) GPT; epoch `30/100` took ~2h 30m streaming (`59cacd0`) |
| **Conversational Chat & Tools** (`chat_finetune.rs`, `chat_cli.rs`) | Pretrained GPT weights, low-LR fine-tuning (`6e-5 -> 1e-5`), deterministic tools (`calc.rs`, `search.rs`, `time.rs`) | External dialogue and instruction corpora (roskoN, n.d.; yahma, n.d.) formatted into Q/A and paraphrase pairs | Fine-tuned `gpt_weights.json` into `gpt_chat_weights.json` for Q/A and paraphrasing (`9f24f81`); paired with `gpt_chat.html` |

*Note.* Raw training datasets under `data/` are excluded from the public GitHub repository via `.gitignore`; external dataset URLs are listed in the References section.

### Cat vs. Dog Image Classification

Using `Conv2DLayer` and pooling layers on 10,133 cat and dog images—sourced from the `dog-cat-full-dataset` repository (`laxmimerit`, n.d.) and Wikimedia Commons (`Wikimedia Commons`, n.d.) and expanded via `distort_images.rs` and `low_quality_images.rs` (`64x64` RGB, 80/20 split, 120 epochs, vanilla SGD at `lr = 0.01`)—the baseline `8 -> 16 -> 32` CNN achieved **68.1% held-out test accuracy** (1,381/2,028) and **68.4% overall accuracy** (6,931/10,133) ([improving_cnn_accuracy.md](improving_cnn_accuracy.md)). Because test and overall accuracy were nearly identical, the model was capacity-limited rather than overfitting, motivating wider conv stacks (`16 -> 32 -> 64 -> 128`), `128x128` inputs, and data augmentation.

### Natural Language GPT and Conversational Fine-Tuning

Early character-level text models struggled to form coherent sentences (`599542b`, `7ffd1a6`). Switching to BPE subword tokenization (`af150a1`), adding GELU (`b9696c1`), and streaming `262,144`-token chunks (`core/gpt/stream.rs`) enabled training a 4-layer causal GPT (`d_model = 128`, `n_heads = 8`, `d_ff = 512`, `context = 1024`) on combined corpora from Mendeley, Leipzig Wortschatz, Project Gutenberg, Peter Norvig's `big.txt`, Tatoeba, AG News, and TinyStories ([text_generation.rs](../src/bin/text_generation.rs)). The pretrained weights (`out/natural_language/gpt_weights.json`) were then fine-tuned at a lower learning rate (`6e-5 -> 1e-5`, 20 epochs) on DailyDialog and Alpaca Cleaned formatted into Q/A and paraphrase pairs ([chat_finetune.rs](../src/bin/chat_finetune.rs)) to produce `out/conversational/gpt_chat_weights.json`, powering both `chat_cli.rs` and [gpt_chat.html](../visualizer/gpt_chat.html).

---

## Conclusion

Starting from $y = mx + b$ and $\max(0, y)$, every model in `rawdogging-ai-model` was constructed by combining a small set of core mathematical primitives: weighted sums, non-linear activations (ReLU, Sigmoid, Softmax, GELU), gradient-based optimizers, convolutional/pooling filters, and Transformer attention blocks. Tracing these components across 108 commits shows how the same math—paired with Rust, WebGPU shaders, and carefully sourced datasets—scales from a single neuron to image classifiers and conversational language models.

---

## References

Aird, U. (2026). *rawdogging-ai-model* (Commits `ca44e2f`–`addd36f`) [Source code]. GitHub. https://github.com/daulric/rawdogging-ai-model

laxmimerit. (n.d.). *dog-cat-full-dataset* [Dataset]. GitHub. https://github.com/laxmimerit/dog-cat-full-dataset

Mendeley Data. (n.d.). *English Sentences Dataset* (`jnb2xp9m4r/2`) [Dataset]. https://data.mendeley.com/datasets/jnb2xp9m4r/2

Norvig, P. (n.d.). *big.txt* [Text corpus]. https://norvig.com/big.txt

Project Gutenberg. (n.d.). *Project Gutenberg eBooks (IDs 11, 84, 98, 174, 345, 1342, 1661, 1952, 2542, 2701)* [Text corpus]. https://www.gutenberg.org/cache/epub

roneneldan. (n.d.). *TinyStories* (`TinyStoriesV2-GPT4-valid.txt`) [Dataset]. Hugging Face. https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

roskoN. (n.d.). *DailyDialog* (`train.zip`) [Dataset]. Hugging Face. https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip

sh0416. (n.d.). *AG News* (`train.jsonl`) [Dataset]. Hugging Face. https://huggingface.co/datasets/sh0416/ag_news/resolve/main/train.jsonl

Tatoeba. (n.d.). *English sentences* (`eng_sentences.tsv.bz2`) [Dataset]. https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2

University of Leipzig Wortschatz. (n.d.). *English Corpora* [Dataset]. https://wortschatz.uni-leipzig.de/en/download/English

Wikimedia Commons. (n.d.). *Cat and dog media categories (Humorous_cats, Lolcats, and related pet categories)* [Image dataset]. https://commons.wikimedia.org

yahma. (n.d.). *Alpaca Cleaned* (`alpaca_data_cleaned.json`) [Dataset]. Hugging Face. https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json
