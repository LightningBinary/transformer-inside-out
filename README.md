# Transformer Inside-Out

**A mathematical visualizer of the Transformer's inner data flow.**

Every matrix is visible. Every computation step is transparent. Watch a single-layer Transformer process text from tokenization through attention to next-token prediction — with real trained weights that actually work.

![Home Page](screenshots/00-home.png)

## Overview

Transformer Inside-Out walks you through the 8 stages of a Transformer's forward pass, displaying every intermediate matrix as a live, hoverable heatmap. The model uses an 8-dimensional embedding space and a vocabulary of 31 words, trained via full backpropagation on a small corpus.

### Architecture

```
Input Text → Tokenization → Embedding (8-d) + Positional Encoding
    ↓
Q = X·Wq    K = X·Wk    V = X·Wv    (Linear Projections)
    ↓
Attention Scores = Q·K^T / √d
    ↓
Softmax → Attention Weights
    ↓
Attention Output = Weights · V
    ↓
Residual Connection + LayerNorm
    ↓
Feed-Forward Network (8 → 32 → 8)
    ↓
Output Head: last hidden · W_out → Logits → Softmax → Probabilities
```

## The 8 Stages

### Stage 1 — Tokenization & Input Embedding
Tokens are split, mapped to IDs, and each ID looks up an 8-dimensional embedding vector from a learned table.

![Stage 1](screenshots/01-stage1.png)

### Stage 2 — Positional Encoding
Sinusoidal position signals (sin/cos at different frequencies) are added to the embeddings, giving the Transformer awareness of token order.

![Stage 2](screenshots/02-stage2.png)

### Stage 3 — Linear Projection (Q, K, V)
The positioned embedding X is projected through three weight matrices to produce Query (Q), Key (K), and Value (V) — the three "views" that drive attention.

![Stage 3](screenshots/03-stage3.png)

### Stage 4 — Self-Attention Scores
Q × K^T produces raw attention scores. Each cell (i,j) measures how much token i should "attend to" token j.

![Stage 4](screenshots/04-stage4.png)

### Stage 5 — Softmax & Weight Distribution
Scores are scaled by 1/√d_k, then row-wise Softmax converts them to probability distributions. Each row sums to 1.0. Click a token to see its attention distribution as a pie chart and bar chart.

![Stage 5](screenshots/05-stage5.png)

### Stage 6 — Residual Connection & LayerNorm
The attention output is added back to the original input (residual/skip connection), then layer-normalized. Each row ends up with near-zero mean and near-unit variance.

![Stage 6](screenshots/06-stage6.png)

### Stage 7 — Feed-Forward Network
Each token's representation passes through an MLP: expand 8→32, apply ReLU (zeroing negatives), then compress 32→8. This adds non-linear learning capacity per position.

![Stage 7](screenshots/07-stage7.png)

### Stage 8 — Output Head & Prediction
The last token's hidden state is projected through W_out (31×8) to produce logits over the entire vocabulary. Softmax converts these to probabilities. Adjust the temperature slider to see its effect on the distribution.

![Stage 8](screenshots/08-stage8.png)

## Features

- **Live Matrix Visualization**: Every intermediate matrix is rendered as a Canvas heatmap with hover crosshair inspection
- **Multi-view Toggle**: Stage 2 lets you toggle between E (embedding), PE (position), and E+PE (combined)
- **Animation Controls**: Stage 3 has a "play" button that animates the row-by-row matrix multiplication
- **Interactive Attention**: Stage 5 shows pie charts and bar charts for any token's attention distribution
- **Temperature Slider**: Stage 8 lets you adjust softmax temperature and see real-time probability changes
- **Formula Breakdown**: Stage 8 shows the exact computation: last hidden state → W_out → logits → softmax
- **Variable Sequence Length**: Supports 1–16 tokens (just type any phrase)
- **Real Trained Weights**: The model weights are trained with full backpropagation through attention, FFN, and output layers (82% training accuracy)

## Training

The model weights are not random — they are trained using a custom Python implementation (`train.py`) that performs full forward and backward propagation through:

- QKV linear projections
- Scaled dot-product attention with softmax
- Residual connection and LayerNorm
- Feed-forward network (ReLU)
- Output projection and cross-entropy loss

Training data is a curated corpus of ~200 samples covering common word patterns from the 31-word vocabulary. The training uses SGD with L2 weight decay to prevent overfitting.

### Sample Predictions

| Input | Top Prediction | Confidence |
|-------|---------------|------------|
| `the cat sat` | **on** | 99% |
| `it was too` | **tired** | 99% |
| `the dog ran` | **in** | 97% |
| `this is` | **a** | 54% |
| `a cat and the mat` | **and** | 37% |
| `...was too` (long context) | **tired** | 83% |

## Getting Started

```bash
# Install dependencies
npm install

# Start the development server
npm run dev

# Open http://localhost:5173 in your browser
```

### Build for production

```bash
npm run build
npm run preview
```

### Retrain the weights

```bash
# Requires Python 3 with numpy
python train.py

# The script outputs TypeScript-ready weight matrices.
# They are automatically written to src/engine/weights.ts
```

## Project Structure

```
transformer-visualizer/
├── src/
│   ├── components/        # Reusable UI components
│   │   ├── MatrixDisplay.tsx   # Canvas matrix heatmap
│   │   ├── StageContainer.tsx  # Stage layout wrapper
│   │   ├── FlowArrow.tsx       # Flow/arrow components
│   │   ├── SideNav.tsx         # Right-side stage navigation
│   │   └── HomeSection.tsx     # Input section
│   ├── stages/            # 8 stage components (one per pipeline step)
│   │   ├── Stage1_InputEmbedding.tsx
│   │   ├── Stage2_PositionalEncoding.tsx
│   │   ├── Stage3_LinearProjection.tsx
│   │   ├── Stage4_SelfAttention.tsx
│   │   ├── Stage5_SoftmaxWeighting.tsx
│   │   ├── Stage6_AddNorm.tsx
│   │   ├── Stage7_FeedForward.tsx
│   │   └── Stage8_OutputHead.tsx
│   ├── engine/            # Core math engine
│   │   ├── transformer.ts      # Pipeline orchestration
│   │   ├── tokenizer.ts        # Tokenization + embeddings
│   │   ├── matrix.ts           # Matrix operations
│   │   ├── positional.ts       # Positional encoding
│   │   └── weights.ts          # Trained weight matrices
│   ├── store/
│   │   └── TransformerContext.tsx  # React state management
│   ├── types/
│   │   └── index.ts
│   ├── App.tsx
│   └── main.tsx
├── train.py                # Python training script (full backprop)
├── screenshots/            # Screenshots for documentation
└── package.json
```

## Technology Stack

- **Frontend**: React 18, TypeScript, Vite
- **Visualization**: HTML Canvas (custom matrix heatmap rendering)
- **Math**: No external ML libraries — all matrix operations are hand-implemented in TypeScript
- **Training**: Python (standard library only — numpy-style math with list comprehensions)
- **Animations**: Custom requestAnimationFrame-based interpolation

## License

MIT
