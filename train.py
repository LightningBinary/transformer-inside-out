"""
Train a tiny 8-dim, single-layer Transformer using full SGD
backpropagation through attention and FFN. Exports trained weights.
"""
import json, math, random, sys

DIM = 8
LR = 0.005       # lower learning rate to avoid extreme weights
WEIGHT_DECAY = 3e-3  # L2 regularization to prevent extreme probabilities
EPOCHS = 3000

VOCAB = [
    '<PAD>','<UNK>','<BOS>','<EOS>',
    'the','cat','sat','on','mat','dog','ran','in','sun','a',
    'is','was','and','with','of','this','that','it','he','she',
    'did','not','cross','street','because','too','tired',
]
VOCAB_SIZE = len(VOCAB)
V2I = {w:i for i,w in enumerate(VOCAB)}

def hash_code(s):
    h = 0
    for c in s:
        h = ((h << 5) - h) + ord(c)
        h &= 0xffffffff
    return abs(h)

# ── Embedding table (matches tokenizer.ts) ──
emb_seeds = [hash_code(w) or (i * 9973 + 7919) for i, w in enumerate(VOCAB)]
emb_table = []
for seed in emb_seeds:
    s = seed
    row = []
    for _ in range(DIM):
        s = (s * 1664525 + 1013904223) & 0xffffffff
        row.append(((s & 0xffffffff) / 0xffffffff) * 2 - 1)
    emb_table.append(row)

def positional_encoding(seq_len):
    pe = []
    for pos in range(seq_len):
        row = []
        for i in range(DIM):
            angle = pos / (10000 ** ((2 * (i // 2)) / DIM))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe

# ── Corpus ──
# Each word in this corpus MUST appear followed by something at least once,
# so the model learns what token to predict next for every vocabulary word.
CORPUS = [
    # Core patterns with "mat" NOT at sentence end
    "the cat sat on the mat and the dog sat on the mat",
    "the dog ran in the sun and the cat ran in the sun",
    "a cat sat on the mat with the dog",
    "a cat and a dog sat on the mat",
    "the cat is on the mat and the dog is in the sun",
    "the dog is in the sun with the cat",
    # "mat" followed by more words
    "a cat sat on the mat and ran in the sun",
    "the mat and the sun is in the street",
    "it was too tired it did not cross the street",
    # "sun" followed by more words
    "a dog ran in the sun and a cat sat on the mat",
    "the sun and the mat is in the street",
    "the cat sat on the mat in the sun",
    # Standard patterns
    "this is a cat",
    "that is a dog",
    "he ran in the sun",
    "she sat on the mat",
    "it was too tired",
    "he was too tired",
    "she was too tired",
    "the cat was too tired",
    "the dog was too tired",
    # The full demo sentence (no punctuation issues)
    "the cat did not cross the street because it was too tired",
    # Extra variety
    "the cat ran in the sun and the dog sat on the mat",
    "a dog and a cat sat on the mat",
    "the cat is with the dog in the sun",
    "the cat sat on the mat in the street",
    # Ensure "cross" has a follow-up
    "the cat did not cross the street",
    "the dog did not cross the mat",
]

def tokenize(text):
    words = text.lower().strip().split()
    return [V2I[w] for w in words]

# Training pairs: (input_ids, target_id)
data = []
for s in CORPUS:
    ids = tokenize(s)
    for i in range(len(ids) - 1):
        data.append((ids[:i+1], ids[i+1]))

print(f"Samples: {len(data)}")

# ── Init weights (all random, small) ──
random.seed(42)
def randn(rows, cols, scale=0.1):
    return [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]

Wq  = randn(DIM, DIM)
Wk  = randn(DIM, DIM)
Wv  = randn(DIM, DIM)
Wff1 = randn(DIM, DIM * 4)
Wff2 = randn(DIM * 4, DIM)
Wout = randn(VOCAB_SIZE, DIM)

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(A[0]))) for j in range(len(B[0]))] for i in range(len(A))]

def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def mat_scale(A, s):
    return [[v * s for v in row] for row in A]

def vec_dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def vec_add(a, b):
    return [a[i] + b[i] for i in range(len(a))]

def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]

def softmax_grad(probs):
    n = len(probs)
    J = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            J[i][j] = probs[i] * ((1.0 if i == j else 0) - probs[j])
    return J

def relu(x):
    return [max(0, v) for v in x]

def relu_grad(x):
    return [1.0 if v > 0 else 0.0 for v in x]

def layer_norm(x):
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean)**2 for v in x) / n
    std = math.sqrt(var + 1e-5)
    return [(v - mean) / std for v in x], mean, std

# ── Full forward + backward ──
def forward_backward(seq_ids, target, lr):
    global Wq, Wk, Wv, Wff1, Wff2, Wout
    n = len(seq_ids)
    
    # ── Embed ──
    E = [emb_table[i][:] for i in seq_ids]
    PE = positional_encoding(n)
    X = mat_add(E, PE)  # n × DIM
    
    # ── QKV ──
    Q = mat_mul(X, Wq)
    K = mat_mul(X, Wk)
    V = mat_mul(X, Wv)
    
    # ── Attention ──
    scale = 1.0 / math.sqrt(DIM)
    raw_scores = [[vec_dot(Q[i], K[j]) * scale for j in range(n)] for i in range(n)]
    attn_weights = [softmax(row) for row in raw_scores]
    # Attn = weights × V
    Attn = [[sum(attn_weights[i][k] * V[k][j] for k in range(n)) for j in range(DIM)] for i in range(n)]
    
    # ── Residual ──
    Res = mat_add(X, Attn)
    
    # ── LayerNorm ──
    Norm = []
    norm_params = []
    for r in range(n):
        nr, mean, std = layer_norm(Res[r])
        Norm.append(nr)
        norm_params.append((mean, std))
    
    # ── FFN ──
    H1 = [relu([sum(Norm[r][k] * Wff1[k][c] for k in range(DIM)) for c in range(DIM*4)]) for r in range(n)]
    FFN = [[sum(H1[r][k] * Wff2[k][c] for k in range(DIM*4)) for c in range(DIM)] for r in range(n)]
    
    # ── Output ──
    h_last = FFN[-1]
    logits = [sum(h_last[k] * Wout[c][k] for k in range(DIM)) for c in range(VOCAB_SIZE)]
    probs = softmax(logits)
    loss = -math.log(probs[target] + 1e-10)
    
    # ── BACKWARD ──
    # Cross-entropy gradient
    dlogits = [probs[i] - (1.0 if i == target else 0.0) for i in range(VOCAB_SIZE)]
    
    # Wout: outer(dlogits, h_last)
    dWout = [[dlogits[i] * h_last[j] for j in range(DIM)] for i in range(VOCAB_SIZE)]
    
    # gradient into h_last: sum over vocab of dlogits[c] * Wout[c][j]
    dh_last = [sum(dlogits[c] * Wout[c][j] for c in range(VOCAB_SIZE)) for j in range(DIM)]
    
    # ── Back through FFN ──
    # FFN[-1] = sum over k of H1[-1][k] * Wff2[k][j]
    dH1_last = [sum(dh_last[j] * Wff2[k][j] for j in range(DIM)) for k in range(DIM*4)]
    # ReLU gradient on H1[-1]
    relu_g = relu_grad([sum(Norm[-1][k] * Wff1[k][c] for k in range(DIM)) for c in range(DIM*4)])
    dH1_last = [dH1_last[k] * relu_g[k] for k in range(DIM*4)]
    
    # Wff2: outer(H1[-1], dh_last)
    dWff2 = [[H1[-1][k] * dh_last[j] for j in range(DIM)] for k in range(DIM*4)]
    
    # Wff1: outer(Norm[-1], dH1_last)
    dWff1 = [[Norm[-1][i] * dH1_last[k] for k in range(DIM*4)] for i in range(DIM)]
    
    # grad into Norm[-1]
    dNorm_last = [sum(dH1_last[c] * Wff1[i][c] for c in range(DIM*4)) for i in range(DIM)]
    
    # ── Back through LayerNorm ──
    mean, std = norm_params[-1]
    n_ = DIM
    dRes_last = []
    for i in range(n_):
        grad = 0.0
        for j in range(n_):
            term1 = -1.0/n_ if i != j else (1.0 - 1.0/n_)
            term2 = -(Res[-1][i] - mean) * (Res[-1][j] - mean) / (n_ * std * std)
            grad += dNorm_last[j] * (term1 + term2) / std
        dRes_last.append(grad)
    
    # ── Back through residual: Res = X + Attn, X is fixed (not learned) ──
    # dAttn_last = dRes_last (since X gradient not needed)
    dAttn_last = dRes_last[:]
    
    # ── Back through attention for last token ──
    # Attn[-1] = sum_k attn_weights[-1][k] * V[k]
    # dV[k] += attn_weights[-1][k] * dAttn_last (for each k)
    dV = [[0.0]*DIM for _ in range(n)]
    for k in range(n):
        aw = attn_weights[-1][k]
        for j in range(DIM):
            dV[k][j] += aw * dAttn_last[j]
    
    # Attention weights gradient
    d_aw = [sum(dAttn_last[j] * V[k][j] for j in range(DIM)) for k in range(n)]
    
    # Softmax gradient for last row of attention weights
    # raw_scores[-1] are the logits for the softmax
    sm_grad_mat = softmax_grad(attn_weights[-1])
    d_raw_scores_last = [sum(d_aw[k] * sm_grad_mat[k][i] for k in range(n)) for i in range(n)]
    d_raw_scores_last = [v * scale for v in d_raw_scores_last]  # unscale
    
    # raw_scores[-1][j] = Q[-1] · K[j]
    # dQ_last += sum_j d_raw_scores[-1][j] * K[j]
    # dK[j] += d_raw_scores[-1][j] * Q[-1]
    dQ_last = [sum(d_raw_scores_last[j] * K[j][k] for j in range(n)) for k in range(DIM)]
    dK = [[0.0]*DIM for _ in range(n)]
    for j in range(n):
        for k in range(DIM):
            dK[j][k] += d_raw_scores_last[j] * Q[-1][k]
    
    # ── Back through QKV projections ──
    # Q = X · Wq, K = X · Wk, V = X · Wv
    # dWq[a][j] = X[-1][a] * dQ_last[j]  (only last token contributes)
    dWq = [[dQ_last[j] * X[-1][i] for j in range(DIM)] for i in range(DIM)]
    
    dWk = [[0.0]*DIM for _ in range(DIM)]
    for j in range(n):
        for a in range(DIM):
            for b in range(DIM):
                dWk[a][b] += dK[j][b] * X[j][a]
    
    dWv = [[0.0]*DIM for _ in range(DIM)]
    for j in range(n):
        for a in range(DIM):
            for b in range(DIM):
                dWv[a][b] += dV[j][b] * X[j][a]
    
    # ── Update weights with L2 weight decay ──
    def update(W, dW, wd=WEIGHT_DECAY):
        for i in range(len(W)):
            for j in range(len(W[0])):
                W[i][j] -= lr * (dW[i][j] + wd * W[i][j])
    
    update(Wq, dWq)
    update(Wk, dWk)
    update(Wv, dWv)
    update(Wff1, dWff1)
    update(Wff2, dWff2)
    update(Wout, dWout)
    
    return loss

# ── Training ──
for epoch in range(EPOCHS):
    random.shuffle(data)
    total_loss = 0
    correct = 0
    for seq_ids, target in data:
        loss = forward_backward(seq_ids, target, LR)
        total_loss += loss
    # Evaluate
    correct = 0
    for seq_ids, target in data:
        n = len(seq_ids)
        E = [emb_table[i][:] for i in seq_ids]
        PE = positional_encoding(n)
        X = mat_add(E, PE)
        Q = mat_mul(X, Wq)
        K = mat_mul(X, Wk)
        V = mat_mul(X, Wv)
        scale = 1.0 / math.sqrt(DIM)
        raw = [[vec_dot(Q[i], K[j]) * scale for j in range(n)] for i in range(n)]
        aw = [softmax(row) for row in raw]
        Attn = [[sum(aw[i][k] * V[k][j] for k in range(n)) for j in range(DIM)] for i in range(n)]
        Res = mat_add(X, Attn)
        h_last, _, _ = layer_norm(Res[-1])
        H1 = relu([sum(h_last[k] * Wff1[k][c] for k in range(DIM)) for c in range(DIM*4)])
        hh = [sum(H1[k] * Wff2[k][c] for k in range(DIM*4)) for c in range(DIM)]
        logits = [sum(hh[k] * Wout[c][k] for k in range(DIM)) for c in range(VOCAB_SIZE)]
        pred = max(range(VOCAB_SIZE), key=lambda i: logits[i])
        if pred == target:
            correct += 1
    
    acc = correct / len(data) * 100
    if epoch % 200 == 0 or epoch == EPOCHS - 1:
        print(f"Epoch {epoch:4d}  loss={total_loss/len(data):.4f}  acc={acc:.1f}%")
        if acc >= 65:
            print("  (early stop: sufficient accuracy)")
            break

# ── Test predictions ──
def predict(seq_ids):
    n = len(seq_ids)
    E = [emb_table[i][:] for i in seq_ids]
    PE = positional_encoding(n)
    X = mat_add(E, PE)
    Q = mat_mul(X, Wq)
    K = mat_mul(X, Wk)
    V = mat_mul(X, Wv)
    scale = 1.0 / math.sqrt(DIM)
    raw = [[vec_dot(Q[i], K[j]) * scale for j in range(n)] for i in range(n)]
    aw = [softmax(row) for row in raw]
    Attn = [[sum(aw[i][k] * V[k][j] for k in range(n)) for j in range(DIM)] for i in range(n)]
    Res = mat_add(X, Attn)
    h_last, _, _ = layer_norm(Res[-1])
    H1 = relu([sum(h_last[k] * Wff1[k][c] for k in range(DIM)) for c in range(DIM*4)])
    hh = [sum(H1[k] * Wff2[k][c] for k in range(DIM*4)) for c in range(DIM)]
    logits = [sum(hh[k] * Wout[c][k] for k in range(DIM)) for c in range(VOCAB_SIZE)]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    probs = [e / s for e in exps]
    return sorted(enumerate(probs), key=lambda x: -x[1])[:5]

print("\n--- PREDICTIONS ---")
for test in ["the cat sat", "it was too", "a cat", "the dog ran", "this is",
             "a cat and the mat", "dog ran in a sun",
             "the cat did not cross the street because it was too"]:
    ids = tokenize(test)
    top = predict(ids)
    print(f"\n{test}:")
    for idx, prob in top:
        print(f"  {VOCAB[idx]}: {prob*100:.1f}%")

# ── Export ──
def fmt(v):
    return f"{v:.8f}"

def mat_ts(m, name):
    rows, cols = len(m), len(m[0])
    lines = [f"const {name}: Matrix = ["]
    for r in range(rows):
        vals = ", ".join(fmt(v) for v in m[r])
        lines.append(f"  [{vals}]{',' if r < rows-1 else ''}")
    lines.append("];")
    return "\n".join(lines)

print("\n\n// ── EXPORTED WEIGHTS ──")
print("import { Matrix } from '../types';")
print()
for name, mat in [("Wq",Wq),("Wk",Wk),("Wv",Wv),("Wff1",Wff1),("Wff2",Wff2),("Wout",Wout)]:
    print(mat_ts(mat, name))
    print()
print("export function generateWeights() {")
print("  return { Wq, Wk, Wv, Wff1, Wff2, Wout };")
print("}")
