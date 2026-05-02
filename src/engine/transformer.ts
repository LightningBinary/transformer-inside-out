import { StageData } from '../types';
import { tokenize, embed, VOCABULARY, DIM } from './tokenizer';
import { positionalEncoding } from './positional';
import {
  matMul, add, scale, softmaxMatrix, softmax1d,
  layerNorm, relu, transpose, matVecMul, cloneMatrix
} from './matrix';
import { generateWeights } from './weights';

const weights = generateWeights();

export function computePipeline(inputText: string): StageData {
  // 1. Tokenization (variable seq len)
  const { tokenIds, tokens, seqLen } = tokenize(inputText);

  // 2. Embedding: seqLen × DIM
  const embedding = embed(tokenIds);
  const pe = positionalEncoding(seqLen, DIM);
  const positioned = add(cloneMatrix(embedding), pe);

  // 3. Linear Projections (Q, K, V): all seqLen × DIM
  const Q = matMul(cloneMatrix(positioned), weights.Wq);
  const K = matMul(cloneMatrix(positioned), weights.Wk);
  const V = matMul(cloneMatrix(positioned), weights.Wv);

  // 4. Self-Attention: Q (seqLen×DIM) × K^T (DIM×seqLen) → seqLen × seqLen
  const Kt = transpose(K);
  const attentionScores = matMul(cloneMatrix(Q), Kt);

  // 5. Scale & Softmax
  const dk = DIM;
  const scaledScores = scale(cloneMatrix(attentionScores), 1 / Math.sqrt(dk));
  const attentionWeights = softmaxMatrix(scaledScores);

  // 6. Attention Output: Weights (seqLen×seqLen) × V (seqLen×DIM) → seqLen × DIM
  const attentionOutput = matMul(cloneMatrix(attentionWeights), V);

  // 7. Residual + LayerNorm
  const residualOutput = add(positioned, attentionOutput);
  const normOutput = layerNorm(residualOutput);

  // 8. Feed-Forward Network (same weights, works for any seqLen)
  const ff1 = matMul(cloneMatrix(normOutput), weights.Wff1);
  const ff1Act = relu(ff1);
  const ffnOutput = matMul(ff1Act, weights.Wff2);

  // 9. Output Head: take last token, project to vocabulary
  const lastHidden = ffnOutput[ffnOutput.length - 1];
  const logits = matVecMul(weights.Wout, lastHidden);
  // Note: weights are randomly initialized, so predictions are random.
  // In a real model, training would tune these weights so the model
  // actually "learns" that "tired" follows "too" in this context.
  const probabilities = softmax1d(logits);

  return {
    inputTokens: tokens,
    tokenIds,
    seqLen,
    embedding,
    positioned,
    Q, K, V,
    attentionScores,
    scaledScores,
    attentionWeights,
    attentionOutput,
    residualOutput,
    normOutput,
    ffnOutput,
    logits,
    probabilities,
    vocabulary: VOCABULARY,
  };
}
