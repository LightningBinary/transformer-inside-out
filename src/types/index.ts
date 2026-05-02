export type Matrix = number[][];

export interface StageData {
  inputTokens: string[];
  tokenIds: number[];
  seqLen: number;              // actual sequence length (variable, up to 16)
  embedding: Matrix;           // seqLen × 8
  positioned: Matrix;          // seqLen × 8
  Q: Matrix;                   // seqLen × 8
  K: Matrix;                   // seqLen × 8
  V: Matrix;                   // seqLen × 8
  attentionScores: Matrix;     // seqLen × seqLen
  scaledScores: Matrix;        // seqLen × seqLen
  attentionWeights: Matrix;    // seqLen × seqLen
  attentionOutput: Matrix;     // seqLen × 8
  residualOutput: Matrix;      // seqLen × 8
  normOutput: Matrix;          // seqLen × 8
  ffnOutput: Matrix;           // seqLen × 8
  logits: number[];
  probabilities: number[];
  vocabulary: string[];
}

export interface HoverState {
  row: number | null;
  col: number | null;
}
