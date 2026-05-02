import { Matrix } from '../types';
import { createMatrix } from './matrix';

export const DIM = 8;
export const MAX_SEQ_LEN = 16;

export const VOCABULARY: string[] = [
  '<PAD>', '<UNK>', '<BOS>', '<EOS>',
  'the', 'cat', 'sat', 'on', 'mat',
  'dog', 'ran', 'in', 'sun', 'a',
  'is', 'was', 'and', 'with', 'of',
  'this', 'that', 'it', 'he', 'she',
  // Demo sentence words
  'did', 'not', 'cross', 'street',
  'because', 'too', 'tired',
];

export const VOCAB_SIZE = VOCABULARY.length;

function hashCode(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const char = str.charCodeAt(i);
    hash = ((hash << 5) - hash) + char;
    hash |= 0;
  }
  return Math.abs(hash);
}

const EMBEDDING_TABLE: Matrix = (() => {
  const table = createMatrix(VOCAB_SIZE, DIM);
  for (let i = 0; i < VOCAB_SIZE; i++) {
    const seed = hashCode(VOCABULARY[i]) || (i * 9973 + 7919);
    let s = seed;
    for (let j = 0; j < DIM; j++) {
      s = (s * 1664525 + 1013904223) & 0xffffffff;
      table[i][j] = ((s >>> 0) / 0xffffffff) * 2 - 1;
    }
  }
  return table;
})();

export function tokenize(text: string): { tokenIds: number[]; tokens: string[]; seqLen: number } {
  const words = text.toLowerCase().trim().split(/\s+/);
  const tokenIds: number[] = [];
  const tokens: string[] = [];

  for (const word of words) {
    let idx = VOCABULARY.indexOf(word);
    if (idx === -1) {
      const cleaned = word.replace(/[^a-z]/g, '');
      idx = VOCABULARY.indexOf(cleaned);
      if (idx === -1) idx = 1; // <UNK>
    }
    tokenIds.push(idx);
    tokens.push(VOCABULARY[idx]);
  }

  const seqLen = Math.min(tokenIds.length, MAX_SEQ_LEN);

  // Truncate if too long
  if (tokenIds.length > MAX_SEQ_LEN) {
    return {
      tokenIds: tokenIds.slice(0, MAX_SEQ_LEN),
      tokens: tokens.slice(0, MAX_SEQ_LEN),
      seqLen: MAX_SEQ_LEN,
    };
  }

  return { tokenIds, tokens, seqLen };
}

export function embed(tokenIds: number[]): Matrix {
  return tokenIds.map(id => {
    if (id < 0 || id >= VOCAB_SIZE) id = 1;
    return [...EMBEDDING_TABLE[id]];
  });
}

export function getEmbeddingTable(): Matrix {
  return EMBEDDING_TABLE.map(row => [...row]);
}
