import { Matrix } from '../types';

export function positionalEncoding(seqLen: number, dModel: number): Matrix {
  const pe: Matrix = [];
  for (let pos = 0; pos < seqLen; pos++) {
    const row: number[] = [];
    for (let i = 0; i < dModel; i++) {
      const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / dModel);
      if (i % 2 === 0) {
        row.push(Math.sin(angle));
      } else {
        row.push(Math.cos(angle));
      }
    }
    pe.push(row);
  }
  return pe;
}
