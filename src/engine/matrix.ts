import { Matrix } from '../types';

export function createMatrix(rows: number, cols: number, fill: number = 0): Matrix {
  return Array.from({ length: rows }, () => Array(cols).fill(fill));
}

export function cloneMatrix(m: Matrix): Matrix {
  return m.map(row => [...row]);
}

export function randomMatrix(rows: number, cols: number, seed?: number): Matrix {
  let s = seed ?? Date.now();
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => {
      s = (s * 1664525 + 1013904223) & 0xffffffff;
      return (s >>> 0) / 0xffffffff * 2 - 1;
    })
  );
}

export function transpose(m: Matrix): Matrix {
  if (m.length === 0) return [];
  const rows = m.length;
  const cols = m[0].length;
  return Array.from({ length: cols }, (_, c) =>
    Array.from({ length: rows }, (_, r) => m[r][c])
  );
}

export function matMul(a: Matrix, b: Matrix): Matrix {
  const ar = a.length, ac = a[0].length;
  const br = b.length, bc = b[0].length;
  if (ac !== br) throw new Error(`matMul dimension mismatch: ${ar}x${ac} * ${br}x${bc}`);
  const result = createMatrix(ar, bc);
  for (let i = 0; i < ar; i++) {
    for (let j = 0; j < bc; j++) {
      let sum = 0;
      for (let k = 0; k < ac; k++) {
        sum += a[i][k] * b[k][j];
      }
      result[i][j] = sum;
    }
  }
  return result;
}

export function add(a: Matrix, b: Matrix): Matrix {
  const rows = a.length, cols = a[0].length;
  const result = createMatrix(rows, cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      result[i][j] = a[i][j] + b[i][j];
    }
  }
  return result;
}

export function scale(m: Matrix, s: number): Matrix {
  return m.map(row => row.map(v => v * s));
}

export function softmaxMatrix(m: Matrix): Matrix {
  return m.map(row => {
    const max = Math.max(...row);
    const exps = row.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / sum);
  });
}

export function softmax1d(arr: number[]): number[] {
  const max = Math.max(...arr);
  const exps = arr.map(v => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

export function layerNorm(m: Matrix, eps: number = 1e-5): Matrix {
  return m.map(row => {
    const mean = row.reduce((a, b) => a + b, 0) / row.length;
    const variance = row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
    const std = Math.sqrt(variance + eps);
    return row.map(v => (v - mean) / std);
  });
}

export function relu(m: Matrix): Matrix {
  return m.map(row => row.map(v => Math.max(0, v)));
}

export function matVecMul(m: Matrix, v: number[]): number[] {
  return m.map(row => {
    let sum = 0;
    for (let i = 0; i < row.length; i++) {
      sum += row[i] * v[i];
    }
    return sum;
  });
}

export function mapValues(m: Matrix, fn: (v: number, r: number, c: number) => number): Matrix {
  return m.map((row, r) => row.map((v, c) => fn(v, r, c)));
}

export function maxAbs(m: Matrix): number {
  let max = 0;
  for (const row of m) {
    for (const v of row) {
      const abs = Math.abs(v);
      if (abs > max) max = abs;
    }
  }
  return max || 1;
}

export function formatValue(v: number, digits: number = 3): string {
  if (Math.abs(v) < 0.001) return '0.000';
  return v.toFixed(digits);
}
