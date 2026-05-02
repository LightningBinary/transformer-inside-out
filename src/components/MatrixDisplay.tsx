import React, { useRef, useEffect, useState, useCallback } from 'react';
import { Matrix } from '../types';
import { formatValue, maxAbs } from '../engine/matrix';

interface MatrixDisplayProps {
  matrix: Matrix;
  rowLabels?: string[];
  colLabels?: string[];
  title?: string;
  cellSize?: number;
  animated?: boolean;
  highlightDim?: 'row' | 'col' | null;
  highlightIndex?: number | null;
  noHeader?: boolean;
}

const MatrixDisplay: React.FC<MatrixDisplayProps> = ({
  matrix,
  rowLabels,
  colLabels,
  title,
  cellSize: propCellSize,
  animated = true,
  highlightDim,
  highlightIndex,
  noHeader = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [hoverCell, setHoverCell] = useState<{ row: number; col: number } | null>(null);
  // Bigger default cell size for readability
  const [cellSize, setCellSize] = useState(propCellSize || 68);
  const animValuesRef = useRef<number[][] | null>(null);
  const rafRef = useRef<number>(0);

  const rows = matrix.length;
  const cols = matrix[0]?.length || 0;

  // Responsive cell size
  useEffect(() => {
    if (propCellSize) return;
    const updateSize = () => {
      if (containerRef.current) {
        const w = containerRef.current.clientWidth - 120;
        const s = Math.max(36, Math.min(74, Math.floor(w / (cols + 1))));
        setCellSize(s);
      }
    };
    updateSize();
    window.addEventListener('resize', updateSize);
    return () => window.removeEventListener('resize', updateSize);
  }, [cols, propCellSize]);

  // Animation: interpolate values from 0 to target
  useEffect(() => {
    if (!animated) {
      animValuesRef.current = null;
      drawCanvas();
      return;
    }

    const duration = 800;
    const startTime = performance.now();

    if (!animValuesRef.current || animValuesRef.current.length !== rows || animValuesRef.current[0]?.length !== cols) {
      animValuesRef.current = matrix.map(row => row.map(() => 0));
    }

    const targetValues = matrix;

    function animate(time: number) {
      const elapsed = time - startTime;
      const progress = Math.min(1, elapsed / duration);
      const ease = 1 - Math.pow(1 - progress, 3);

      if (animValuesRef.current) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            animValuesRef.current[r][c] = targetValues[r][c] * ease;
          }
        }
      }
      drawCanvas();
      if (progress < 1) {
        rafRef.current = requestAnimationFrame(animate);
      } else {
        animValuesRef.current = targetValues.map(row => [...row]);
      }
    }

    rafRef.current = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(rafRef.current);
  }, [matrix, rows, cols, cellSize, animated]);

  const getDisplayMatrix = useCallback((): Matrix => {
    if (animated && animValuesRef.current) return animValuesRef.current;
    return matrix;
  }, [matrix, animated]);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const labelW = noHeader ? 0 : 80;
    const headerH = noHeader ? 0 : 32;
    const gap = 1;
    const w = labelW + cols * (cellSize + gap);
    const h = headerH + rows * (cellSize + gap);

    canvas.width = w * devicePixelRatio;
    canvas.height = h * devicePixelRatio;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    ctx.scale(devicePixelRatio, devicePixelRatio);

    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);

    const maxVal = maxAbs(matrix);
    const displayMatrix = getDisplayMatrix();

    const isHighlighted = (r: number, c: number) => {
      if (hoverCell) return hoverCell.row === r || hoverCell.col === c;
      if (highlightDim === 'row' && highlightIndex !== null) return r === highlightIndex;
      if (highlightDim === 'col' && highlightIndex !== null) return c === highlightIndex;
      return false;
    };

    // Column headers
    if (!noHeader) {
      ctx.fillStyle = '#aaa';
      ctx.font = '13px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let c = 0; c < cols; c++) {
        const x = labelW + c * (cellSize + gap) + cellSize / 2;
        const label = colLabels?.[c] ?? `d${c}`;
        ctx.fillText(label, x, headerH / 2);
      }
    }

    for (let r = 0; r < rows; r++) {
      // Row label
      if (!noHeader) {
        ctx.fillStyle = '#aaa';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        const label = rowLabels?.[r] ?? `t${r}`;
        const truncated = label.length > 6 ? label.slice(0, 5) + '…' : label;
        ctx.font = '13px monospace';
        ctx.fillText(truncated, labelW - 10, headerH + r * (cellSize + gap) + cellSize / 2);
      }

      for (let c = 0; c < cols; c++) {
        const x = (noHeader ? 0 : labelW) + c * (cellSize + gap);
        const y = (noHeader ? 0 : headerH) + r * (cellSize + gap);
        const val = displayMatrix[r]?.[c] ?? 0;
        const absVal = Math.abs(val);
        const opacity = Math.min(1, absVal / (maxVal || 1));

        const hl = isHighlighted(r, c);
        // Brighter backgrounds for better visibility
        ctx.fillStyle = hl
          ? `rgba(255, 255, 255, ${0.12 + opacity * 0.30})`
          : `rgba(255, 255, 255, ${0.03 + opacity * 0.18})`;
        ctx.fillRect(x, y, cellSize, cellSize);

        // Border - thicker for better visibility
        ctx.strokeStyle = hl ? 'rgba(255,255,255,0.7)' : 'rgba(255,255,255,0.2)';
        ctx.lineWidth = hl ? 2 : 1;
        ctx.strokeRect(x, y, cellSize, cellSize);

        // Value text - larger and brighter
        ctx.fillStyle = hl
          ? `rgba(255, 255, 255, ${0.75 + opacity * 0.25})`
          : `rgba(255, 255, 255, ${0.4 + opacity * 0.5})`;
        const fontSize = Math.max(11, Math.min(15, cellSize / 5));
        ctx.font = `${fontSize}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(formatValue(val), x + cellSize / 2, y + cellSize / 2);
      }
    }
  }, [matrix, rowLabels, colLabels, cellSize, hoverCell, highlightDim, highlightIndex, getDisplayMatrix, noHeader]);

  useEffect(() => { drawCanvas(); }, [drawCanvas]);

  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const labelW = noHeader ? 0 : 80;
    const headerH = noHeader ? 0 : 32;
    const gap = 1;
    const col = Math.floor((mx - labelW) / (cellSize + gap));
    const row = Math.floor((my - headerH) / (cellSize + gap));
    if (row >= 0 && row < rows && col >= 0 && col < cols) {
      setHoverCell({ row, col });
    } else {
      setHoverCell(null);
    }
  }, [cellSize, rows, cols, noHeader]);

  const handleMouseLeave = useCallback(() => setHoverCell(null), []);

  return (
    <div ref={containerRef} style={{ width: '100%', overflow: 'auto' }}>
      {title && (
        <div style={{ textAlign: 'center', marginBottom: 10, fontSize: 14, color: '#bbb', fontFamily: 'monospace', letterSpacing: 1 }}>
          {title}
        </div>
      )}
      {hoverCell && (
        <div style={{ textAlign: 'center', marginBottom: 6, fontSize: 12, color: '#999', fontFamily: 'monospace' }}>
          [{rowLabels?.[hoverCell.row] ?? hoverCell.row}, {colLabels?.[hoverCell.col] ?? hoverCell.col}] = {formatValue(matrix[hoverCell.row]?.[hoverCell.col] ?? 0)}
        </div>
      )}
      <canvas
        ref={canvasRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        style={{ display: 'block', margin: '0 auto', cursor: 'crosshair' }}
      />
    </div>
  );
};

export default MatrixDisplay;
