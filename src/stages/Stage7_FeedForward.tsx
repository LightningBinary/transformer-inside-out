import React, { useState, useMemo } from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { Matrix } from '../types';
import { matMul, relu, mapValues } from '../engine/matrix';
import { generateWeights } from '../engine/weights';
import { DIM } from '../engine/tokenizer';

const Stage7_FeedForward: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [showIntermediate, setShowIntermediate] = useState(false);
  const [showReluAnim, setShowReluAnim] = useState(false);

  if (!data) return null;

  // Compute intermediate 8×32 layer
  const intermediateLayer = useMemo(() => {
    const weights = generateWeights();
    return matMul(data.normOutput, weights.Wff1);
  }, [data.normOutput]);

  // ReLU version
  const reluLayer = useMemo(() => {
    return relu(intermediateLayer.map(row => [...row]));
  }, [intermediateLayer]);

  // For ReLU animation, show pre-ReLU values with negative ones highlighted
  const reluAnimMatrix = useMemo(() => {
    if (!showReluAnim) return null;
    return mapValues(cloneMatrix(intermediateLayer), (v) => Math.max(0, v));
  }, [intermediateLayer, showReluAnim]);

  return (
    <StageContainer
      stageId={7}
      title="Feed-Forward Network (FFN)"
      formula={`\\text{FFN}(\\mathbf{X}) = \\text{ReLU}(\\mathbf{X}\\mathbf{W}_1)\\mathbf{W}_2`}
      description={`Each token's representation is independently transformed through a two-layer MLP. The first layer expands from ${DIM}→32 dimensions, applies ReLU (zeroing negatives for sparsity), then compresses back 32→${DIM}.`}
    >
      <MatrixDisplay
        matrix={data.normOutput}
        rowLabels={data.inputTokens}
        title="INPUT TO FFN (LayerNorm output, 8×8)"
      />

      <div style={{ textAlign: 'center', margin: '16px 0', fontFamily: 'monospace', fontSize: 16, color: '#666' }}>
        ⟶ Expand 8→32 (·W₁) ⟶ ReLU ⟶ Compress 32→8 (·W₂) ⟶
      </div>

      {/* Buttons row */}
      <div style={{ display: 'flex', justifyContent: 'center', gap: 12, marginBottom: 20 }}>
        <button
          onClick={() => setShowIntermediate(!showIntermediate)}
          style={{
            padding: '8px 18px',
            background: showIntermediate ? 'rgba(255,255,255,0.1)' : 'rgba(255,255,255,0.04)',
            border: `1px solid ${showIntermediate ? 'rgba(255,255,255,0.35)' : 'rgba(255,255,255,0.15)'}`,
            color: showIntermediate ? '#fff' : '#aaa',
            borderRadius: 4,
            cursor: 'pointer',
            fontFamily: 'monospace',
            fontSize: 12,
            letterSpacing: 1,
          }}
        >
          {showIntermediate ? 'HIDE INTERMEDIATE LAYER' : 'VIEW INTERMEDIATE LAYER (8×32)'}
        </button>
        <button
          onClick={() => setShowReluAnim(!showReluAnim)}
          style={{
            padding: '8px 18px',
            background: showReluAnim ? 'rgba(255,255,255,0.1)' : 'rgba(255,255,255,0.04)',
            border: `1px solid ${showReluAnim ? 'rgba(255,255,255,0.35)' : 'rgba(255,255,255,0.15)'}`,
            color: showReluAnim ? '#fff' : '#aaa',
            borderRadius: 4,
            cursor: 'pointer',
            fontFamily: 'monospace',
            fontSize: 12,
            letterSpacing: 1,
          }}
        >
          {showReluAnim ? 'HIDE ReLU EFFECT' : 'SHOW ReLU EFFECT'}
        </button>
      </div>

      {/* 8×32 Intermediate Layer */}
      {showIntermediate && (
        <div style={{
          marginBottom: 16,
          padding: 16,
          border: '1px solid rgba(255,255,255,0.1)',
          borderRadius: 6,
          background: 'rgba(0,0,0,0.9)',
          overflow: 'auto',
        }}>
          <div style={{ textAlign: 'center', color: '#bbb', fontFamily: 'monospace', fontSize: 13, marginBottom: 10, letterSpacing: 1 }}>
            INTERMEDIATE HIDDEN LAYER — 8 × 32
          </div>
          <WideMatrixDisplay matrix={intermediateLayer} rowLabels={data.inputTokens} />
          <div style={{ textAlign: 'center', color: '#666', fontFamily: 'monospace', fontSize: 10, marginTop: 8 }}>
            The hidden layer expands from 8 → 32 dimensions per token. Each row is now a 32-dimensional vector.
          </div>
        </div>
      )}

      {/* ReLU effect visualization */}
      {showReluAnim && (
        <div style={{
          marginBottom: 16,
          padding: 16,
          border: '1px solid rgba(255,255,255,0.1)',
          borderRadius: 6,
          background: 'rgba(0,0,0,0.9)',
        }}>
          <div style={{ textAlign: 'center', color: '#bbb', fontFamily: 'monospace', fontSize: 13, marginBottom: 10, letterSpacing: 1 }}>
            ReLU(x) = max(0, x) — Negative values are zeroed out
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: 8, alignItems: 'start' }}>
            <WideMatrixDisplay matrix={intermediateLayer.slice(0, 8)} title="BEFORE ReLU" />
            <div style={{ display: 'flex', alignItems: 'center', fontFamily: 'monospace', fontSize: 22, color: '#666', padding: '0 4px' }}>
              →
            </div>
            <WideMatrixDisplay matrix={reluLayer.slice(0, 8)} title="AFTER ReLU" />
          </div>
          <div style={{ textAlign: 'center', color: '#666', fontFamily: 'monospace', fontSize: 10, marginTop: 8 }}>
            All negative values (dark cells) are clamped to 0. Only positive activations survive.
          </div>
        </div>
      )}

      <MatrixDisplay
        matrix={data.ffnOutput}
        rowLabels={data.inputTokens}
        title="FFN OUTPUT (8×8)"
      />

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
          The FFN processes each token independently with the same weights. The 8→32 expansion creates
          more representational capacity; the ReLU introduces sparsity by zeroing negatives; the 32→8
          compression produces the final output. Click the buttons above to inspect the intermediate 
          hidden states.
        </p>
      </div>
    </StageContainer>
  );
};

/* Helper: clone a matrix */
function cloneMatrix(m: Matrix): Matrix {
  return m.map(row => [...row]);
}

/* Wide matrix display (for 8×32) — renders as a scrollable grid */
const WideMatrixDisplay: React.FC<{ matrix: Matrix; rowLabels?: string[]; title?: string }> = ({ matrix, rowLabels, title }) => {
  const canvasRef = React.useRef<HTMLCanvasElement>(null);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || matrix.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rows = matrix.length;
    const cols = matrix[0]?.length || 0;
    const cellSize = 22;
    const labelW = 55;
    const gap = 1;

    const w = labelW + cols * (cellSize + gap);
    const h = rows * (cellSize + gap);

    canvas.width = w * devicePixelRatio;
    canvas.height = h * devicePixelRatio;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    ctx.scale(devicePixelRatio, devicePixelRatio);

    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);

    // Find max abs value
    let maxVal = 0;
    for (const row of matrix) for (const v of row) maxVal = Math.max(maxVal, Math.abs(v));
    maxVal = maxVal || 1;

    for (let r = 0; r < rows; r++) {
      // Row label
      ctx.fillStyle = '#aaa';
      ctx.font = '10px monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(rowLabels?.[r] ?? `t${r}`, labelW - 6, r * (cellSize + gap) + cellSize / 2);

      for (let c = 0; c < cols; c++) {
        const x = labelW + c * (cellSize + gap);
        const y = r * (cellSize + gap);
        const val = matrix[r]?.[c] ?? 0;
        const isNeg = val < 0;
        const absVal = Math.abs(val);
        const opacity = Math.min(1, absVal / maxVal);

        // Different color for negative values
        if (isNeg) {
          ctx.fillStyle = `rgba(200, 80, 80, ${opacity * 0.4})`;
        } else {
          ctx.fillStyle = `rgba(100, 200, 255, ${opacity * 0.3})`;
        }
        ctx.fillRect(x, y, cellSize, cellSize);

        ctx.strokeStyle = 'rgba(255,255,255,0.08)';
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, cellSize, cellSize);

        ctx.fillStyle = isNeg ? 'rgba(255,150,150,0.6)' : `rgba(200, 255, 255, ${0.4 + opacity * 0.4})`;
        ctx.font = '8px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(val.toFixed(1), x + cellSize / 2, y + cellSize / 2);
      }
    }
  }, [matrix, rowLabels]);

  return (
    <div style={{ width: '100%', overflow: 'auto' }}>
      {title && (
        <div style={{ textAlign: 'center', color: '#999', fontFamily: 'monospace', fontSize: 11, marginBottom: 6 }}>
          {title}
        </div>
      )}
      <canvas ref={canvasRef} style={{ display: 'block', margin: '0 auto' }} />
    </div>
  );
};

export default Stage7_FeedForward;
