import React, { useState, useRef, useEffect, useMemo } from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { DIM } from '../engine/tokenizer';

const PIE_COLORS = [
  '#ff6b6b', '#51cf66', '#339af0', '#fcc419',
  '#cc5de8', '#20c997', '#ff922b', '#748ffc',
];

const Stage5_SoftmaxWeighting: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [selectedToken, setSelectedToken] = useState<number | null>(null);

  if (!data) return null;

  return (
    <StageContainer
      stageId={5}
      title="Softmax & Weight Distribution"
      formula={`\\text{Weights} = \\text{Softmax}\\left(\\frac{\\text{Scores}}{\\sqrt{${DIM}}}\\right)`}
      description={`Raw scores (${data.seqLen}×${data.seqLen}) are scaled by 1/√${DIM} to prevent extreme values, then passed through row-wise Softmax. Each row now sums to 1.0 — a proper probability distribution.`}
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12, marginBottom: 16 }}>
        <MatrixDisplay
          matrix={data.attentionScores}
          rowLabels={data.inputTokens}
          colLabels={data.inputTokens}
          title="RAW SCORES (Q × Kᵗ)"
        />
        <MatrixDisplay
          matrix={data.scaledScores}
          rowLabels={data.inputTokens}
          colLabels={data.inputTokens}
          title={`SCALED (÷√8 ≈ ÷${Math.sqrt(8).toFixed(2)})`}
        />
      </div>

      <div style={{ textAlign: 'center', margin: '8px 0', fontFamily: 'monospace', fontSize: 18, color: '#666' }}>
        ⟶ Softmax (row-wise) ⟶
      </div>

      <MatrixDisplay
        matrix={data.attentionWeights}
        rowLabels={data.inputTokens}
        colLabels={data.inputTokens}
        title="ATTENTION WEIGHTS (Softmax) — Each row sums to 1.0"
        highlightDim={selectedToken !== null ? 'row' : null}
        highlightIndex={selectedToken}
      />

      {/* Token selector */}
      <div style={{ textAlign: 'center', marginTop: 16 }}>
        <span style={{ color: '#999', fontFamily: 'monospace', fontSize: 12, marginRight: 8 }}>
          CLICK A TOKEN TO VIEW ITS ATTENTION DISTRIBUTION:
        </span>
        <div style={{ display: 'flex', justifyContent: 'center', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
          {data.inputTokens.map((tok, i) => (
            <button
              key={i}
              onClick={() => setSelectedToken(selectedToken === i ? null : i)}
              style={{
                background: selectedToken === i ? 'rgba(255,255,255,0.15)' : 'transparent',
                border: `1px solid ${selectedToken === i ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.15)'}`,
                color: selectedToken === i ? '#fff' : '#aaa',
                padding: '5px 12px',
                borderRadius: 3,
                cursor: 'pointer',
                fontFamily: 'monospace',
                fontSize: 12,
                transition: 'all 0.2s',
              }}
            >
              {tok}
            </button>
          ))}
        </div>
      </div>

      {/* Pie & Bar chart */}
      {selectedToken !== null && (
        <div style={{ marginTop: 20 }}>
          <PieBarChart
            labels={data.inputTokens}
            values={data.attentionWeights[selectedToken]}
            title={`Attention distribution for "${data.inputTokens[selectedToken]}"`}
          />
        </div>
      )}

      {/* Row sums verification */}
      <div style={{ textAlign: 'center', marginTop: 12 }}>
        <span style={{ color: '#999', fontFamily: 'monospace', fontSize: 11 }}>
          ROW SUMS:{' '}
          {data.attentionWeights.map((row, i) => {
            const sum = row.reduce((a, b) => a + b, 0);
            return (
              <span key={i} style={{ margin: '0 6px' }}>
                <span style={{ color: selectedToken === i ? '#fff' : '#888' }}>{data.inputTokens[i]}</span>: {sum.toFixed(4)}
              </span>
            );
          })}
        </span>
      </div>

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
          Brighter cells = more attention. Softmax ensures competition — if one cell brightens, others in the same row dim.
          Click a token to see its attention weights visualized as a pie chart and bar chart.
        </p>
      </div>
    </StageContainer>
  );
};

/* Combined Pie + Bar Chart */
const PieBarChart: React.FC<{ labels: string[]; values: number[]; title: string }> = ({ labels, values, title }) => {
  const pieRef = useRef<HTMLCanvasElement>(null);
  const barRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    // Draw pie chart
    const pc = pieRef.current;
    if (pc) {
      const ctx = pc.getContext('2d');
      if (ctx) drawPieChart(ctx, pc, labels, values);
    }
    // Draw bar chart
    const bc = barRef.current;
    if (bc) {
      const ctx = bc.getContext('2d');
      if (ctx) drawBarChart(ctx, bc, labels, values);
    }
  }, [labels, values]);

  return (
    <div style={{
      border: '1px solid rgba(255,255,255,0.1)',
      borderRadius: 6,
      padding: 16,
      background: 'rgba(0,0,0,0.9)',
    }}>
      <div style={{ textAlign: 'center', color: '#bbb', fontFamily: 'monospace', fontSize: 13, marginBottom: 12 }}>
        {title}
      </div>
      <div style={{ display: 'flex', justifyContent: 'center', gap: 24, flexWrap: 'wrap', alignItems: 'center' }}>
        <canvas ref={pieRef} style={{ borderRadius: 4 }} />
        <canvas ref={barRef} style={{ borderRadius: 4 }} />
      </div>
      {/* Legend */}
      <div style={{ display: 'flex', justifyContent: 'center', gap: 10, flexWrap: 'wrap', marginTop: 10 }}>
        {labels.map((label, i) => (
          <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <div style={{ width: 10, height: 10, borderRadius: 2, background: PIE_COLORS[i % PIE_COLORS.length] }} />
            <span style={{ color: '#999', fontFamily: 'monospace', fontSize: 10 }}>{label}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

function drawPieChart(ctx: CanvasRenderingContext2D, canvas: HTMLCanvasElement, labels: string[], values: number[]) {
  const dpr = devicePixelRatio;
  const size = 200;
  canvas.width = size * dpr;
  canvas.height = size * dpr;
  canvas.style.width = `${size}px`;
  canvas.style.height = `${size}px`;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = '#0a0a0a';
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, size / 2, 0, Math.PI * 2);
  ctx.fill();

  const cx = size / 2;
  const cy = size / 2;
  const radius = 80;

  let startAngle = -Math.PI / 2;
  const total = values.reduce((a, b) => a + b, 0) || 1;

  for (let i = 0; i < values.length; i++) {
    const sliceAngle = (values[i] / total) * Math.PI * 2;
    ctx.fillStyle = PIE_COLORS[i % PIE_COLORS.length];
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, radius, startAngle, startAngle + sliceAngle);
    ctx.closePath();
    ctx.fill();

    // Label
    const midAngle = startAngle + sliceAngle / 2;
    const labelR = radius * 0.65;
    const lx = cx + Math.cos(midAngle) * labelR;
    const ly = cy + Math.sin(midAngle) * labelR;
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 11px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (values[i] / total > 0.05) {
      ctx.fillText(`${(values[i] * 100).toFixed(0)}%`, lx, ly);
    }

    startAngle += sliceAngle;
  }

  // Center hole (donut style)
  ctx.fillStyle = '#0a0a0a';
  ctx.beginPath();
  ctx.arc(cx, cy, 25, 0, Math.PI * 2);
  ctx.fill();
}

function drawBarChart(ctx: CanvasRenderingContext2D, canvas: HTMLCanvasElement, labels: string[], values: number[]) {
  const dpr = devicePixelRatio;
  const w = 280;
  const h = 200;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = '#0a0a0a';
  ctx.fillRect(0, 0, w, h);

  const padL = 35;
  const padR = 10;
  const padT = 10;
  const padB = 25;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;
  const barW = chartW / values.length * 0.7;
  const gap = chartW / values.length * 0.3;
  const maxVal = Math.max(...values, 0.01);

  // Draw bars
  for (let i = 0; i < values.length; i++) {
    const x = padL + i * (barW + gap) + gap / 2;
    const barH = (values[i] / maxVal) * chartH;
    const y = padT + chartH - barH;

    ctx.fillStyle = PIE_COLORS[i % PIE_COLORS.length];
    ctx.fillRect(x, y, barW, barH);

    // Value label
    ctx.fillStyle = '#ddd';
    ctx.font = '10px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`${(values[i] * 100).toFixed(1)}%`, x + barW / 2, y - 2);

    // Token label
    ctx.fillStyle = '#999';
    ctx.textBaseline = 'top';
    ctx.fillText(labels[i], x + barW / 2, padT + chartH + 4);
  }

  // Y-axis
  ctx.strokeStyle = 'rgba(255,255,255,0.1)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + chartH);
  ctx.lineTo(w - padR, padT + chartH);
  ctx.stroke();
}

export default Stage5_SoftmaxWeighting;
