import React, { useState, useRef, useEffect } from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { Matrix } from '../types';
import { generateWeights } from '../engine/weights';

type WeightView = 'Wq' | 'Wk' | 'Wv' | null;

const Stage3_LinearProjection: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [animating, setAnimating] = useState(false);
  const [animRow, setAnimRow] = useState(0);
  const [showWeight, setShowWeight] = useState<WeightView>(null);
  const animRef = useRef<number>(0);

  if (!data) return null;

  const weights = generateWeights();
  const weightMatrices: Record<string, Matrix> = { Wq: weights.Wq, Wk: weights.Wk, Wv: weights.Wv };

  // Animation: cycle through rows
  useEffect(() => {
    if (!animating) {
      setAnimRow(0);
      return;
    }
    const interval = setInterval(() => {
      setAnimRow(prev => {
        const next = prev + 1;
        if (next >= data.positioned.length) {
          setAnimating(false);
          return 0;
        }
        return next;
      });
    }, 600);
    return () => clearInterval(interval);
  }, [animating, data.positioned.length]);

  const weightTitles: Record<string, string> = {
    Wq: 'WEIGHT Wq (8×8) — Query projection',
    Wk: 'WEIGHT Wk (8×8) — Key projection',
    Wv: 'WEIGHT Wv (8×8) — Value projection',
  };

  return (
    <StageContainer
      stageId={3}
      title="Linear Projection (Q, K, V)"
      formula="\mathbf{Q} = \mathbf{X}\mathbf{W}_q,\quad \mathbf{K} = \mathbf{X}\mathbf{W}_k,\quad \mathbf{V} = \mathbf{X}\mathbf{W}_v"
      description="The position-enriched embedding X is linearly projected through three learned weight matrices to produce Query (Q), Key (K), and Value (V). These are different views of the same input: Q asks 'what am I looking for?', K says 'what do I contain?', V carries 'what information do I deliver?'."
    >
      {/* Input matrix + animation */}
      <div style={{ position: 'relative' }}>
        <MatrixDisplay
          matrix={data.positioned}
          rowLabels={data.inputTokens}
          title="INPUT (X = E + PE)"
          highlightDim={animating ? 'row' : null}
          highlightIndex={animating ? animRow : null}
        />
      </div>

      {/* Animation controls */}
      <div style={{ textAlign: 'center', margin: '16px 0' }}>
        <button
          onClick={() => { setAnimating(true); setAnimRow(0); }}
          disabled={animating}
          style={{
            padding: '8px 20px',
            background: animating ? 'rgba(255,255,255,0.03)' : 'rgba(255,255,255,0.08)',
            border: `1px solid ${animating ? 'rgba(255,255,255,0.1)' : 'rgba(255,255,255,0.25)'}`,
            color: animating ? '#555' : '#fff',
            borderRadius: 4,
            cursor: animating ? 'default' : 'pointer',
            fontFamily: 'monospace',
            fontSize: 12,
            letterSpacing: 1,
          }}
        >
          {animating ? `▶ PROCESSING ROW ${animRow + 1}...` : '▶ PLAY MULTIPLICATION ANIMATION'}
        </button>
      </div>

      {/* Animated formula display */}
      <div style={{
        display: 'flex',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 12,
        margin: '12px 0 20px',
        flexWrap: 'wrap',
      }}>
        {/* X row indicator */}
        <div style={{
          padding: '6px 12px',
          border: `1px solid ${animating ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.1)'}`,
          borderRadius: 4,
          fontFamily: 'monospace',
          fontSize: 13,
          color: animating ? '#fff' : '#888',
          background: animating ? 'rgba(255,255,255,0.06)' : 'transparent',
          transition: 'all 0.3s',
        }}>
          X[{animating ? animRow : 'row'}]
        </div>

        <span style={{ fontFamily: 'monospace', fontSize: 16, color: '#666' }}>×</span>

        <div style={{
          padding: '6px 12px',
          border: '1px solid rgba(255,255,255,0.1)',
          borderRadius: 4,
          fontFamily: 'monospace',
          fontSize: 13,
          color: '#888',
        }}>
          [Wq | Wk | Wv]
        </div>

        <span style={{ fontFamily: 'monospace', fontSize: 16, color: '#666' }}>=</span>

        <div style={{
          padding: '6px 12px',
          border: `1px solid ${animating ? 'rgba(100,200,255,0.4)' : 'rgba(255,255,255,0.1)'}`,
          borderRadius: 4,
          fontFamily: 'monospace',
          fontSize: 13,
          color: animating ? '#8cf' : '#888',
          background: animating ? 'rgba(100,200,255,0.05)' : 'transparent',
          transition: 'all 0.3s',
        }}>
          {animating ? `Q[${animRow}]` : 'Q[row]'}
        </div>
      </div>

      {/* Q, K, V matrices */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
        <div>
          <MatrixDisplay
            matrix={data.Q}
            rowLabels={data.inputTokens}
            title="QUERY (Q = X·Wq)"
            highlightDim={animating ? 'row' : null}
            highlightIndex={animating ? animRow : null}
          />
        </div>
        <div>
          <MatrixDisplay
            matrix={data.K}
            rowLabels={data.inputTokens}
            title="KEY (K = X·Wk)"
          />
        </div>
        <div>
          <MatrixDisplay
            matrix={data.V}
            rowLabels={data.inputTokens}
            title="VALUE (V = X·Wv)"
          />
        </div>
      </div>

      {/* View weight matrices */}
      <div style={{ textAlign: 'center', marginTop: 16 }}>
        <div style={{ color: '#999', fontFamily: 'monospace', fontSize: 11, marginBottom: 8 }}>
          VIEW WEIGHT MATRICES:
        </div>
        <div style={{ display: 'flex', justifyContent: 'center', gap: 8 }}>
          {(['Wq', 'Wk', 'Wv'] as WeightView[]).map(w => (
            <button
              key={w}
              onClick={() => setShowWeight(showWeight === w ? null : w)}
              style={{
                padding: '6px 14px',
                background: showWeight === w ? 'rgba(255,255,255,0.1)' : 'rgba(255,255,255,0.03)',
                border: `1px solid ${showWeight === w ? 'rgba(255,255,255,0.35)' : 'rgba(255,255,255,0.12)'}`,
                color: showWeight === w ? '#fff' : '#888',
                borderRadius: 4,
                cursor: 'pointer',
                fontFamily: 'monospace',
                fontSize: 11,
              }}
            >
              {w}
            </button>
          ))}
        </div>
      </div>

      {/* Weight matrix overlay */}
      {showWeight && (
        <div style={{
          marginTop: 12,
          padding: 16,
          border: '1px solid rgba(255,255,255,0.12)',
          borderRadius: 6,
          background: 'rgba(0,0,0,0.95)',
        }}>
          <MatrixDisplay
            matrix={weightMatrices[showWeight]}
            title={weightTitles[showWeight]}
            animated={false}
          />
          <div style={{ textAlign: 'center', color: '#666', fontFamily: 'monospace', fontSize: 10, marginTop: 8 }}>
            These weights are randomly initialized for visualization purposes.
            In a real model, they are learned during training.
          </div>
        </div>
      )}

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
          Q, K, V are all calculated from the same input X, but through different weight matrices.
          The animation above highlights each row of X as it's being projected into Q-space.
          Click a weight button to inspect the actual Wq, Wk, Wv matrices.
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage3_LinearProjection;
