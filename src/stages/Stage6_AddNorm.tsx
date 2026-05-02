import React from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { DIM } from '../engine/tokenizer';

const Stage6_AddNorm: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  if (!data) return null;

  return (
    <StageContainer
      stageId={6}
      title="Residual Connection & Layer Normalization"
      formula={`\\text{Output} = \\text{LayerNorm}(\\mathbf{X} + \\text{Attn}(\\mathbf{X})) \\quad \\text{Output} \\in \\mathbb{R}^{${data.seqLen} \\times ${DIM}}`}
      description={`The attention output (${data.seqLen}×${DIM}) is added back to the original input (${data.seqLen}×${DIM}) via a residual (skip) connection, then normalized. The residual path allows gradients to flow directly through the network during training, while LayerNorm stabilizes activations.`}
    >
      {/* Residual connection visualization with SVG arrow */}
      <div style={{ position: 'relative', marginBottom: 16 }}>
        {/* Two matrices side by side */}
        <div style={{
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          gap: 12,
          marginBottom: 8,
        }}>
          <MatrixDisplay
            matrix={data.positioned}
            rowLabels={data.inputTokens}
            title="INPUT (X)"
          />
          <MatrixDisplay
            matrix={data.attentionOutput}
            rowLabels={data.inputTokens}
            title="ATTENTION OUTPUT (Weights × V)"
          />
        </div>

        {/* "+" symbol between sets */}
        <div style={{ textAlign: 'center', margin: '8px 0', fontFamily: 'monospace', fontSize: 22, color: '#666' }}>
          X + Attn(V) =
        </div>

        {/* Result matrix */}
        <MatrixDisplay
          matrix={data.residualOutput}
          rowLabels={data.inputTokens}
          title="RESIDUAL SUM (X + Attention(X))"
        />
      </div>

      <div style={{ textAlign: 'center', margin: '16px 0', fontFamily: 'monospace', fontSize: 18, color: '#666' }}>
        ⟶ LayerNorm ⟶
      </div>

      <MatrixDisplay
        matrix={data.normOutput}
        rowLabels={data.inputTokens}
        title="LAYER NORMALIZED OUTPUT"
      />

      {/* Stats */}
      <div style={{ display: 'flex', justifyContent: 'center', gap: 32, marginTop: 16 }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ color: '#999', fontFamily: 'monospace', fontSize: 11 }}>Pre-Norm Mean</div>
          <div style={{ color: '#ccc', fontFamily: 'monospace', fontSize: 13 }}>
            {(data.residualOutput.reduce((s, row) => s + row.reduce((a, b) => a + b, 0) / row.length, 0) / data.residualOutput.length).toFixed(4)}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ color: '#999', fontFamily: 'monospace', fontSize: 11 }}>Post-Norm Mean</div>
          <div style={{ color: '#ccc', fontFamily: 'monospace', fontSize: 13 }}>
            {(data.normOutput.reduce((s, row) => s + row.reduce((a, b) => a + b, 0) / row.length, 0) / data.normOutput.length).toFixed(4)}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ color: '#999', fontFamily: 'monospace', fontSize: 11 }}>Post-Norm Std</div>
          <div style={{ color: '#ccc', fontFamily: 'monospace', fontSize: 13 }}>
            {(
              Math.sqrt(
                data.normOutput.reduce((s, row) => s + row.reduce((a, b) => a + Math.pow(b, 2), 0), 0) /
                (data.normOutput.length * data.normOutput[0].length)
              )
            ).toFixed(4)}
          </div>
        </div>
      </div>

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
          The dashed golden path shows the residual (skip) connection — input X flows directly to the sum without passing through
          attention, preserving gradient flow. After LayerNorm, each row has near-zero mean and near-unit variance.
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage6_AddNorm;
