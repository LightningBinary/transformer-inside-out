import React, { useState } from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { DIM } from '../engine/tokenizer';

const Stage4_SelfAttention: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  if (!data) return null;

  const [highlightRow, setHighlightRow] = useState<number | null>(null);

  return (
    <StageContainer
      stageId={4}
      title="Self-Attention Interaction"
      formula={`\\text{Scores} = \\mathbf{Q} \\mathbf{K}^T \\quad \\text{Scores} \\in \\mathbb{R}^{${data.seqLen} \\times ${data.seqLen}}`}
      description={`The Query matrix (${data.seqLen}×${DIM}) is multiplied by the transpose of the Key matrix (${DIM}×${data.seqLen}). Entry (i,j) in the resulting score matrix (${data.seqLen}×${data.seqLen}) represents how much token i should attend to token j — a measure of compatibility.`}
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12, marginBottom: 16 }}>
        <MatrixDisplay
          matrix={data.Q}
          rowLabels={data.inputTokens}
          title="Q"
          highlightDim="row"
          highlightIndex={highlightRow}
        />
        <MatrixDisplay
          matrix={data.K}
          rowLabels={data.inputTokens}
          title="K"
          highlightDim="row"
          highlightIndex={highlightRow}
        />
      </div>

      <div style={{ textAlign: 'center', margin: '8px 0', fontFamily: 'monospace', fontSize: 18, color: '#666' }}>
        Q × Kᵗ =
      </div>

      <MatrixDisplay
        matrix={data.attentionScores}
        rowLabels={data.inputTokens}
        colLabels={data.inputTokens}
        title="RAW ATTENTION SCORES (Q × Kᵗ)"
        highlightDim="row"
        highlightIndex={highlightRow}
      />

      {/* Row selector */}
      <div style={{ textAlign: 'center', marginTop: 16 }}>
        <span style={{ color: '#888', fontFamily: 'monospace', fontSize: 11, marginRight: 8 }}>
          HIGHLIGHT TOKEN:
        </span>
        {data.inputTokens.map((tok, i) => (
          <button
            key={i}
            onClick={() => setHighlightRow(highlightRow === i ? null : i)}
            style={{
              background: highlightRow === i ? 'rgba(255,255,255,0.15)' : 'transparent',
              border: `1px solid ${highlightRow === i ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.15)'}`,
              color: highlightRow === i ? '#fff' : '#888',
              padding: '3px 8px',
              margin: '0 2px',
              borderRadius: 3,
              cursor: 'pointer',
              fontFamily: 'monospace',
              fontSize: 10,
            }}
          >
            {tok}
          </button>
        ))}
      </div>

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#666', fontFamily: 'monospace', fontSize: 11, lineHeight: 1.6 }}>
          Higher scores (brighter cells) indicate that the row-token finds the column-token's
          content more relevant. Click a token button above to highlight its attention pattern.
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage4_SelfAttention;
