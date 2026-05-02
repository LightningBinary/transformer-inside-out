import React, { useState, useMemo } from 'react';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { positionalEncoding } from '../engine/positional';
import { DIM } from '../engine/tokenizer';

type ViewMode = 'E' | 'PE' | 'EPE';

const Stage2_PositionalEncoding: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [viewMode, setViewMode] = useState<ViewMode>('EPE');

  if (!data) return null;

  // Generate PE matrix for display
  const peMatrix = useMemo(() => positionalEncoding(data.embedding.length, data.embedding[0].length), [data]);
  const eMatrix = data.embedding;
  const epeMatrix = data.positioned;

  const currentMatrix = viewMode === 'E' ? eMatrix : viewMode === 'PE' ? peMatrix : epeMatrix;
  const currentTitle = viewMode === 'E' ? 'EMBEDDING (E)' : viewMode === 'PE' ? 'POSITIONAL ENCODING (PE)' : 'E + PE (input to attention)';

  return (
    <StageContainer
      stageId={2}
      title="Positional Encoding"
      formula={`\\mathbf{PE}_{(pos,2i)} = \\sin\\left(\\frac{pos}{10000^{2i/${DIM}}}\\right),\\quad \\mathbf{PE}_{(pos,2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/${DIM}}}\\right)`}
      description="Self-attention has no inherent notion of token order. We inject positional information by adding sinusoidal signals to the embeddings. Different dimensions encode position at different frequencies — lower dimensions oscillate fast (nearby tokens), higher dimensions oscillate slowly (distant tokens)."
    >
      {/* Mode toggle */}
      <div style={{
        display: 'flex',
        justifyContent: 'center',
        gap: 8,
        marginBottom: 20,
      }}>
        {(['E', 'PE', 'EPE'] as ViewMode[]).map(mode => {
          const label = mode === 'E' ? 'E (Embedding)' : mode === 'PE' ? 'PE (Position)' : 'E + PE (Combined)';
          const isActive = viewMode === mode;
          return (
            <button
              key={mode}
              onClick={() => setViewMode(mode)}
              style={{
                padding: '8px 18px',
                background: isActive ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.03)',
                border: `1px solid ${isActive ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.12)'}`,
                color: isActive ? '#fff' : '#888',
                borderRadius: 4,
                cursor: 'pointer',
                fontFamily: 'monospace',
                fontSize: 12,
                letterSpacing: 1,
                transition: 'all 0.2s',
              }}
            >
              {label}
            </button>
          );
        })}
      </div>

      {/* Matrix */}

      {/* Matrix */}
      <MatrixDisplay
        matrix={currentMatrix}
        rowLabels={data.inputTokens}
        title={currentTitle}
      />

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
          {viewMode === 'E' && 'The embedding matrix before any position information is added. All positional awareness comes from the PE layer.'}
          {viewMode === 'PE' && 'Pure position signals. Odd dimensions use cosine, even dimensions use sine. The wave patterns above show the smooth variation across positions.'}
          {viewMode === 'EPE' && 'The final position-enriched embedding. Toggle between views above to see how adding PE subtly shifts the values.'}
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage2_PositionalEncoding;
