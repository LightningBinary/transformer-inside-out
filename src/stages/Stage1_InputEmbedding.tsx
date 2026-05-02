import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { useTransformer } from '../store/TransformerContext';
import MatrixDisplay from '../components/MatrixDisplay';
import StageContainer from '../components/StageContainer';
import { VOCABULARY, getEmbeddingTable, DIM } from '../engine/tokenizer';

const Stage1_InputEmbedding: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [showEmbedTable, setShowEmbedTable] = useState(false);

  if (!data) return null;

  const tokens = data.inputTokens;
  const embeddingTable = getEmbeddingTable();

  return (
    <StageContainer
      stageId={1}
      title="Tokenization & Input Embedding"
      formula={`\\mathbf{E} = \\text{Embedding}(\\text{TokenIDs}) \\quad \\mathbf{E} \\in \\mathbb{R}^{${data.seqLen} \\times ${DIM}}`}
      description={`Text input is split into tokens, each mapped to a token ID. These IDs look up an embedding table — a learned matrix of shape Vocabulary×8 — to produce ${DIM}-dimensional dense vectors. The result is a ${data.seqLen}×${DIM} matrix where each row represents a token's latent representation. As you scroll down, note how the sequence length (${data.seqLen}) determines the matrix height.`}
    >
      {/* Down arrow: Token IDs → Embedding Table lookup */}
      <div style={{ textAlign: 'center', marginBottom: 16 }}>
        <svg width="24" height="18" viewBox="0 0 24 18" style={{ display: 'block', margin: '0 auto' }}>
          <line x1="12" y1="0" x2="12" y2="14" stroke="rgba(255,255,255,0.15)" strokeWidth="1.5" strokeDasharray="3,2" />
          <polygon points="7,10 12,16 17,10" fill="rgba(255,255,255,0.15)" />
        </svg>
      </div>

      {/* Input tokens display */}
      <div style={{ marginBottom: 20 }}>
        <div style={{ textAlign: 'center', marginBottom: 14 }}>
          <span style={{ color: '#aaa', fontFamily: 'monospace', fontSize: 12, letterSpacing: 1 }}>INPUT TOKENS</span>
        </div>
        <div style={{
          display: 'flex',
          justifyContent: 'center',
          gap: 10,
          flexWrap: 'wrap',
        }}>
          {tokens.map((token, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.08 }}
              style={{
                padding: '8px 14px',
                border: '1px solid rgba(255,255,255,0.25)',
                borderRadius: 4,
                fontFamily: 'monospace',
                fontSize: 14,
                color: data.tokenIds[i] === 0 ? '#666' : '#fff',
                background: data.tokenIds[i] === 0 ? 'rgba(255,255,255,0.02)' : 'rgba(255,255,255,0.06)',
                textAlign: 'center',
              }}
            >
              <div style={{ fontSize: 10, color: '#777', marginBottom: 3 }}>t{i}</div>
              <div style={{ fontWeight: 'bold' }}>{token}</div>
              <div style={{ fontSize: 10, color: '#777', marginTop: 3 }}>
                ID: <span style={{ color: data.tokenIds[i] === 0 ? '#555' : '#aaf' }}>{data.tokenIds[i]}</span>
              </div>
            </motion.div>
          ))}
        </div>
      </div>

      {/* "Key → Value" diagram */}
      <div style={{
        textAlign: 'center',
        margin: '16px 0',
        padding: '12px',
        border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 6,
        background: 'rgba(255,255,255,0.01)',
      }}>
        <div style={{ color: '#999', fontFamily: 'monospace', fontSize: 12, marginBottom: 8 }}>
          Each Token ID is a "key" into the Embedding Table
        </div>
        <div style={{
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          gap: 12,
          flexWrap: 'wrap',
        }}>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.3 }}
            style={{
              padding: '6px 14px',
              border: '1px solid rgba(255,255,255,0.2)',
              borderRadius: 4,
              background: 'rgba(255,255,255,0.04)',
              fontFamily: 'monospace',
              fontSize: 13,
              color: '#fff',
            }}
          >
            the (ID: {data.tokenIds[0]})
          </motion.div>
          <motion.div
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            transition={{ delay: 0.6 }}
            style={{ fontFamily: 'monospace', fontSize: 18, color: '#555' }}
          >
            →
          </motion.div>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.9 }}
            style={{
              padding: '6px 14px',
              border: '1px solid rgba(100,200,255,0.3)',
              borderRadius: 4,
              background: 'rgba(100,200,255,0.05)',
              fontFamily: 'monospace',
              fontSize: 12,
              color: '#8cf',
            }}
          >
            Row {data.tokenIds[0]}: [ {data.embedding[0].map(v => v.toFixed(2)).slice(0, 4).join(', ')}, ... ]
          </motion.div>
        </div>
      </div>

      {/* Embedding Matrix */}
      <MatrixDisplay
        matrix={data.embedding}
        rowLabels={tokens}
        title={`EMBEDDING MATRIX (E) — ${data.seqLen}×${DIM}, each row is a token's dense vector`}
      />

      {/* Embedding Table toggle */}
      <div style={{ textAlign: 'center', marginTop: 16 }}>
        <button
          onClick={() => setShowEmbedTable(!showEmbedTable)}
          style={{
            background: showEmbedTable ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.05)',
            border: '1px solid rgba(255,255,255,0.25)',
            color: showEmbedTable ? '#fff' : '#aaa',
            padding: '8px 18px',
            borderRadius: 4,
            cursor: 'pointer',
            fontFamily: 'monospace',
            fontSize: 12,
            letterSpacing: 1,
          }}
          onMouseEnter={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.12)'; }}
          onMouseLeave={e => { e.currentTarget.style.background = showEmbedTable ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.05)'; }}
        >
          {showEmbedTable ? 'HIDE EMBEDDING TABLE' : 'SHOW EMBEDDING TABLE (24×8)'}
        </button>
      </div>

      {/* Embedding Table overlay */}
      {showEmbedTable && (
        <motion.div
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: 'auto' }}
          style={{
            marginTop: 16,
            padding: 16,
            border: '1px solid rgba(255,255,255,0.12)',
            borderRadius: 6,
            background: 'rgba(0,0,0,0.95)',
            overflow: 'auto',
          }}
        >
          <div style={{ textAlign: 'center', color: '#bbb', fontFamily: 'monospace', fontSize: 13, marginBottom: 12, letterSpacing: 1 }}>
            FULL EMBEDDING TABLE — Vocabulary × 8
          </div>
          <div style={{
            display: 'grid',
            gridTemplateColumns: `80px repeat(8, 1fr)`,
            gap: 2,
            minWidth: 500,
          }}>
            {/* Header */}
            <div style={{ color: '#888', fontFamily: 'monospace', fontSize: 10, padding: '4px 6px', textAlign: 'center' }}>Token</div>
            {Array.from({ length: 8 }, (_, i) => (
              <div key={i} style={{ color: '#888', fontFamily: 'monospace', fontSize: 10, padding: '4px 6px', textAlign: 'center' }}>d{i}</div>
            ))}
            {/* Rows */}
            {embeddingTable.map((row, idx) => {
              const isUsed = data.tokenIds.includes(idx);
              return (
                <React.Fragment key={idx}>
                  <div style={{
                    color: isUsed ? '#fff' : '#666',
                    fontFamily: 'monospace',
                    fontSize: 10,
                    padding: '4px 6px',
                    textAlign: 'right',
                    background: isUsed ? 'rgba(255,255,255,0.06)' : 'transparent',
                    borderBottom: '1px solid rgba(255,255,255,0.04)',
                  }}>
                    {VOCABULARY[idx]} (id:{idx})
                  </div>
                  {row.map((v, j) => (
                    <div key={j} style={{
                      fontFamily: 'monospace',
                      fontSize: 10,
                      padding: '4px 6px',
                      textAlign: 'center',
                      color: isUsed ? '#aef' : '#555',
                      background: isUsed ? 'rgba(100,200,255,0.05)' : 'transparent',
                      borderBottom: '1px solid rgba(255,255,255,0.04)',
                    }}>
                      {v.toFixed(2)}
                    </div>
                  ))}
                </React.Fragment>
              );
            })}
          </div>
          <div style={{ textAlign: 'center', color: '#666', fontFamily: 'monospace', fontSize: 10, marginTop: 10 }}>
            Highlighted rows = token IDs used by this input
          </div>
        </motion.div>
      )}

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#777', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.7 }}>
        The embedding table has shape {VOCABULARY.length}×{DIM} (vocabulary size × dimension). Each Token ID selects its row,
        producing the {data.seqLen}×{DIM} matrix shown above. Tokens with ID 0 (&lt;PAD&gt;) are padding.
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage1_InputEmbedding;
