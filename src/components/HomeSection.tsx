import React, { useState } from 'react';
import { motion } from 'framer-motion';

interface HomeSectionProps {
  inputText: string;
  hasData: boolean;
  onInputChange: (text: string) => void;
  onSubmit: (text: string) => void;
}

const HomeSection: React.FC<HomeSectionProps> = ({ inputText, hasData, onInputChange, onSubmit }) => {
  const [text, setText] = useState(inputText);

  const handleSubmit = () => {
    if (text.trim()) {
      onSubmit(text.trim());
      // Scroll to stage 1 after a brief delay
      setTimeout(() => {
        const el = document.querySelector('[data-stage="1"]');
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 300);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSubmit();
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      style={{
        minHeight: '100vh',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '0 20px',
      }}
    >
      <h1 style={{
        color: '#fff',
        fontFamily: 'monospace',
        fontSize: 'clamp(28px, 5vw, 48px)',
        fontWeight: 300,
        letterSpacing: 6,
        textAlign: 'center',
        marginBottom: 10,
      }}>
        TRANSFORMER INSIDE-OUT
      </h1>

      <p style={{
        color: '#999',
        fontFamily: 'monospace',
        fontSize: 14,
        textAlign: 'center',
        marginBottom: 44,
        letterSpacing: 2,
        maxWidth: 520,
        lineHeight: 1.7,
      }}>
        A mathematical visualizer of the Transformer's inner data flow.
        <br />
        Every matrix is 8×8. Every step is transparent.
      </p>

      <div style={{ width: '100%', maxWidth: 520, textAlign: 'center' }}>
        <div style={{
          color: '#aaa',
          fontFamily: 'monospace',
          fontSize: 12,
          marginBottom: 14,
          letterSpacing: 1,
        }}>
          ENTER A PHRASE (up to 16 tokens)
        </div>

        <div style={{ display: 'flex', gap: 10, alignItems: 'center', justifyContent: 'center', width: '100%' }}>
          <input
            value={text}
            onChange={e => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="e.g., the cat did not cross the street because it was too"
            style={{
              flex: 1,
              maxWidth: 600,
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.2)',
              borderRadius: 4,
              padding: '12px 16px',
              color: '#fff',
              fontFamily: 'monospace',
              fontSize: 14,
              outline: 'none',
            }}
            maxLength={100}
          />
          <button
            onClick={handleSubmit}
            style={{
              background: hasData ? 'rgba(255,255,255,0.06)' : 'rgba(255,255,255,0.12)',
              border: '1px solid rgba(255,255,255,0.3)',
              color: '#fff',
              padding: '12px 24px',
              borderRadius: 4,
              cursor: 'pointer',
              fontFamily: 'monospace',
              fontSize: 14,
              letterSpacing: 1,
              transition: 'all 0.2s',
            }}
            onMouseEnter={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.2)'; }}
            onMouseLeave={e => { e.currentTarget.style.background = hasData ? 'rgba(255,255,255,0.06)' : 'rgba(255,255,255,0.12)'; }}
          >
            {hasData ? 'RERUN →' : 'VISUALIZE →'}
          </button>
        </div>

        {!hasData && (
          <div style={{ marginTop: 24 }}>
            <div style={{ color: '#666', fontFamily: 'monospace', fontSize: 11, marginBottom: 10 }}>
              QUICK START:
            </div>
            <div style={{ display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap' }}>
              {['the cat did not cross the street because it was too', 'the cat sat', 'dog ran in a sun', 'a cat and the mat'].map(example => (
                <button
                  key={example}
                  onClick={() => {
                    setText(example);
                    onSubmit(example);
                    setTimeout(() => {
                      const el = document.querySelector('[data-stage="1"]');
                      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    }, 300);
                  }}
                  style={{
                    background: 'transparent',
                    border: '1px solid rgba(255,255,255,0.1)',
                    color: '#777',
                    padding: '5px 12px',
                    borderRadius: 3,
                    cursor: 'pointer',
                    fontFamily: 'monospace',
                    fontSize: 11,
                    transition: 'all 0.2s',
                  }}
                  onMouseEnter={e => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.3)'; e.currentTarget.style.color = '#bbb'; }}
                  onMouseLeave={e => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.1)'; e.currentTarget.style.color = '#777'; }}
                >
                  "{example}"
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Stage overview (only show before viz runs) */}
      {!hasData && (
        <div style={{
          marginTop: 60,
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(70px, 1fr))',
          gap: 6,
          maxWidth: 650,
          width: '100%',
        }}>
          {[
            ['Emb', 'Mapping tokens to vectors'],
            ['Pos', 'Adding position signals'],
            ['QKV', 'Projecting Q, K, V'],
            ['Attn', 'Computing attention'],
            ['Smax', 'Normalizing weights'],
            ['+Norm', 'Residual + LayerNorm'],
            ['FFN', 'Feed-forward net'],
            ['Out', 'Predicting next token'],
          ].map(([label, desc], i) => (
            <div key={i} style={{
              textAlign: 'center',
              padding: '10px 4px',
              border: '1px solid rgba(255,255,255,0.06)',
              borderRadius: 4,
            }}>
              <div style={{ color: '#666', fontFamily: 'monospace', fontSize: 10, marginBottom: 3 }}>STAGE {i + 1}</div>
              <div style={{ color: '#aaa', fontFamily: 'monospace', fontSize: 13, marginBottom: 3 }}>{label}</div>
              <div style={{ color: '#444', fontFamily: 'monospace', fontSize: 8 }}>{desc}</div>
            </div>
          ))}
        </div>
      )}

      {/* Scroll hint */}
      {hasData && (
        <div style={{
          marginTop: 30,
          color: '#555',
          fontFamily: 'monospace',
          fontSize: 11,
          textAlign: 'center',
          animation: 'pulse 2s infinite',
        }}>
          ↓ Scroll down to explore the 8 stages ↓
        </div>
      )}

      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 0.4; }
          50% { opacity: 1; }
        }
      `}</style>
    </motion.div>
  );
};

export default HomeSection;
