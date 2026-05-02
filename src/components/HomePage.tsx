import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { useTransformer } from '../store/TransformerContext';

const HomePage: React.FC = () => {
  const { state, setInput, runPipeline } = useTransformer();
  const [text, setText] = useState(state.inputText);

  const handleSubmit = () => {
    if (text.trim()) {
      setInput(text.trim());
      runPipeline();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSubmit();
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      style={{
        minHeight: '100vh',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '0 20px',
      }}
    >
      {/* Title */}
      <motion.h1
        initial={{ y: -20, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ delay: 0.1, duration: 0.6 }}
        style={{
          color: '#fff',
          fontFamily: 'monospace',
          fontSize: 'clamp(24px, 5vw, 42px)',
          fontWeight: 300,
          letterSpacing: 4,
          textAlign: 'center',
          marginBottom: 8,
        }}
      >
        TRANSFORMER INSIDE-OUT
      </motion.h1>

      <motion.p
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.3 }}
        style={{
          color: '#666',
          fontFamily: 'monospace',
          fontSize: 12,
          textAlign: 'center',
          marginBottom: 40,
          letterSpacing: 1,
          maxWidth: 500,
          lineHeight: 1.6,
        }}
      >
        A mathematical visualizer of the Transformer's inner data flow.
        <br />
        Every matrix is 8×8. Every step is transparent.
      </motion.p>

      {/* Input section */}
      <motion.div
        initial={{ y: 20, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ delay: 0.5, duration: 0.5 }}
        style={{
          width: '100%',
          maxWidth: 500,
          textAlign: 'center',
        }}
      >
        <div style={{
          color: '#888',
          fontFamily: 'monospace',
          fontSize: 11,
          marginBottom: 12,
        }}>
          ENTER A SHORT PHRASE (max 8 tokens)
        </div>

        <div style={{
          display: 'flex',
          gap: 8,
          alignItems: 'center',
          justifyContent: 'center',
        }}>
          <input
            value={text}
            onChange={e => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="e.g., the cat sat on mat"
            style={{
              flex: 1,
              maxWidth: 360,
              background: 'rgba(255,255,255,0.03)',
              border: '1px solid rgba(255,255,255,0.15)',
              borderRadius: 4,
              padding: '10px 14px',
              color: '#fff',
              fontFamily: 'monospace',
              fontSize: 14,
              outline: 'none',
            }}
            maxLength={50}
          />
          <button
            onClick={handleSubmit}
            style={{
              background: 'rgba(255,255,255,0.1)',
              border: '1px solid rgba(255,255,255,0.25)',
              color: '#fff',
              padding: '10px 20px',
              borderRadius: 4,
              cursor: 'pointer',
              fontFamily: 'monospace',
              fontSize: 13,
              letterSpacing: 1,
              transition: 'all 0.2s',
            }}
            onMouseEnter={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.2)'; }}
            onMouseLeave={e => { e.currentTarget.style.background = 'rgba(255,255,255,0.1)'; }}
          >
            VISUALIZE →
          </button>
        </div>

        {/* Example prompts */}
        <div style={{ marginTop: 20 }}>
          <div style={{ color: '#555', fontFamily: 'monospace', fontSize: 10, marginBottom: 8 }}>
            QUICK START:
          </div>
          <div style={{ display: 'flex', gap: 6, justifyContent: 'center', flexWrap: 'wrap' }}>
            {['the cat sat', 'dog ran in', 'a cat and', 'this is it'].map(example => (
              <button
                key={example}
                onClick={() => setText(example)}
                style={{
                  background: 'transparent',
                  border: '1px solid rgba(255,255,255,0.08)',
                  color: '#666',
                  padding: '4px 10px',
                  borderRadius: 3,
                  cursor: 'pointer',
                  fontFamily: 'monospace',
                  fontSize: 10,
                  transition: 'all 0.2s',
                }}
                onMouseEnter={e => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.3)'; e.currentTarget.style.color = '#aaa'; }}
                onMouseLeave={e => { e.currentTarget.style.borderColor = 'rgba(255,255,255,0.08)'; e.currentTarget.style.color = '#666'; }}
              >
                "{example}"
              </button>
            ))}
          </div>
        </div>
      </motion.div>

      {/* Stage overview */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.8, duration: 0.6 }}
        style={{
          marginTop: 60,
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(80px, 1fr))',
          gap: 6,
          maxWidth: 700,
          width: '100%',
        }}
      >
        {[
          'Emb', 'Pos', 'QKV', 'Attn', 'Smax', '+Norm', 'FFN', 'Out'
        ].map((label, i) => (
          <div key={i} style={{
            textAlign: 'center',
            padding: '8px 4px',
            border: '1px solid rgba(255,255,255,0.06)',
            borderRadius: 4,
          }}>
            <div style={{ color: '#555', fontFamily: 'monospace', fontSize: 9, marginBottom: 2 }}>STAGE {i + 1}</div>
            <div style={{ color: '#888', fontFamily: 'monospace', fontSize: 11 }}>{label}</div>
          </div>
        ))}
      </motion.div>

      <div style={{ marginTop: 30, color: '#444', fontFamily: 'monospace', fontSize: 9, textAlign: 'center' }}>
        All matrix dimensions: 8×8 | Monochrome opacity = value magnitude
      </div>
    </motion.div>
  );
};

export default HomePage;
