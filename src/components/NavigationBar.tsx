import React from 'react';
import { useTransformer } from '../store/TransformerContext';

const STAGES = [
  { id: 1, label: 'Input & Embedding', short: 'Emb' },
  { id: 2, label: 'Positional Encoding', short: 'Pos' },
  { id: 3, label: 'QKV Projection', short: 'QKV' },
  { id: 4, label: 'Self-Attention', short: 'Attn' },
  { id: 5, label: 'Softmax & Weighting', short: 'Smax' },
  { id: 6, label: 'Add & Norm', short: '+Norm' },
  { id: 7, label: 'Feed-Forward', short: 'FFN' },
  { id: 8, label: 'Output Head', short: 'Out' },
];

const NavigationBar: React.FC = () => {
  const { state, setStage } = useTransformer();
  const { currentStage } = state;

  return (
    <div style={{
      display: 'flex',
      justifyContent: 'center',
      alignItems: 'center',
      gap: 4,
      padding: '10px 16px',
      borderBottom: '1px solid rgba(255,255,255,0.1)',
      background: 'rgba(0,0,0,0.8)',
      flexWrap: 'wrap',
    }}>
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: 2,
        marginRight: 12,
        color: '#666',
        fontFamily: 'monospace',
        fontSize: 11,
      }}>
        {STAGES.map((s, i) => {
          const isActive = s.id === currentStage;
          const isPast = s.id < currentStage;
          return (
            <React.Fragment key={s.id}>
              <button
                onClick={() => s.id <= currentStage && setStage(s.id)}
                style={{
                  background: isActive ? 'rgba(255,255,255,0.2)' : isPast ? 'rgba(255,255,255,0.06)' : 'transparent',
                  border: `1px solid ${isActive ? 'rgba(255,255,255,0.5)' : isPast ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.08)'}`,
                  color: isActive ? '#fff' : isPast ? '#aaa' : '#444',
                  padding: '4px 8px',
                  cursor: isPast || isActive ? 'pointer' : 'default',
                  fontFamily: 'monospace',
                  fontSize: 10,
                  borderRadius: 3,
                  transition: 'all 0.2s',
                  whiteSpace: 'nowrap',
                }}
                title={s.label}
              >
                {s.short}
              </button>
              {i < STAGES.length - 1 && (
                <span style={{ color: isPast ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.05)', fontSize: 10 }}>→</span>
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
};

export default NavigationBar;
