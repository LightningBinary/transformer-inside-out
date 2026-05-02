import React from 'react';

const STAGE_NAMES = [
  'Input & Embed',
  'Positional Enc',
  'QKV Projection',
  'Self-Attention',
  'Softmax',
  'Add & Norm',
  'Feed-Forward',
  'Output Head',
];

interface SideNavProps {
  currentStage: number;
  onNavigate: (stage: number) => void;
}

const SideNav: React.FC<SideNavProps> = ({ currentStage, onNavigate }) => {
  return (
    <div style={{
      position: 'fixed',
      right: 12,
      top: '50%',
      transform: 'translateY(-50%)',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      gap: 6,
      zIndex: 100,
    }}>
      {STAGE_NAMES.map((name, i) => {
        const idx = i + 1;
        const isActive = idx === currentStage;
        const isPast = idx < currentStage;
        return (
          <button
            key={idx}
            onClick={() => onNavigate(idx)}
            title={name}
            style={{
              width: isActive ? 36 : 28,
              height: isActive ? 36 : 28,
              borderRadius: '50%',
              border: `2px solid ${
                isActive ? 'rgba(255,255,255,0.8)' : isPast ? 'rgba(255,255,255,0.25)' : 'rgba(255,255,255,0.1)'
              }`,
              background: isActive
                ? 'rgba(255,255,255,0.15)'
                : isPast
                  ? 'rgba(255,255,255,0.06)'
                  : 'transparent',
              color: isActive ? '#fff' : isPast ? '#aaa' : '#555',
              fontFamily: 'monospace',
              fontSize: isActive ? 11 : 9,
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              transition: 'all 0.25s ease',
              position: 'relative',
            }}
            onMouseEnter={e => {
              if (!isActive) {
                e.currentTarget.style.borderColor = 'rgba(255,255,255,0.4)';
                e.currentTarget.style.color = '#ccc';
              }
            }}
            onMouseLeave={e => {
              if (!isActive) {
                e.currentTarget.style.borderColor = isPast ? 'rgba(255,255,255,0.25)' : 'rgba(255,255,255,0.1)';
                e.currentTarget.style.color = isPast ? '#aaa' : '#555';
              }
            }}
          >
            {idx}
          </button>
        );
      })}
      {/* Scroll to top */}
      <button
        onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
        title="Scroll to top"
        style={{
          marginTop: 8,
          width: 22,
          height: 22,
          borderRadius: '50%',
          border: '1px solid rgba(255,255,255,0.1)',
          background: 'transparent',
          color: '#555',
          fontFamily: 'monospace',
          fontSize: 10,
          cursor: 'pointer',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        ↑
      </button>
    </div>
  );
};

export default SideNav;
