import React from 'react';

interface FlowStep {
  label: string;
  color?: string;
}

interface FlowBannerProps {
  steps: FlowStep[];
  style?: React.CSSProperties;
}

/** A horizontal flow banner: step → step → step */
export const FlowBanner: React.FC<FlowBannerProps> = ({ steps, style }) => (
  <div style={{
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 4,
    flexWrap: 'wrap',
    padding: '10px 16px',
    marginBottom: 16,
    border: '1px solid rgba(255,255,255,0.06)',
    borderRadius: 6,
    background: 'rgba(255,255,255,0.015)',
    ...style,
  }}>
    {steps.map((step, i) => (
      <React.Fragment key={i}>
        {i > 0 && (
          <svg width="24" height="16" viewBox="0 0 24 16" style={{ flexShrink: 0 }}>
            <line x1="0" y1="8" x2="18" y2="8" stroke="rgba(255,255,255,0.15)" strokeWidth="1" />
            <polygon points="14,3 22,8 14,13" fill="rgba(255,255,255,0.15)" />
          </svg>
        )}
        <span style={{
          color: step.color || 'rgba(255,255,255,0.6)',
          fontFamily: 'monospace',
          fontSize: 11,
          whiteSpace: 'nowrap',
          letterSpacing: 0.5,
        }}>
          {step.label}
        </span>
      </React.Fragment>
    ))}
  </div>
);

/** Simple inline arrow label */
export const ArrowLabel: React.FC<{ label: string; color?: string }> = ({ label, color = 'rgba(255,255,255,0.2)' }) => (
  <div style={{
    textAlign: 'center',
    padding: '4px 0',
    color,
    fontFamily: 'monospace',
    fontSize: 10,
    letterSpacing: 1,
  }}>
    <svg width="24" height="20" viewBox="0 0 24 20" style={{ display: 'block', margin: '0 auto' }}>
      <line x1="12" y1="0" x2="12" y2="14" stroke={color} strokeWidth="1" />
      <polygon points="7,10 12,18 17,10" fill={color} />
    </svg>
    {label}
  </div>
);

/** Vertical connector between stages */
export const StageConnector: React.FC<{ from?: number; to?: number; label?: string }> = ({ from, to, label }) => {
  const defaultLabel = from && to ? `Stage ${from} → ${to}` : '';
  return (
    <div style={{
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      padding: '12px 0',
      color: 'rgba(255,255,255,0.12)',
      fontFamily: 'monospace',
      fontSize: 10,
      gap: 3,
    }}>
      <svg width="24" height="40" viewBox="0 0 24 40">
        <defs>
          <marker id="arrowhead" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">
            <polygon points="0 0, 8 3, 0 6" fill="rgba(255,255,255,0.15)" />
          </marker>
        </defs>
        <line x1="12" y1="0" x2="12" y2="32" stroke="rgba(255,255,255,0.15)" strokeWidth="1.5" strokeDasharray="4,3" markerEnd="url(#arrowhead)" />
      </svg>
      {label && <span style={{ color: 'rgba(255,255,255,0.08)', fontSize: 8 }}>{label}</span>}
      {defaultLabel && !label && <span style={{ color: 'rgba(255,255,255,0.06)', fontSize: 8 }}>{defaultLabel}</span>}
    </div>
  );
};
