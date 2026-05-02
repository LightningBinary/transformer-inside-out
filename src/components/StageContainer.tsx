import React from 'react';

interface StageContainerProps {
  stageId: number;
  title: string;
  formula?: string;
  children: React.ReactNode;
  description?: string;
  extraControls?: React.ReactNode;
}

const StageContainer: React.FC<StageContainerProps> = ({ stageId, title, formula, children, description, extraControls }) => {
  return (
    <div
      id={`stage-${stageId}`}
      style={{
        maxWidth: 960,
        margin: '0 auto',
        padding: '40px 20px 40px',
      }}
    >
      {/* Stage indicator */}
      <div style={{
        textAlign: 'center',
        marginBottom: 8,
        fontFamily: 'monospace',
        fontSize: 12,
        color: '#666',
        letterSpacing: 3,
      }}>
        STAGE {stageId} / 8
      </div>

      {/* Title */}
      <h2 style={{
        textAlign: 'center',
        color: '#fff',
        fontFamily: 'monospace',
        fontSize: 24,
        fontWeight: 400,
        margin: '0 0 14px 0',
        letterSpacing: 2,
      }}>
        {title}
      </h2>

      {/* Description */}
      {description && (
        <p style={{
          textAlign: 'center',
          color: '#bbb',
          fontFamily: 'monospace',
          fontSize: 14,
          lineHeight: 1.7,
          maxWidth: 650,
          margin: '0 auto 24px',
        }}>
          {description}
        </p>
      )}

      {/* Formula */}
      {formula && (
        <div style={{
          textAlign: 'center',
          marginBottom: 28,
          color: '#eee',
        }}>
          <RenderFormula formula={formula} />
        </div>
      )}

      {/* Extra controls (above content) */}
      {extraControls && (
        <div style={{ marginBottom: 16, textAlign: 'center' }}>
          {extraControls}
        </div>
      )}

      {/* Content */}
      <div style={{
        background: 'rgba(255,255,255,0.02)',
        border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: 8,
        padding: '24px 20px',
      }}>
        {children}
      </div>
    </div>
  );
};

// Inline KaTeX renderer
const RenderFormula: React.FC<{ formula: string }> = ({ formula }) => {
  const ref = React.useRef<HTMLDivElement>(null);
  React.useEffect(() => {
    if (!ref.current) return;
    import('katex').then(katex => {
      katex.default.render(formula, ref.current!, {
        throwOnError: false,
        displayMode: true,
        trust: true,
      });
    });
  }, [formula]);

  return <div ref={ref} />;
};

export default StageContainer;
