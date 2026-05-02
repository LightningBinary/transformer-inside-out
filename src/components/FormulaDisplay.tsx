import React, { useEffect, useRef } from 'react';

interface FormulaDisplayProps {
  formula: string;
  inline?: boolean;
}

const FormulaDisplay: React.FC<FormulaDisplayProps> = ({ formula, inline = false }) => {
  const containerRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    let mounted = true;
    const render = async () => {
      try {
        const katex = await import('katex');
        if (!mounted || !containerRef.current) return;
        katex.default.render(formula, containerRef.current, {
          throwOnError: false,
          displayMode: !inline,
          trust: true,
        });
      } catch {
        // ignore
      }
    };
    render();
    return () => { mounted = false; };
  }, [formula, inline]);

  const style: React.CSSProperties = inline
    ? { display: 'inline' }
    : { display: 'block', textAlign: 'center', margin: '12px 0' };

  return (
    <span
      ref={containerRef}
      style={{
        ...style,
        color: '#fff',
        fontSize: inline ? 'inherit' : '14px',
      }}
    />
  );
};

export default FormulaDisplay;
