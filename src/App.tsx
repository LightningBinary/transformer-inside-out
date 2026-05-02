import React, { useEffect, useRef, useState, useCallback } from 'react';
import { useTransformer } from './store/TransformerContext';
import SideNav from './components/SideNav';
import HomeSection from './components/HomeSection';
import { StageConnector } from './components/FlowArrow';
import StageContainer from './components/StageContainer';
import Stage1_InputEmbedding from './stages/Stage1_InputEmbedding';
import Stage2_PositionalEncoding from './stages/Stage2_PositionalEncoding';
import Stage3_LinearProjection from './stages/Stage3_LinearProjection';
import Stage4_SelfAttention from './stages/Stage4_SelfAttention';
import Stage5_SoftmaxWeighting from './stages/Stage5_SoftmaxWeighting';
import Stage6_AddNorm from './stages/Stage6_AddNorm';
import Stage7_FeedForward from './stages/Stage7_FeedForward';
import Stage8_OutputHead from './stages/Stage8_OutputHead';

const STAGE_IDS = [1, 2, 3, 4, 5, 6, 7, 8];
const STAGE_LABELS: Record<number, string> = {
  1: 'Tokens → Embeddings',
  2: 'Add Position Signals',
  3: 'Project Q, K, V',
  4: 'Q × K^T Scores',
  5: 'Softmax Weights',
  6: 'Residual + LayerNorm',
  7: 'Feed-Forward Net',
  8: 'Output Probabilities',
};

const App: React.FC = () => {
  const { state, setInput, runPipeline } = useTransformer();
  const [visibleStage, setVisibleStage] = useState(0);

  const sectionRefs = useRef<(HTMLDivElement | null)[]>([null, null, null, null, null, null, null, null, null]);

  // IntersectionObserver to track visible stage
  useEffect(() => {
    const observers: IntersectionObserver[] = [];
    const handleIntersect = (entries: IntersectionObserverEntry[]) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const idx = parseInt(entry.target.getAttribute('data-stage') || '0', 10);
          setVisibleStage(idx);
        }
      }
    };

    for (let i = 0; i <= 8; i++) {
      const el = sectionRefs.current[i];
      if (el) {
        const observer = new IntersectionObserver(handleIntersect, { threshold: 0.3 });
        observer.observe(el);
        observers.push(observer);
      }
    }
    return () => observers.forEach(o => o.disconnect());
  }, []);

  const handleNavigate = useCallback((stage: number) => {
    const idx = stage;
    const el = sectionRefs.current[idx];
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (stage === 0) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, []);

  const handleRunPipeline = useCallback((text: string) => {
    setInput(text);
    runPipeline();
  }, [setInput, runPipeline]);

  return (
    <div style={{ background: '#000', color: '#fff', minHeight: '100vh' }}>
      {state.stageData && <SideNav currentStage={visibleStage} onNavigate={handleNavigate} />}

      <div ref={el => { sectionRefs.current[0] = el; }} data-stage={0}>
        <HomeSection
          inputText={state.inputText}
          hasData={!!state.stageData}
          onInputChange={setInput}
          onSubmit={handleRunPipeline}
        />
      </div>

      {state.stageData && (
        <>
          {STAGE_IDS.map((id) => (
            <React.Fragment key={id}>
              <StageConnector
                from={id - 1}
                to={id}
                label={STAGE_LABELS[id]}
              />
              <div ref={el => { sectionRefs.current[id] = el; }} data-stage={id}>
                {renderStageComponent(id)}
              </div>
            </React.Fragment>
          ))}
        </>
      )}
    </div>
  );
};

function renderStageComponent(stageId: number) {
  switch (stageId) {
    case 1: return <Stage1_InputEmbedding />;
    case 2: return <Stage2_PositionalEncoding />;
    case 3: return <Stage3_LinearProjection />;
    case 4: return <Stage4_SelfAttention />;
    case 5: return <Stage5_SoftmaxWeighting />;
    case 6: return <Stage6_AddNorm />;
    case 7: return <Stage7_FeedForward />;
    case 8: return <Stage8_OutputHead />;
    default: return null;
  }
}

export default App;
