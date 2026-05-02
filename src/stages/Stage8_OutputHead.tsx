import React, { useState, useMemo } from 'react';
import { useTransformer } from '../store/TransformerContext';
import StageContainer from '../components/StageContainer';
import { softmax1d } from '../engine/matrix';
import { DIM } from '../engine/tokenizer';

const Stage8_OutputHead: React.FC = () => {
  const { state } = useTransformer();
  const data = state.stageData;
  const [temperature, setTemperature] = useState(1.0);

  const adjustedProbs = useMemo(() => {
    if (!data) return [];
    const scaledLogits = data.logits.map(v => v / temperature);
    return softmax1d(scaledLogits);
  }, [data, temperature]);

  if (!data) return null;

  // Get top-8 predictions
  const topK = useMemo(() => {
    const indexed = adjustedProbs.map((p, i) => ({ p, i, word: data.vocabulary[i] }));
    indexed.sort((a, b) => b.p - a.p);
    return indexed.slice(0, 8);
  }, [adjustedProbs, data]);

  const maxProb = Math.max(...adjustedProbs);

  return (
    <StageContainer
      stageId={8}
      title="Output Head & Temperature Scaling"
      formula="\mathbf{p}_i = \frac{\exp(\mathbf{z}_i / \tau)}{\sum_j \exp(\mathbf{z}_j / \tau)}"
      description={`The last token's hidden state (the ${data.seqLen}th row of FFN output, shape 1×${DIM}) is projected through the output weight matrix to produce logits over the vocabulary. Softmax converts these to probabilities. The predicted next token is the one with highest probability.`}
    >
      {/* Logits */}
      <div style={{ marginBottom: 20 }}>
        <div style={{ textAlign: 'center', color: '#888', fontFamily: 'monospace', fontSize: 11, marginBottom: 8 }}>
          LOGITS (projected from last token's hidden state)
        </div>
        <div style={{
          display: 'flex',
          justifyContent: 'center',
          gap: 2,
          flexWrap: 'wrap',
        }}>
          {data.logits.map((v, i) => (
            <div key={i} style={{
              width: 28,
              height: 20,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: `rgba(255,255,255,${Math.min(1, Math.abs(v) / 3) * 0.15})`,
              border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: 2,
              fontFamily: 'monospace',
              fontSize: 8,
              color: v > 0 ? '#8cf' : '#f88',
            }}>
              {v.toFixed(1)}
            </div>
          ))}
        </div>
      </div>

      {/* Temperature slider */}
      <div style={{
        marginBottom: 20,
        textAlign: 'center',
        padding: '12px 16px',
        border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: 6,
        background: 'rgba(255,255,255,0.02)',
      }}>
        <div style={{ color: '#aaa', fontFamily: 'monospace', fontSize: 11, marginBottom: 8 }}>
          TEMPERATURE (τ): <span style={{ color: '#fff', fontWeight: 'bold' }}>{temperature.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min="0.1"
          max="3.0"
          step="0.05"
          value={temperature}
          onChange={e => setTemperature(parseFloat(e.target.value))}
          style={{
            width: '60%',
            maxWidth: 300,
            accentColor: '#fff',
            cursor: 'pointer',
          }}
        />
        <div style={{ display: 'flex', justifyContent: 'center', gap: 24, marginTop: 4 }}>
          <span style={{ color: '#666', fontFamily: 'monospace', fontSize: 9 }}>Sharp (τ→0)</span>
          <span style={{ color: '#666', fontFamily: 'monospace', fontSize: 9 }}>Neutral (τ=1)</span>
          <span style={{ color: '#666', fontFamily: 'monospace', fontSize: 9 }}>Flat (τ→∞)</span>
        </div>
      </div>

      {/* Probability bars */}
      <div style={{ marginBottom: 16 }}>
        <div style={{ textAlign: 'center', color: '#888', fontFamily: 'monospace', fontSize: 11, marginBottom: 8 }}>
          TOP-8 PREDICTIONS (temperature = {temperature.toFixed(2)})
        </div>
        {topK.map((item, i) => (
          <div key={item.i} style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            marginBottom: 4,
            padding: '2px 8px',
            background: i === 0 ? 'rgba(255,255,255,0.03)' : 'transparent',
            borderRadius: 3,
          }}>
            <span style={{
              color: i === 0 ? '#fff' : '#888',
              fontFamily: 'monospace',
              fontSize: 10,
              width: 16,
              textAlign: 'right',
            }}>
              #{i + 1}
            </span>
            <span style={{
              color: i === 0 ? '#fff' : '#aaa',
              fontFamily: 'monospace',
              fontSize: 13,
              width: 60,
            }}>
              {item.word}
            </span>
            <div style={{
              flex: 1,
              height: 16,
              background: 'rgba(255,255,255,0.05)',
              borderRadius: 2,
              position: 'relative',
              overflow: 'hidden',
            }}>
              <div style={{
                width: `${(item.p / maxProb) * 100}%`,
                height: '100%',
                background: i === 0
                  ? 'linear-gradient(90deg, rgba(255,255,255,0.4), rgba(255,255,255,0.15))'
                  : 'rgba(255,255,255,0.1)',
                borderRadius: 2,
                transition: 'width 0.3s ease',
              }} />
            </div>
            <span style={{
              color: i === 0 ? '#fff' : '#888',
              fontFamily: 'monospace',
              fontSize: 10,
              width: 50,
              textAlign: 'right',
            }}>
              {(item.p * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>

      {/* Computation formula */}
      <div style={{
        margin: '16px 0',
        padding: '12px 16px',
        border: '1px solid rgba(255,255,255,0.08)',
        borderRadius: 6,
        background: 'rgba(255,255,255,0.02)',
        fontFamily: 'monospace',
      }}>
        <div style={{ textAlign: 'center', color: '#bbb', fontSize: 11, marginBottom: 10, letterSpacing: 1 }}>
          HOW THE PREDICTION IS COMPUTED
        </div>

        <div style={{ color: '#999', fontSize: 11, lineHeight: 2 }}>
          <div style={{ marginBottom: 6 }}>
            <span style={{ color: '#888' }}>Step 1 — Last hidden state </span>
            <span style={{ color: '#8cf' }}>h</span>
            <span style={{ color: '#666' }}> (8-dim vector from FFN output's last row):</span>
          </div>
          <div style={{
            padding: '4px 10px',
            background: 'rgba(100,200,255,0.04)',
            borderRadius: 3,
            marginBottom: 8,
            fontSize: 10,
            color: '#8cf',
            textAlign: 'center',
          }}>
            h = [{data.ffnOutput[data.seqLen - 1].map(v => v.toFixed(3)).join(', ')}]
          </div>

          <div style={{ marginBottom: 6 }}>
            <span style={{ color: '#888' }}>Step 2 — Logits = </span>
            <span style={{ color: '#fcb' }}>W<sub>out</sub></span>
            <span style={{ color: '#666' }}> × </span>
            <span style={{ color: '#8cf' }}>h</span>
            <span style={{ color: '#666' }}> (matrix-vector multiply):</span>
          </div>
          <div style={{
            padding: '4px 10px',
            background: 'rgba(255,200,100,0.04)',
            borderRadius: 3,
            marginBottom: 8,
            fontSize: 9,
            color: '#aaa',
            textAlign: 'center',
          }}>
            logit<sub>word</sub> = W<sub>out</sub>[word][0]×h[0] + W<sub>out</sub>[word][1]×h[1] + ... + W<sub>out</sub>[word][7]×h[7]
          </div>

          <div style={{ marginBottom: 6 }}>
            <span style={{ color: '#888' }}>Step 3 — Top-5 logits (before Softmax):</span>
          </div>
          <div style={{
            display: 'flex',
            justifyContent: 'center',
            gap: 12,
            flexWrap: 'wrap',
            marginBottom: 8,
          }}>
            {topK.slice(0, 5).map(item => (
              <div key={item.i} style={{
                padding: '3px 8px',
                border: '1px solid rgba(255,255,255,0.08)',
                borderRadius: 3,
                background: 'rgba(255,255,255,0.02)',
                fontSize: 10,
                textAlign: 'center',
              }}>
                <div style={{ color: '#aaa' }}>{item.word}</div>
                <div style={{ color: '#fcb' }}>z = {data.logits[item.i].toFixed(2)}</div>
              </div>
            ))}
          </div>

          <div style={{ marginBottom: 6 }}>
            <span style={{ color: '#888' }}>Step 4 — Softmax: P(word) = </span>
            <span style={{ color: '#6f6' }}>exp(z / τ)</span>
            <span style={{ color: '#666' }}> / </span>
            <span style={{ color: '#666' }}>∑<sub>all words</sub> exp(z<sub>i</sub> / τ)</span>
          </div>
          <div style={{
            padding: '4px 10px',
            background: 'rgba(100,255,100,0.04)',
            borderRadius: 3,
            fontSize: 9,
            color: '#6f6',
            textAlign: 'center',
          }}>
            P('{topK[0].word}') = exp({data.logits[topK[0].i].toFixed(2)} / {temperature.toFixed(2)}) / Z = {(topK[0].p * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <div style={{ marginTop: 16, textAlign: 'center' }}>
        <p style={{ color: '#666', fontFamily: 'monospace', fontSize: 11, lineHeight: 1.6 }}>
          Low temperature (τ ≪ 1) sharpens the distribution — the model becomes more confident.
          High temperature (τ ≫ 1) flattens it — all tokens become nearly equally likely.
          Adjust the slider above to see the effect in real time.
        </p>
      </div>
    </StageContainer>
  );
};

export default Stage8_OutputHead;
