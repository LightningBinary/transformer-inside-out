import React, { createContext, useContext, useReducer, ReactNode } from 'react';
import { StageData } from '../types';
import { computePipeline } from '../engine/transformer';

interface TransformerState {
  inputText: string;
  stageData: StageData | null;
  currentStage: number;
}

type TransformerAction =
  | { type: 'SET_INPUT'; payload: string }
  | { type: 'RUN_PIPELINE' }
  | { type: 'SET_STAGE'; payload: number };

const initialState: TransformerState = {
  inputText: 'the cat did not cross the street because it was too',
  stageData: null,
  currentStage: 0,
};

function reducer(state: TransformerState, action: TransformerAction): TransformerState {
  switch (action.type) {
    case 'SET_INPUT':
      return { ...state, inputText: action.payload };
    case 'RUN_PIPELINE':
      return {
        ...state,
        stageData: computePipeline(state.inputText),
        currentStage: 1,
      };
    case 'SET_STAGE':
      return { ...state, currentStage: action.payload };
    default:
      return state;
  }
}

interface TransformerContextType {
  state: TransformerState;
  setInput: (text: string) => void;
  runPipeline: () => void;
  setStage: (stage: number) => void;
}

const TransformerContext = createContext<TransformerContextType | null>(null);

export function TransformerProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, initialState);

  const value = {
    state,
    setInput: (text: string) => dispatch({ type: 'SET_INPUT', payload: text }),
    runPipeline: () => dispatch({ type: 'RUN_PIPELINE' }),
    setStage: (stage: number) => dispatch({ type: 'SET_STAGE', payload: stage }),
  };

  return (
    <TransformerContext.Provider value={value}>
      {children}
    </TransformerContext.Provider>
  );
}

export function useTransformer() {
  const ctx = useContext(TransformerContext);
  if (!ctx) throw new Error('useTransformer must be used within TransformerProvider');
  return ctx;
}
