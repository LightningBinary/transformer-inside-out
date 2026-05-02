import React from 'react';
import ReactDOM from 'react-dom/client';
import { TransformerProvider } from './store/TransformerContext';
import App from './App';
import 'katex/dist/katex.min.css';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <TransformerProvider>
      <App />
    </TransformerProvider>
  </React.StrictMode>
);
