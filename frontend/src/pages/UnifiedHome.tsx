import React from 'react';
import { ImageAnalysis } from './ImageAnalysis';
import { Dashboard } from './Dashboard';

export const UnifiedHome: React.FC = () => {
  return (
    <div className="space-y-12">
      <section id="scanner-studio">
        <ImageAnalysis />
      </section>

      <section id="biomedical-telemetry" className="border-t-2 border-slate-200 pt-10">
        <Dashboard embedded={true} />
      </section>
    </div>
  );
};
