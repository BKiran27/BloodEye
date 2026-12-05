import React from 'react';
import { HeroSection } from '../components/HeroSection';
import { ImageAnalysis } from './ImageAnalysis';
import { Dashboard } from './Dashboard';
import { ModelEvaluation } from './ModelEvaluation';
import { ResearchDocs } from './ResearchDocs';

export const UnifiedHome: React.FC = () => {
  return (
    <div className="space-y-14">
      <HeroSection />

      <section id="ai-laboratory" className="scroll-mt-6">
        <ImageAnalysis />
      </section>

      <section id="biomedical-telemetry" className="border-t-2 border-slate-200 pt-10 scroll-mt-6">
        <Dashboard embedded={true} />
      </section>

      <section id="model-evaluation" className="border-t-2 border-slate-200 pt-10 scroll-mt-6">
        <ModelEvaluation />
      </section>

      <section id="research-documentation" className="border-t-2 border-slate-200 pt-10 scroll-mt-6">
        <ResearchDocs compact={true} />
      </section>
    </div>
  );
};
