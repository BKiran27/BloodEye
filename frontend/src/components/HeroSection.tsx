import React, { useEffect, useState } from 'react';
import { Eye, ArrowRight, BookOpen, ShieldAlert, Cpu, Activity, Github, CheckCircle2, ServerOff } from 'lucide-react';
import api from '../services/api';

interface HeroSectionProps {
  onExploreLab?: () => void;
  onViewMethodology?: () => void;
}

export const HeroSection: React.FC<HeroSectionProps> = ({ onExploreLab, onViewMethodology }) => {
  const [backendLive, setBackendLive] = useState<boolean | null>(null);

  useEffect(() => {
    let mounted = true;
    api
      .get('/health')
      .then((res) => {
        if (mounted && res.data?.status === 'ok') setBackendLive(true);
      })
      .catch(() => {
        if (mounted) setBackendLive(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  const handleExplore = () => {
    if (onExploreLab) {
      onExploreLab();
    } else {
      document.getElementById('ai-laboratory')?.scrollIntoView({ behavior: 'smooth' });
    }
  };

  const handleMethodology = () => {
    if (onViewMethodology) {
      onViewMethodology();
    } else {
      document.getElementById('research-documentation')?.scrollIntoView({ behavior: 'smooth' });
    }
  };

  return (
    <section
      aria-label="BloodEye Research Platform Introduction"
      className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-navy-950 via-slate-900 to-navy-900 text-white border border-cyan-500/25 shadow-2xl"
    >
      {/* Subtle ambient depth without generic noise */}
      <div className="pointer-events-none absolute -top-24 -right-24 w-96 h-96 rounded-full bg-cyan-500/10 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-24 -left-24 w-80 h-80 rounded-full bg-blue-600/10 blur-3xl" />

      <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 p-6 sm:p-10 lg:p-12 items-center">
        {/* Left Copy Column (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyan-500/15 border border-cyan-400/30 text-cyan-300 text-xs font-mono font-semibold">
              <Eye className="w-3.5 h-3.5" />
              <span>BLOODEYE • BIOMEDICAL AI RESEARCH</span>
            </span>

            {backendLive === true ? (
              <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-400/30 text-emerald-300 text-xs font-mono">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Backend Model API: Connected</span>
              </span>
            ) : backendLive === false ? (
              <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full bg-amber-500/15 border border-amber-400/30 text-amber-300 text-xs font-mono">
                <ServerOff className="w-3.5 h-3.5" />
                <span>Static Host: Client Demo Mode</span>
              </span>
            ) : null}
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-5xl font-black tracking-tight leading-[1.12] text-white">
            See Beyond the Eye.{' '}
            <span className="bg-gradient-to-r from-cyan-300 via-sky-400 to-blue-400 bg-clip-text text-transparent">
              Explore the Future of AI.
            </span>
          </h1>

          <p className="text-slate-300 text-sm sm:text-base leading-relaxed max-w-2xl">
            BloodEye is an experimental biomedical AI research laboratory investigating non-invasive retinal microvascular biomarkers, spectrophotometric hemoglobin reflectance, and multi-modal dermatoglyphic feature extraction with calibrated neural uncertainty and explainable saliency.
          </p>

          {/* Hero CTAs */}
          <div className="flex flex-wrap items-center gap-3.5 pt-1">
            <button
              onClick={handleExplore}
              className="px-6 py-3.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-navy-950 font-bold text-sm flex items-center space-x-2 shadow-lg shadow-cyan-500/25 transition-all active:scale-[0.98]"
            >
              <Cpu className="w-4 h-4" />
              <span>Explore AI Lab</span>
              <ArrowRight className="w-4 h-4" />
            </button>

            <button
              onClick={handleMethodology}
              className="px-6 py-3.5 rounded-xl bg-white/5 hover:bg-white/10 text-white font-semibold text-sm border border-white/15 flex items-center space-x-2 transition-all"
            >
              <BookOpen className="w-4 h-4 text-cyan-400" />
              <span>Research Methodology</span>
            </button>

            <a
              href="https://github.com/BKiran27/BloodEye"
              target="_blank"
              rel="noopener noreferrer"
              className="px-4 py-3.5 rounded-xl bg-slate-800/70 hover:bg-slate-800 text-slate-200 font-medium text-sm border border-slate-700/80 flex items-center space-x-2 transition-all"
              aria-label="View BloodEye source code on GitHub"
            >
              <Github className="w-4 h-4" />
              <span>GitHub Repo</span>
            </a>
          </div>

          {/* Scientific Integrity Chip */}
          <div className="flex items-start space-x-2.5 pt-2 text-xs text-amber-200/90 max-w-2xl">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <span>
              <strong>Investigational Research Notice:</strong> Ocular blood-group inference is unproven in clinical medicine. Never use predictions for transfusion decisions; standard laboratory agglutination testing is mandatory.
            </span>
          </div>
        </div>

        {/* Right Retinal Imaging Visual Column (5 cols) */}
        <div className="lg:col-span-5">
          <div className="glass-panel rounded-2xl p-5 space-y-4 relative shadow-2xl">
            <div className="flex items-center justify-between text-[11px] font-mono text-cyan-300 border-b border-cyan-500/20 pb-2.5">
              <span className="flex items-center space-x-1.5">
                <Activity className="w-3.5 h-3.5 text-emerald-400" />
                <span>OCULAR RETINAL TELEMETRY</span>
              </span>
              <span className="text-slate-400">λ = 540 / 580 nm</span>
            </div>

            {/* Crisp Precision Fundus Vector Visual */}
            <div className="relative flex items-center justify-center py-2">
              <svg
                viewBox="0 0 320 240"
                className="w-full max-w-[310px] h-auto drop-shadow-2xl"
                role="img"
                aria-label="Illustrative retinal fundus microvascular topology schematic"
              >
                <defs>
                  <radialGradient id="fundusGrad" cx="42%" cy="50%" r="52%">
                    <stop offset="0%" stopColor="#991b1b" stopOpacity="0.95" />
                    <stop offset="65%" stopColor="#450a0a" stopOpacity="0.98" />
                    <stop offset="100%" stopColor="#020617" stopOpacity="1" />
                  </radialGradient>
                  <radialGradient id="discGrad" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stopColor="#fef08a" />
                    <stop offset="70%" stopColor="#f59e0b" />
                    <stop offset="100%" stopColor="#b45309" stopOpacity="0" />
                  </radialGradient>
                </defs>

                {/* Optical aperture ring */}
                <circle cx="160" cy="120" r="106" fill="url(#fundusGrad)" stroke="#06b6d4" strokeOpacity="0.45" strokeWidth="1.5" />
                <circle cx="160" cy="120" r="112" fill="none" stroke="#38bdf8" strokeOpacity="0.2" strokeDasharray="4 4" strokeWidth="1" />

                {/* Optic disc & cup */}
                <circle cx="114" cy="120" r="22" fill="url(#discGrad)" opacity="0.9" />
                <circle cx="114" cy="120" r="8" fill="#fef9c3" opacity="0.7" />

                {/* Macular fovea target */}
                <circle cx="188" cy="120" r="24" fill="none" stroke="#22d3ee" strokeOpacity="0.45" strokeDasharray="3 3" strokeWidth="1.2" />
                <circle cx="188" cy="120" r="4" fill="#22d3ee" opacity="0.8" />

                {/* Retinal vascular arcades */}
                <path d="M114 120 Q 150 56 238 56" stroke="#ef4444" strokeWidth="3.2" fill="none" strokeLinecap="round" opacity="0.88" />
                <path d="M114 120 Q 156 184 240 184" stroke="#ef4444" strokeWidth="3.2" fill="none" strokeLinecap="round" opacity="0.88" />
                <path d="M114 120 Q 134 38 190 28" stroke="#f87171" strokeWidth="2.0" fill="none" strokeLinecap="round" opacity="0.78" />
                <path d="M114 120 Q 134 202 192 212" stroke="#f87171" strokeWidth="2.0" fill="none" strokeLinecap="round" opacity="0.78" />
                <path d="M150 75 Q 178 82 215 98" stroke="#fca5a5" strokeWidth="1.3" fill="none" opacity="0.7" />
                <path d="M152 165 Q 182 158 214 142" stroke="#fca5a5" strokeWidth="1.3" fill="none" opacity="0.7" />
                <path d="M114 120 Q 82 84 68 68" stroke="#dc2626" strokeWidth="2.2" fill="none" opacity="0.75" />
                <path d="M114 120 Q 80 154 68 174" stroke="#dc2626" strokeWidth="2.2" fill="none" opacity="0.75" />

                {/* Telemetry callouts */}
                <text x="195" y="106" fill="#67e8f9" fontSize="8.5" fontFamily="monospace">MACULAR ROI</text>
                <text x="78" y="92" fill="#fde047" fontSize="8" fontFamily="monospace">OPTIC DISC</text>
              </svg>
            </div>

            {/* Compact telemetry readout */}
            <div className="grid grid-cols-3 gap-2 pt-2 border-t border-cyan-500/20 text-[10px] font-mono">
              <div className="bg-navy-950/80 rounded-lg p-2 border border-slate-800">
                <span className="text-slate-400 block">FEATURE SPACE</span>
                <span className="text-cyan-300 font-bold">22 Ocular / 14 FP</span>
              </div>
              <div className="bg-navy-950/80 rounded-lg p-2 border border-slate-800">
                <span className="text-slate-400 block">CALIBRATION</span>
                <span className="text-emerald-300 font-bold">Temp Scaled + TTA</span>
              </div>
              <div className="bg-navy-950/80 rounded-lg p-2 border border-slate-800">
                <span className="text-slate-400 block">CLINICAL USE</span>
                <span className="text-amber-300 font-bold">Research Only</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
