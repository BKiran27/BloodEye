import React from 'react';
import {
  BookOpen,
  Target,
  GitCompare,
  Cpu,
  Sliders,
  Activity,
  Layers,
  CheckCircle2,
  ShieldAlert,
} from 'lucide-react';

export const ResearchDocs: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const sections = [
    {
      id: 'problem-statement',
      icon: BookOpen,
      title: '1. Problem Statement',
      accent: 'text-cyan-500',
      body: (
        <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
          Conventional ABO/RhD blood group typing relies on invasive venipuncture, chemical antisera reagents, cold-chain storage, and trained laboratory technicians. While certified forward/reverse agglutination remains the clinical gold standard, remote triage and point-of-care screening settings motivate exploratory research into whether non-invasive optical ocular imaging and dermatoglyphic ridge capture carry statistical hemodynamic correlates worth investigating with modern computer vision.
        </p>
      ),
    },
    {
      id: 'research-objectives',
      icon: Target,
      title: '2. Research Objectives',
      accent: 'text-emerald-500',
      body: (
        <ul className="text-xs sm:text-sm text-slate-600 space-y-1.5 list-disc list-inside">
          <li>Quantify extractable retinal/conjunctival vascular biomarkers (Frangi Hessian vesselness, fractal dimension, AVR, hemoglobin extinction ratios) without hardware dependency.</li>
          <li>Evaluate patient-disjoint generalization using strict GroupShuffleSplit and 3-way stratified partitioning (zero identity leakage).</li>
          <li>Assess calibrated uncertainty estimation (Temperature Scaling & Shannon entropy) and explainable Grad-CAM++ saliency attribution.</li>
          <li>Benchmark multimodal feature/decision fusion combining ocular biometrics with 103x96 dermatoglyphic Gabor descriptors.</li>
        </ul>
      ),
    },
    {
      id: 'existing-vs-proposed',
      icon: GitCompare,
      title: '3. Existing vs. Proposed Systems',
      accent: 'text-blue-500',
      body: (
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse border border-slate-200 rounded-xl">
            <thead>
              <tr className="bg-slate-100 text-slate-800 text-left">
                <th className="p-2.5 border border-slate-200 font-bold">Dimension</th>
                <th className="p-2.5 border border-slate-200 font-bold">Legacy Baseline Systems</th>
                <th className="p-2.5 border border-slate-200 font-bold">BloodEye Multimodal Architecture</th>
              </tr>
            </thead>
            <tbody className="text-slate-600">
              <tr>
                <td className="p-2.5 border border-slate-200 font-semibold">Data Partitioning</td>
                <td className="p-2.5 border border-slate-200">Image-level random split (prone to patient leakage)</td>
                <td className="p-2.5 border border-slate-200">Patient-disjoint GroupShuffleSplit & 3-way stratified split</td>
              </tr>
              <tr>
                <td className="p-2.5 border border-slate-200 font-semibold">Calibration & Safety</td>
                <td className="p-2.5 border border-slate-200">Uncalibrated argmax softmax confidence</td>
                <td className="p-2.5 border border-slate-200">NLL Temperature Scaling + Entropy + Manual Serology Gate</td>
              </tr>
              <tr>
                <td className="p-2.5 border border-slate-200 font-semibold">Inference Stability</td>
                <td className="p-2.5 border border-slate-200">Single raw frame pass</td>
                <td className="p-2.5 border border-slate-200">3-Burst Laplacian Sharpness Lock + 4-View TTA + Gabor Ensemble</td>
              </tr>
              <tr>
                <td className="p-2.5 border border-slate-200 font-semibold">Explainability</td>
                <td className="p-2.5 border border-slate-200">Black-box logits</td>
                <td className="p-2.5 border border-slate-200">5-Colormap Grad-CAM++, Binary Vessel Masks, Epistemic Audit</td>
              </tr>
            </tbody>
          </table>
        </div>
      ),
    },
    {
      id: 'cnn-architecture',
      icon: Cpu,
      title: '4. CNN & Hybrid Multi-Modal Attention Architecture',
      accent: 'text-indigo-500',
      body: (
        <div className="space-y-2.5 text-xs sm:text-sm text-slate-600 leading-relaxed">
          <p>
            BloodEye pairs a spatial convolutional & attention backbone (<strong>EfficientNet-B0 / ResNet-50 + CBAM Channel-Spatial Attention</strong> in offline TensorFlow/Keras experiments) with an edge-optimized <strong>22-Feature Oculomic MLP(96, 48)</strong> and <strong>14-Feature Dermatoglyphic Gabor MLP(64, 32)</strong> that execute identically on FastAPI and in-browser JavaScript via exported weight bundles.
          </p>
          <div className="p-3 rounded-xl bg-navy-950 text-cyan-200 font-mono text-[11px] overflow-x-auto">
            Dual-Head Decomposition: P(Phenotype = X±) = P_ABO(X ∈ {'{A, B, AB, O}'}) × P_RhD(±) • Dynamic Fusion: P_fused = γ·P_ocular + (1−γ)·P_fp
          </div>
        </div>
      ),
    },
    {
      id: 'preprocessing',
      icon: Sliders,
      title: '5. Data Preprocessing & ROI Localization',
      accent: 'text-cyan-600',
      body: (
        <ul className="text-xs sm:text-sm text-slate-600 space-y-1.5 list-disc list-inside">
          <li><strong>Haar Cascade & Iris ROI Lock:</strong> Detects frontal faces/eyes (<code>haarcascade_eye.xml</code>), Hough iris boundaries, or circular retinal fundus apertures before cropping.</li>
          <li><strong>3-Frame Burst Sharpness Gate:</strong> Live scanner captures 3 consecutive frames on target lock and selects the frame with maximum Laplacian variance (σ²).</li>
          <li><strong>Illumination & Ridge Normalization:</strong> Applies CLAHE luminance equalization on CIE-L*a*b* L-channel for ocular captures, and median filtering + CLAHE on <code>103×96</code> grayscale SOCOFing normalization for fingerprints.</li>
        </ul>
      ),
    },
    {
      id: 'feature-extraction',
      icon: Activity,
      title: '6. Quantitative Feature Extraction',
      accent: 'text-rose-500',
      body: (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs text-slate-600">
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200">
            <strong className="text-navy-950 block mb-1">22 Ocular Hemodynamic & Spectral Features</strong>
            Multi-scale Frangi Hessian vesselness, Minkowski-Bouligand box-counting fractal dimension (D_f), arteriovenous ratio (AVR), tortuosity, Harris bifurcations, CIE-Lab erythema, hemoglobin 540/577nm isobestic proxy, limbal ring gradient, iris melanin proxy, and GLCM/PCA projections.
          </div>
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200">
            <strong className="text-navy-950 block mb-1">14 Dermatoglyphic Gabor & Minutiae Features</strong>
            Adaptive binary ridge density, valley-to-ridge ratio, 4-orientation Gabor energy bands (0°, 45°, 90°, 135°), whorl isotropy, loop/arch indices, orientation field coherence, minutiae corner/ending proxies, and core Shannon entropy.
          </div>
        </div>
      ),
    },
    {
      id: 'training',
      icon: Layers,
      title: '7. Model Training & Regularization',
      accent: 'text-amber-500',
      body: (
        <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
          Models are trained with standardized feature scaling (<code>StandardScaler</code>), L2 weight regularization (α = 5×10⁻⁴), Adam optimization, and post-hoc Negative Log-Likelihood (NLL) Temperature Scaling (<code>T = 1.642</code>) fitted solely on validation logits. Real training jobs launched via <code>/training</code> run epoch-by-epoch incremental fitting and persist artifacts + confusion matrices to SQLite.
        </p>
      ),
    },
    {
      id: 'validation',
      icon: CheckCircle2,
      title: '8. Validation Methodology & Calibration',
      accent: 'text-emerald-600',
      body: (
        <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
          Evaluation enforces strict patient isolation (<code>GroupShuffleSplit</code>) and untouched holdout testing (70/15/15 stratified split), measuring Top-1 Accuracy, Balanced Accuracy, Macro F1, One-vs-Rest ROC-AUC, Expected Calibration Error (ECE), Brier Score, and 4-View Test-Time Augmentation (Original, H-Flip, Contrast Boost, Center Crop).
        </p>
      ),
    },
    {
      id: 'limitations',
      icon: ShieldAlert,
      title: '9. Limitations, Scientific Integrity & Future Scope',
      accent: 'text-amber-600',
      body: (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-950 text-xs sm:text-sm space-y-2 leading-relaxed">
          <p>
            <strong>Clinical Limitation:</strong> Currently trained weights evaluate algorithmic/synthetic benchmark cohorts (640 synthetic dual-modality ocular images and 560 synthetic ridge benchmarks) alongside public unlabeled SOCOFing fingerprint fixtures. No clinical serology cohort trial has established diagnostic equivalence.
          </p>
          <p>
            <strong>Future Scope:</strong> Prospective IRB-approved clinical data collection paired with gold-standard tube/gel forward-reverse serology, dedicated hyperspectral fundus hardware, and multi-site demographic fairness validation.
          </p>
        </div>
      ),
    },
  ];

  const displayed = compact ? sections : sections;

  return (
    <div id="research-documentation" className="space-y-6 max-w-7xl mx-auto">
      <div className="border-b border-slate-200 pb-4 flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <span className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-600">
            Scientific Documentation & Architecture
          </span>
          <h2 className="text-2xl sm:text-3xl font-black text-navy-950 tracking-tight mt-0.5">
            Research Methodology & Engineering Blueprint
          </h2>
          <p className="text-xs sm:text-sm text-slate-500 mt-1">
            Transparent specification of hypothesis scope, data hygiene, multi-modal feature extraction, and validation boundaries.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5">
        {displayed.map((sec) => {
          const Icon = sec.icon;
          return (
            <article
              key={sec.id}
              className="bg-white rounded-2xl border border-slate-200/90 shadow-xs p-5 sm:p-6 space-y-3"
            >
              <h3 className="text-base sm:text-lg font-bold text-navy-950 flex items-center space-x-2.5">
                <Icon className={`w-5 h-5 ${sec.accent} shrink-0`} />
                <span>{sec.title}</span>
              </h3>
              {sec.body}
            </article>
          );
        })}
      </div>
    </div>
  );
};
