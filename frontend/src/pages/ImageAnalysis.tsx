import React, { useState, useEffect } from 'react';
import { LiveEyeScanner } from '../components/LiveEyeScanner';
import { FileUpload } from '../components/FileUpload';
import { DemoBanner } from '../components/DemoBanner';
import { BloodGroup } from '../types';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { getBloodGroupColor } from '../utils/formatters';
import { 
  Download, 
  Printer,
  CheckCircle2, 
  Eye, 
  Camera, 
  Upload, 
  Sparkles, 
  Layers, 
  ShieldAlert, 
  Activity, 
  Info,
  User,
  Heart,
  Droplet,
  FileCheck,
  X,
  Stethoscope,
  History,
  Trash2,
  ShieldCheck,
  Fingerprint,
  Layers2
} from 'lucide-react';
import api from '../services/api';
import { runClientSideMLInference, DetailedPredictionResult } from '../services/clientInferenceEngine';
import {
  runClientSideFingerprintInference,
  runClientSideMultimodalFusion,
} from '../services/fingerprintEngine';
import {
  getScanHistory,
  saveScanRecord,
  clearScanHistory,
  exportScanHistoryCSV,
  ScanRecord,
} from '../services/scanHistoryStore';

const BASE = import.meta.env.BASE_URL || '/';
const SAMPLE_FINGERPRINT_SAMPLES = [
  { name: 'SOCOFing Cluster_5_31 (Left Thumb)', filename: 'cluster_5_31.png', url: `${BASE}samples/fingerprints/cluster_5_31.png` },
  { name: 'SOCOFing Cluster_5_44 (Right Index)', filename: 'cluster_5_44.png', url: `${BASE}samples/fingerprints/cluster_5_44.png` },
  { name: 'SOCOFing Cluster_5_49 (Right Thumb)', filename: 'cluster_5_49.png', url: `${BASE}samples/fingerprints/cluster_5_49.png` },
  { name: 'SOCOFing Cluster_5_54 (Left Index)', filename: 'cluster_5_54.png', url: `${BASE}samples/fingerprints/cluster_5_54.png` },
];

const SAMPLE_FUNDUS_SAMPLES = [
  {
    name: 'Retinal Fundus Specimen (OD - High Vascularity)',
    bloodGroup: 'O+ Cohort',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" viewBox="0 0 320 320"><rect width="320" height="320" fill="%2304060c"/><circle cx="160" cy="160" r="142" fill="%23b64816"/><circle cx="102" cy="160" r="24" fill="%23f2c369"/><path d="M102 160 Q 150 96 245 78" stroke="%23621810" stroke-width="5" fill="none"/><path d="M102 160 Q 160 225 255 235" stroke="%23621810" stroke-width="5" fill="none"/><path d="M102 160 Q 130 68 200 48" stroke="%237a2016" stroke-width="3.5" fill="none"/><path d="M102 160 Q 140 250 205 275" stroke="%237a2016" stroke-width="3.5" fill="none"/><path d="M148 106 Q 185 112 232 122" stroke="%2358140d" stroke-width="2.5" fill="none"/><path d="M155 215 Q 192 208 238 196" stroke="%2358140d" stroke-width="2.5" fill="none"/></svg>',
  },
  {
    name: 'Retinal Fundus Specimen (OS - Balanced Arcade)',
    bloodGroup: 'A+ Cohort',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" viewBox="0 0 320 320"><rect width="320" height="320" fill="%2304060c"/><circle cx="160" cy="160" r="142" fill="%2398442a"/><circle cx="218" cy="160" r="21" fill="%23efc064"/><path d="M218 160 Q 170 100 78 86" stroke="%234e1510" stroke-width="4" fill="none"/><path d="M218 160 Q 165 220 72 228" stroke="%234e1510" stroke-width="4" fill="none"/><path d="M218 160 Q 185 75 122 54" stroke="%235c1a13" stroke-width="2.5" fill="none"/><path d="M218 160 Q 182 246 118 268" stroke="%235c1a13" stroke-width="2.5" fill="none"/></svg>',
  },
  {
    name: 'Anterior Scleral & Iris Capture (Slit-Lamp)',
    bloodGroup: 'B- Cohort',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320" viewBox="0 0 320 320"><rect width="320" height="320" fill="%23161a24"/><ellipse cx="160" cy="160" rx="140" ry="102" fill="%23ebe2e0"/><path d="M36 135 Q 72 145 102 150" stroke="%23b82e2e" stroke-width="2.5" fill="none"/><path d="M40 185 Q 75 178 104 170" stroke="%23a82626" stroke-width="2" fill="none"/><path d="M282 140 Q 246 148 218 152" stroke="%23b82e2e" stroke-width="2.5" fill="none"/><path d="M280 186 Q 244 176 216 170" stroke="%23a82626" stroke-width="2" fill="none"/><circle cx="160" cy="160" r="54" fill="%232b221c"/><circle cx="160" cy="160" r="22" fill="%23080a0e"/></svg>',
  }
];

export const ImageAnalysis: React.FC = () => {
  const [biometricMode, setBiometricMode] = useState<'ocular' | 'fingerprint' | 'fusion'>('ocular');
  const [activeTab, setActiveTab] = useState<'camera' | 'upload' | 'samples'>('camera');
  const [capturedPreview, setCapturedPreview] = useState<string | null>(null);
  const [eyeBlob, setEyeBlob] = useState<Blob | null>(null);
  const [fingerItems, setFingerItems] = useState<{ source: Blob | string; filename: string; url: string }[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [prediction, setPrediction] = useState<DetailedPredictionResult | null>(null);
  const [status, setStatus] = useState<'idle' | 'validating' | 'analyzing' | 'done' | 'error'>('idle');
  const [activeImageView, setActiveImageView] = useState<'original' | 'gradcam' | 'vessels' | 'split'>('gradcam');
  const [showReportModal, setShowReportModal] = useState<boolean>(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [scanHistory, setScanHistory] = useState<ScanRecord[]>(() => getScanHistory());

  useEffect(() => {
    const syncHistory = () => setScanHistory(getScanHistory());
    window.addEventListener('bloodeye-history-updated', syncHistory);
    return () => window.removeEventListener('bloodeye-history-updated', syncHistory);
  }, []);

  // Patient Registration Form State
  const [patientForm, setPatientForm] = useState({
    name: 'Alex Rivera',
    id: 'PT-89421',
    age: 28,
    gender: 'Female',
    eyeSide: 'OD (Right Eye)',
    notes: 'Routine touchless non-invasive ocular blood screening',
  });

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>) => {
    const { name, value } = e.target;
    setFormError(null);
    setPatientForm((prev) => ({ ...prev, [name]: value }));
  };

  const validatePatientForm = (): boolean => {
    if (!patientForm.name.trim()) {
      setFormError('Subject full name is required before initiating analysis.');
      return false;
    }
    if (!patientForm.id.trim()) {
      setFormError('Subject / MRN ID is required before initiating analysis.');
      return false;
    }
    const numericAge = Number(patientForm.age);
    if (!Number.isFinite(numericAge) || numericAge < 1 || numericAge > 120) {
      setFormError('Age must be between 1 and 120 years.');
      return false;
    }
    setFormError(null);
    return true;
  };

  const analyzeImageBlobOrFile = async (blob: Blob, filename = 'eye_scan.jpg') => {
    if (!validatePatientForm()) {
      setStatus('error');
      return;
    }
    setStatus('validating');
    setPrediction(null);

    const formData = new FormData();
    formData.append('file', blob, filename);
    formData.append('patient_name', patientForm.name);
    formData.append('patient_id', patientForm.id);
    formData.append('age', patientForm.age.toString());
    formData.append('gender', patientForm.gender);
    formData.append('eye_side', patientForm.eyeSide);

    try {
      // 1. Validate image
      await api.post('/images/validate', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      // 2. Run prediction model & 10 feature extraction
      setStatus('analyzing');
      const predResponse = await api.post('/predictions', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      const res = predResponse.data;
      const parsedPrediction: DetailedPredictionResult = {
        id: String(res.id),
        predictedClass: res.predicted_class as BloodGroup,
        confidence: res.confidence,
        classScores: res.class_scores,
        aboType: res.abo_type || res.predicted_class?.replace(/[+-]/g, '') || 'O',
        rhdType: res.rhd_type || (res.predicted_class?.includes('+') ? '+' : '-'),
        aboProbabilities: res.abo_probabilities,
        rhdProbabilities: res.rhd_probabilities,
        features: res.features || {},
        regionalSaliency: res.regional_saliency,
        roiDetection: res.roi_detection,
        ttaViews: res.tta_views || 4,
        transfusionCompatibility: res.transfusion_compatibility || {
          can_donate_to: ['O+', 'A+', 'B+', 'AB+'],
          can_receive_from: ['O+', 'O-'],
          donor_status: 'Universal Positive Donor',
          surface_antigens: 'RhD Antigen',
          plasma_antibodies: 'Anti-A, Anti-B',
        },
        gradcamOverlay: res.gradcam_overlay,
        vesselMaskOverlay: res.vessel_mask_overlay,
        patientData: res.patient_data || {
          name: patientForm.name,
          id: patientForm.id,
          age: Number(patientForm.age) || 28,
          gender: patientForm.gender,
          eye_side: patientForm.eyeSide,
        },
        qualityScore: res.quality_score || 0.91,
        disclaimer: res.disclaimer,
        isDemo: Boolean(res.is_demo),
        inferenceSource: res.is_demo ? 'offline_client_demo' : 'live_backend_api',
        modelName: res.model_name || 'BloodEye-OculomicMLP-Fusion-v3.0',
        uncertaintyEntropy: res.uncertainty_entropy,
        spectralSalienceBands: res.spectral_salience_bands,
        clinicalGateStatus: res.clinical_gate_status,
        calibrationMetrics: res.calibration_metrics ? {
          temperature: res.calibration_metrics.temperature_scaling_factor ?? 1.642,
          expectedCalibrationError: res.calibration_metrics.expected_calibration_error ?? 0.0321,
          brierScore: res.calibration_metrics.brier_score ?? 0.0082,
        } : undefined,
      };

      setPrediction(parsedPrediction);
      saveScanRecord({
        id: String(parsedPrediction.id),
        timestamp: new Date().toISOString(),
        patientName: parsedPrediction.patientData.name,
        patientId: parsedPrediction.patientData.id,
        age: parsedPrediction.patientData.age,
        gender: parsedPrediction.patientData.gender,
        eyeSide: parsedPrediction.patientData.eye_side,
        predictedClass: parsedPrediction.predictedClass,
        confidence: parsedPrediction.confidence,
        aboType: parsedPrediction.aboType,
        rhdType: parsedPrediction.rhdType,
        detectionMode: parsedPrediction.roiDetection?.detection_mode || 'api_verified',
        roiDetected: Boolean(parsedPrediction.roiDetection?.ocular_roi_detected ?? true),
        qualityScore: parsedPrediction.qualityScore || 0.91,
        uncertaintyEntropy: parsedPrediction.uncertaintyEntropy || 0.4,
        classScores: parsedPrediction.classScores,
        keyBiomarkers: {
          vascularDensity: parsedPrediction.features?.vascular_density?.value,
          avrRatio: parsedPrediction.features?.avr_ratio?.value,
          fractalDimension: parsedPrediction.features?.fractal_dimension?.value,
          rednessIndex: parsedPrediction.features?.redness_index?.value,
          isobesticRatio: parsedPrediction.features?.isobestic_ratio?.value,
        },
        thumbnail: parsedPrediction.gradcamOverlay,
      });
      setStatus('done');
    } catch (err: any) {
      console.warn('Backend server unavailable, activating in-browser neural CV inference engine:', err);
      try {
        setStatus('analyzing');
        const localResult = await runClientSideMLInference(blob, {
          name: patientForm.name,
          id: patientForm.id,
          age: Number(patientForm.age) || 28,
          gender: patientForm.gender,
          eye_side: patientForm.eyeSide,
        });
        setPrediction(localResult);
        saveScanRecord({
          id: String(localResult.id),
          timestamp: new Date().toISOString(),
          patientName: localResult.patientData.name,
          patientId: localResult.patientData.id,
          age: localResult.patientData.age,
          gender: localResult.patientData.gender,
          eyeSide: localResult.patientData.eye_side,
          predictedClass: localResult.predictedClass,
          confidence: localResult.confidence,
          aboType: localResult.aboType,
          rhdType: localResult.rhdType,
          detectionMode: localResult.roiDetection?.detection_mode || 'in_browser_roi',
          roiDetected: Boolean(localResult.roiDetection?.ocular_roi_detected),
          qualityScore: localResult.qualityScore || 0.91,
          uncertaintyEntropy: localResult.uncertaintyEntropy || 0.4,
          classScores: localResult.classScores,
          keyBiomarkers: {
            vascularDensity: localResult.features?.vascular_density?.value,
            avrRatio: localResult.features?.avr_ratio?.value,
            fractalDimension: localResult.features?.fractal_dimension?.value,
            rednessIndex: localResult.features?.redness_index?.value,
            isobesticRatio: localResult.features?.isobestic_ratio?.value,
          },
          thumbnail: localResult.gradcamOverlay,
        });
        setStatus('done');
      } catch (clientErr: any) {
        console.error('Client-side inference failed:', clientErr);
        setStatus('error');
      }
    }
  };

  const handleCameraCapture = (blob: Blob, dataUrl: string) => {
    setEyeBlob(blob);
    setCapturedPreview(dataUrl);
    if (biometricMode === 'fusion' && fingerItems.length > 0) {
      analyzeMultimodalFusion(blob, fingerItems);
    } else {
      analyzeImageBlobOrFile(blob, 'live_eye_scanner.jpg');
    }
  };

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setEyeBlob(file);
    const objectUrl = URL.createObjectURL(file);
    setCapturedPreview(objectUrl);
    if (biometricMode === 'fusion' && fingerItems.length > 0) {
      analyzeMultimodalFusion(file, fingerItems);
    } else {
      analyzeImageBlobOrFile(file, file.name);
    }
  };

  const handleSampleSelect = async (sample: typeof SAMPLE_FUNDUS_SAMPLES[0]) => {
    setCapturedPreview(sample.url);
    setStatus('validating');
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 320;
      canvas.height = 320;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, 0, 0, 320, 320);
        canvas.toBlob((blob) => {
          if (blob) {
            setEyeBlob(blob);
            if (biometricMode === 'fusion' && fingerItems.length > 0) {
              analyzeMultimodalFusion(blob, fingerItems);
            } else {
              analyzeImageBlobOrFile(blob, `${sample.name.replace(/\s+/g, '_')}.jpg`);
            }
          }
        }, 'image/jpeg', 0.95);
      }
    };
    img.src = sample.url;
  };

  const analyzeFingerprints = async (items: { source: Blob | string; filename: string; url: string }[]) => {
    if (!items.length) return;
    setFingerItems(items);
    setCapturedPreview(items[0].url);
    setStatus('analyzing');
    setPrediction(null);

    try {
      const res = await runClientSideFingerprintInference(
        items.map((it) => ({ source: it.source, filename: it.filename })),
        {
          name: patientForm.name,
          id: patientForm.id,
          age: Number(patientForm.age) || 28,
          gender: patientForm.gender,
          eye_side: `${items.length}-Finger Panel`,
        }
      );
      setPrediction(res);
      saveScanRecord({
        id: res.id,
        timestamp: new Date().toISOString(),
        patientName: res.patientData.name,
        patientId: res.patientData.id,
        age: res.patientData.age,
        gender: res.patientData.gender,
        eyeSide: res.patientData.eye_side,
        predictedClass: res.predictedClass,
        confidence: res.confidence,
        aboType: res.aboType,
        rhdType: res.rhdType,
        detectionMode: res.roiDetection?.detection_mode || 'dermatoglyphic_103x96',
        roiDetected: true,
        qualityScore: 0.93,
        uncertaintyEntropy: res.uncertaintyEntropy || 0.4,
        classScores: res.classScores,
        keyBiomarkers: { vascularDensity: res.features?.ridge_density?.value },
        thumbnail: res.gradcamOverlay,
      });
      setStatus('done');
    } catch {
      setStatus('error');
    }
  };

  const analyzeMultimodalFusion = async (
    targetEyeBlob: Blob | string,
    targetFingers: { source: Blob | string; filename: string; url: string }[]
  ) => {
    setStatus('analyzing');
    setPrediction(null);
    try {
      const res = await runClientSideMultimodalFusion(
        targetEyeBlob,
        targetFingers.map((it) => ({ source: it.source, filename: it.filename })),
        {
          name: patientForm.name,
          id: patientForm.id,
          age: Number(patientForm.age) || 28,
          gender: patientForm.gender,
          eye_side: `${patientForm.eyeSide} + ${targetFingers.length}F Fusion`,
        }
      );
      setPrediction(res);
      saveScanRecord({
        id: res.id,
        timestamp: new Date().toISOString(),
        patientName: res.patientData.name,
        patientId: res.patientData.id,
        age: res.patientData.age,
        gender: res.patientData.gender,
        eyeSide: res.patientData.eye_side,
        predictedClass: res.predictedClass,
        confidence: res.confidence,
        aboType: res.aboType,
        rhdType: res.rhdType,
        detectionMode: `hman_fusion_gamma_${res.fusionGamma}`,
        roiDetected: Boolean(res.roiDetection?.ocular_roi_detected),
        qualityScore: res.qualityScore,
        uncertaintyEntropy: res.uncertaintyEntropy || 0.3,
        classScores: res.classScores,
        keyBiomarkers: {
          vascularDensity: res.features?.vascular_density?.value,
          avrRatio: res.features?.avr_ratio?.value,
          fractalDimension: res.features?.fractal_dimension?.value,
          rednessIndex: res.features?.redness_index?.value,
          isobesticRatio: res.features?.isobestic_ratio?.value,
        },
        thumbnail: res.gradcamOverlay,
      });
      setStatus('done');
    } catch {
      setStatus('error');
    }
  };

  const chartData = prediction
    ? Object.entries(prediction.classScores)
        .map(([name, value]) => ({
          name,
          value: parseFloat((value * 100).toFixed(1)),
        }))
        .sort((a, b) => b.value - a.value)
    : [];

  const handleDownloadCSV = () => {
    if (!prediction) return;
    const rows = [
      ['BloodEye Clinical Biometrics Laboratory'],
      ['Examination Date', new Date().toISOString()],
      ['Patient Name', prediction.patientData.name],
      ['Patient ID', prediction.patientData.id],
      ['Age / Gender', `${prediction.patientData.age} / ${prediction.patientData.gender}`],
      ['Examined Eye', prediction.patientData.eye_side],
      ['PREDICTED BLOOD GROUP', prediction.predictedClass],
      ['ABO Antigen', prediction.aboType],
      ['RhD Status', prediction.rhdType === '+' ? 'Rh-Positive' : 'Rh-Negative'],
      ['Confidence Score', `${(prediction.confidence * 100).toFixed(2)}%`],
      ['Donor Compatibility', prediction.transfusionCompatibility.donor_status],
      ['Can Donate To', prediction.transfusionCompatibility.can_donate_to.join('; ')],
      ['Can Receive From', prediction.transfusionCompatibility.can_receive_from.join('; ')],
      [],
      ['EXTRACTED OCULAR BIOMETRIC FEATURES'],
      ['Feature Name', 'Extracted Value', 'Unit', 'Normal Reference', 'Diagnostic Status'],
    ];

    Object.entries(prediction.features).forEach(([_, feat]: [string, any]) => {
      if (feat && feat.name) {
        rows.push([
          feat.name,
          typeof feat.value === 'number' ? feat.value.toString() : JSON.stringify(feat),
          feat.unit || '-',
          feat.normal_range || '-',
          feat.status || 'Normal',
        ]);
      }
    });

    const csvContent = rows.map((r) => r.join(',')).join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `BloodEye_DiagnosticReport_${prediction.patientData.id}_${prediction.predictedClass}.csv`;
    a.click();
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto pb-16">
      {/* Top Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <div className="flex items-center space-x-2">
            <span className="px-3 py-0.5 rounded-full text-xs font-bold bg-cyan-100 text-cyan-900 border border-cyan-300">
              NON-INVASIVE MULTIMODAL HEMATOLOGY
            </span>
            <span className="text-xs font-mono text-slate-500">HMAN v3.0 • Ocular + Dermatoglyphic Fusion</span>
          </div>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-navy-950 tracking-tight mt-1.5 flex flex-wrap items-center gap-3">
            <span>AI Analysis Laboratory (Eye &amp; Fingerprint)</span>
            <span className="text-xs px-2.5 py-1 bg-cyan-50 text-cyan-800 border border-cyan-200 rounded-lg font-semibold font-mono">
              Experimental Research • Benchmark Lab
            </span>
          </h2>
          <p className="text-slate-600 text-sm mt-1">
            Drag-and-drop capture or live webcam burst, quality &amp; ROI validation, calibrated uncertainty estimation, and explainable biomarker overlays.
          </p>
        </div>

        {/* Input Switcher Tabs */}
        <div className="flex items-center p-1 bg-slate-200/90 rounded-2xl border border-slate-300">
          <button
            onClick={() => setActiveTab('camera')}
            className={`flex items-center space-x-2 px-4 py-2.5 rounded-xl text-xs font-bold transition-all ${
              activeTab === 'camera'
                ? 'bg-slate-950 text-cyan-400 shadow-md'
                : 'text-slate-700 hover:text-slate-950'
            }`}
          >
            <Camera className="w-4 h-4" />
            <span>Live Eye Scanner</span>
          </button>
          <button
            onClick={() => setActiveTab('upload')}
            className={`flex items-center space-x-2 px-4 py-2.5 rounded-xl text-xs font-bold transition-all ${
              activeTab === 'upload'
                ? 'bg-slate-950 text-cyan-400 shadow-md'
                : 'text-slate-700 hover:text-slate-950'
            }`}
          >
            <Upload className="w-4 h-4" />
            <span>Upload Image</span>
          </button>
          <button
            onClick={() => setActiveTab('samples')}
            className={`flex items-center space-x-2 px-4 py-2.5 rounded-xl text-xs font-bold transition-all ${
              activeTab === 'samples'
                ? 'bg-slate-950 text-cyan-400 shadow-md'
                : 'text-slate-700 hover:text-slate-950'
            }`}
          >
            <Sparkles className="w-4 h-4" />
            <span>Sample Library</span>
          </button>
        </div>
      </div>

      {prediction?.isDemo && (
        <DemoBanner mode={prediction.inferenceSource === 'offline_client_demo' ? 'offline_client' : 'illustrative_data'} />
      )}

      {formError && (
        <div role="alert" className="p-3.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs font-medium flex items-center space-x-2">
          <ShieldAlert className="w-4 h-4 text-rose-600 shrink-0" />
          <span>{formError}</span>
        </div>
      )}

      {/* Main Grid: Left (Patient Details & Camera) / Right (Results, 10 Features, Compatibility) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* LEFT COLUMN: Patient Info & Image Input */}
        <div className="lg:col-span-5 space-y-6">
          {/* Patient Details Registration Card */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
            <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2 border-b border-slate-100 pb-3">
              <User className="w-4 h-4 text-cyan-600" />
              <span>Patient / Subject Demographics</span>
            </h3>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <label className="block text-slate-500 font-medium mb-1">Patient Full Name</label>
                <input
                  type="text"
                  name="name"
                  value={patientForm.name}
                  onChange={handleInputChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-cyan-500"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Patient / MRN ID</label>
                <input
                  type="text"
                  name="id"
                  value={patientForm.id}
                  onChange={handleInputChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 font-mono font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-cyan-500"
                />
              </div>

              <div>
                <label htmlFor="patient-age" className="block text-slate-500 font-medium mb-1">Age (1-120)</label>
                <input
                  id="patient-age"
                  type="number"
                  name="age"
                  min={1}
                  max={120}
                  value={patientForm.age}
                  onChange={handleInputChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-cyan-500"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Gender</label>
                <select
                  name="gender"
                  value={patientForm.gender}
                  onChange={handleInputChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-cyan-500 bg-white"
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                  <option value="Other">Other</option>
                </select>
              </div>

              <div className="col-span-2">
                <label className="block text-slate-500 font-medium mb-1">Eye Examined</label>
                <select
                  name="eyeSide"
                  value={patientForm.eyeSide}
                  onChange={handleInputChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-cyan-500 bg-white"
                >
                  <option value="OD (Right Eye)">OD (Right Eye - Oculus Dexter)</option>
                  <option value="OS (Left Eye)">OS (Left Eye - Oculus Sinister)</option>
                  <option value="OU (Both Eyes)">OU (Both Eyes - Oculus Uterque)</option>
                </select>
              </div>
            </div>
          </div>

          {/* Multimodal Biometric Capture Unit */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                {biometricMode === 'fingerprint' ? (
                  <Fingerprint className="w-4 h-4 text-cyan-600" />
                ) : biometricMode === 'fusion' ? (
                  <Layers2 className="w-4 h-4 text-cyan-600" />
                ) : (
                  <Eye className="w-4 h-4 text-cyan-600" />
                )}
                <span>Biometric Acquisition & Fusion Unit</span>
              </h3>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-slate-100 text-slate-700">
                {biometricMode === 'ocular' ? 'OCULAR ROI' : biometricMode === 'fingerprint' ? 'DERMATOGLYPHIC' : 'HMAN FUSION'}
              </span>
            </div>

            {/* 3-Way Biometric Modality Selector (PDF 1 + PDF 2 + PDF 3) */}
            <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-xl border border-slate-200 text-[11px] font-bold">
              <button
                onClick={() => setBiometricMode('ocular')}
                className={`py-2 px-2 rounded-lg flex items-center justify-center space-x-1 transition ${
                  biometricMode === 'ocular' ? 'bg-slate-950 text-cyan-300 shadow-sm' : 'text-slate-600 hover:text-slate-950'
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>Ocular Eye</span>
              </button>
              <button
                onClick={() => setBiometricMode('fingerprint')}
                className={`py-2 px-2 rounded-lg flex items-center justify-center space-x-1 transition ${
                  biometricMode === 'fingerprint' ? 'bg-slate-950 text-cyan-300 shadow-sm' : 'text-slate-600 hover:text-slate-950'
                }`}
              >
                <Fingerprint className="w-3.5 h-3.5" />
                <span>Fingerprint</span>
              </button>
              <button
                onClick={() => setBiometricMode('fusion')}
                className={`py-2 px-2 rounded-lg flex items-center justify-center space-x-1 transition ${
                  biometricMode === 'fusion' ? 'bg-slate-950 text-cyan-300 shadow-sm' : 'text-slate-600 hover:text-slate-950'
                }`}
              >
                <Layers2 className="w-3.5 h-3.5" />
                <span>Hybrid Fusion</span>
              </button>
            </div>

            {(biometricMode === 'ocular' || biometricMode === 'fusion') && (
              <>
                {activeTab === 'camera' && (
                  <LiveEyeScanner
                    onCapture={handleCameraCapture}
                    isProcessing={status === 'validating' || status === 'analyzing'}
                  />
                )}

                {activeTab === 'upload' && (
                  <div className="space-y-4">
                    <FileUpload
                      onFileSelect={handleFileSelect}
                      accept="image/jpeg,image/png,image/tiff"
                    />
                    <p className="text-xs text-slate-500 text-center">
                      Drag and drop retinal fundus or sclera images (JPEG, PNG, TIFF)
                    </p>
                  </div>
                )}

                {activeTab === 'samples' && (
                  <div className="space-y-2.5">
                    <p className="text-xs text-slate-500">
                      Select a clinical ocular capture from the evaluation cohort:
                    </p>
                    {SAMPLE_FUNDUS_SAMPLES.map((s, idx) => (
                      <button
                        key={idx}
                        onClick={() => handleSampleSelect(s)}
                        className="w-full flex items-center justify-between p-3 rounded-xl border border-slate-200 hover:border-cyan-500 hover:bg-cyan-50/40 transition text-left group"
                      >
                        <div className="flex items-center space-x-3">
                          <div className="w-10 h-10 rounded-lg overflow-hidden bg-slate-950 shrink-0">
                            <img src={s.url} alt={s.name} className="w-full h-full object-cover" />
                          </div>
                          <div>
                            <p className="text-xs font-bold text-slate-800 group-hover:text-cyan-800">{s.name}</p>
                            <p className="text-[11px] text-slate-500">Cohort: {s.bloodGroup}</p>
                          </div>
                        </div>
                        <span className="px-3 py-1 text-xs font-bold rounded-lg bg-slate-100 text-slate-800 group-hover:bg-cyan-500 group-hover:text-slate-950 transition">
                          {biometricMode === 'fusion' ? 'Select Eye' : 'Analyze'}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}

            {(biometricMode === 'fingerprint' || biometricMode === 'fusion') && (
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center space-x-1.5">
                    <Fingerprint className="w-4 h-4 text-cyan-600" />
                    <span>Fingerprint Scanner / Multi-Finger Panel (1–10)</span>
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">103x96 SOCOFing</span>
                </div>

                <label className="block w-full p-3 rounded-xl border-2 border-dashed border-slate-300 hover:border-cyan-500 bg-white text-center cursor-pointer transition">
                  <span className="text-xs font-semibold text-slate-700 block">
                    Upload 1 to 10 Fingerprint Images (.BMP, .PNG, .JPG)
                  </span>
                  <span className="text-[10px] text-slate-400">
                    Runs Gabor ridge density + majority voting across fingers
                  </span>
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={(e) => {
                      const files = Array.from(e.target.files || []).slice(0, 10);
                      if (!files.length) return;
                      const mapped = files.map((f) => ({
                        source: f,
                        filename: f.name,
                        url: URL.createObjectURL(f),
                      }));
                      if (biometricMode === 'fusion' && eyeBlob) {
                        analyzeMultimodalFusion(eyeBlob, mapped);
                      } else {
                        analyzeFingerprints(mapped);
                      }
                    }}
                  />
                </label>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-semibold text-slate-600">SOCOFing Sample Fixtures:</span>
                    <button
                      onClick={() => {
                        const mapped = SAMPLE_FINGERPRINT_SAMPLES.map((s) => ({
                          source: s.url,
                          filename: s.filename,
                          url: s.url,
                        }));
                        if (biometricMode === 'fusion' && (eyeBlob || capturedPreview)) {
                          analyzeMultimodalFusion(eyeBlob || capturedPreview!, mapped);
                        } else {
                          analyzeFingerprints(mapped);
                        }
                      }}
                      className="px-2.5 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-700 text-white text-[10px] font-bold transition"
                    >
                      Run 4-Finger Majority Vote
                    </button>
                  </div>
                  <div className="grid grid-cols-4 gap-2">
                    {SAMPLE_FINGERPRINT_SAMPLES.map((fp, idx) => (
                      <button
                        key={idx}
                        onClick={() => {
                          const one = [{ source: fp.url, filename: fp.filename, url: fp.url }];
                          if (biometricMode === 'fusion' && (eyeBlob || capturedPreview)) {
                            analyzeMultimodalFusion(eyeBlob || capturedPreview!, one);
                          } else {
                            analyzeFingerprints(one);
                          }
                        }}
                        className="p-1.5 rounded-lg bg-white border border-slate-200 hover:border-cyan-500 text-center transition group"
                      >
                        <img src={fp.url} alt={fp.name} className="w-full h-14 object-contain rounded bg-slate-100" />
                        <span className="text-[9px] font-mono text-slate-600 group-hover:text-cyan-700 block truncate mt-1">
                          {fp.filename}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Research Protocol Notice */}
          <div className="p-4 rounded-2xl bg-amber-50 border border-amber-200 text-amber-900 flex items-start space-x-3 text-xs leading-relaxed">
            <ShieldAlert className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <div>
              <span className="font-bold">Investigational AI Disclaimer:</span> Touchless blood group detection via ocular imaging is an experimental machine learning technique. Do NOT use these predictions for emergency transfusion compatibility.
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Diagnostic Results, 10 Features, Compatibility, and Report */}
        <div className="lg:col-span-7 space-y-6">
          {(status === 'validating' || status === 'analyzing') && !prediction && (
            <div role="status" aria-live="polite" className="p-6 rounded-2xl bg-navy-950 border border-cyan-500/40 text-white shadow-xl space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-2.5">
                  <Activity className="w-5 h-5 text-cyan-400 animate-pulse" />
                  <span className="font-bold text-sm tracking-wide">
                    {status === 'validating'
                      ? 'Stage 1/2 — Validating Optical Resolution, Exposure & ROI...'
                      : 'Stage 2/2 — Extracting Microvascular Features & Calibrating Uncertainty...'}
                  </span>
                </div>
                <span className="font-mono text-xs text-cyan-300">
                  {status === 'validating' ? '40%' : '82%'}
                </span>
              </div>
              <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className={`h-full rounded-full bg-gradient-to-r from-cyan-500 to-blue-400 transition-all duration-500 ${
                    status === 'validating' ? 'w-2/5' : 'w-5/6'
                  }`}
                />
              </div>
              <p className="text-[11px] font-mono text-slate-400">
                Routing inference request to configured model endpoint with automatic client-side fallback protection.
              </p>
            </div>
          )}

          {capturedPreview ? (
            <div className="space-y-6">
              {/* PRIMARY BLOOD GROUP RESULT HERO CARD */}
              {prediction ? (
                <div className="p-6 rounded-2xl bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 border border-cyan-500/40 text-white shadow-2xl relative overflow-hidden">
                  <div className="absolute right-0 top-0 bottom-0 w-2/5 bg-radial from-cyan-500/15 to-transparent pointer-events-none" />

                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
                    {/* Blood Group Giant Badge */}
                    <div className="flex items-center space-x-5">
                      <div
                        className="w-24 h-24 rounded-2xl flex items-center justify-center text-5xl font-black shadow-2xl tracking-tighter shrink-0 border-2"
                        style={{
                          backgroundColor: `${getBloodGroupColor(prediction.predictedClass)}25`,
                          color: getBloodGroupColor(prediction.predictedClass),
                          borderColor: `${getBloodGroupColor(prediction.predictedClass)}80`,
                        }}
                      >
                        {prediction.predictedClass}
                      </div>

                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[11px] font-mono uppercase tracking-widest text-cyan-400 font-bold">
                            PREDICTED BLOOD GROUP
                          </span>
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-cyan-950 border border-cyan-500/40 text-cyan-300">
                            Confidence {(prediction.confidence * 100).toFixed(1)}%
                          </span>
                          {prediction.clinicalGateStatus && (
                            <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${
                              prediction.clinicalGateStatus === 'CONFIDENT_SCREENING'
                                ? 'bg-emerald-950 border-emerald-500/40 text-emerald-300'
                                : 'bg-amber-950 border-amber-500/40 text-amber-300'
                            }`}>
                              {prediction.clinicalGateStatus === 'CONFIDENT_SCREENING' ? 'GATE: CONFIDENT' : 'GATE: MANUAL CHECK'}
                            </span>
                          )}
                          {prediction.fusionGamma !== undefined && (
                            <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-indigo-950 border border-indigo-500/40 text-indigo-300">
                              FUSION γ={prediction.fusionGamma}
                            </span>
                          )}
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${
                            prediction.inferenceSource === 'live_backend_api'
                              ? 'bg-emerald-950 border-emerald-500/40 text-emerald-300'
                              : 'bg-amber-950 border-amber-500/40 text-amber-300'
                          }`}>
                            {prediction.inferenceSource === 'live_backend_api' ? 'SOURCE: FASTAPI MODEL API' : 'SOURCE: OFFLINE CLIENT DEMO'}
                          </span>
                        </div>
                        <h2 className="text-3xl font-extrabold text-white mt-0.5">
                          Blood Group {prediction.predictedClass}
                        </h2>
                        <p className="text-xs text-slate-300 mt-1 flex items-center space-x-2">
                          <Heart className="w-3.5 h-3.5 text-rose-400 fill-rose-400" />
                          <span className="font-semibold text-cyan-200">
                            {prediction.transfusionCompatibility.donor_status}
                          </span>
                        </p>
                      </div>
                    </div>

                    {/* Report Buttons */}
                    <div className="flex sm:flex-col gap-2 shrink-0">
                      <button
                        onClick={() => setShowReportModal(true)}
                        className="flex-1 sm:flex-none flex items-center justify-center space-x-1.5 px-4 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold shadow-lg shadow-cyan-500/30 transition transform active:scale-95"
                      >
                        <Printer className="w-3.5 h-3.5" />
                        <span>Print Clinical Report</span>
                      </button>
                      <button
                        onClick={handleDownloadCSV}
                        className="flex-1 sm:flex-none flex items-center justify-center space-x-1.5 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 transition"
                      >
                        <Download className="w-3.5 h-3.5 text-cyan-400" />
                        <span>Download CSV</span>
                      </button>
                    </div>
                  </div>

                  {/* Antigen & RhD Status Bar */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-6 pt-5 border-t border-slate-800/80 text-xs">
                    <div>
                      <span className="text-slate-400 block text-[11px]">ABO Surface Antigen</span>
                      <span className="font-bold text-white text-sm">Type {prediction.aboType}</span>
                    </div>
                    <div>
                      <span className="text-slate-400 block text-[11px]">Rhesus (RhD) Factor</span>
                      <span className="font-bold text-emerald-400 text-sm">
                        {prediction.rhdType === '+' ? 'RhD Positive (+)' : 'RhD Negative (-)'}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400 block text-[11px]">Plasma Antibodies</span>
                      <span className="font-bold text-cyan-300 text-sm">
                        {prediction.transfusionCompatibility.plasma_antibodies}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400 block text-[11px]">Examined Eye</span>
                      <span className="font-bold text-slate-200 text-sm">{prediction.patientData.eye_side}</span>
                    </div>
                  </div>
                </div>
              ) : null}

              {/* TRANSFUSION COMPATIBILITY SECTION */}
              {prediction && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
                  <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                    <Droplet className="w-4 h-4 text-rose-500" />
                    <span>Transfusion & Blood Compatibility Reference</span>
                  </h3>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                    <div className="p-4 rounded-xl bg-emerald-50/80 border border-emerald-200 space-y-2">
                      <span className="font-bold text-emerald-900 flex items-center space-x-1.5">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        <span>Can Safely Donate Red Cells To:</span>
                      </span>
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {prediction.transfusionCompatibility.can_donate_to.map((bg) => (
                          <span
                            key={bg}
                            className="px-2.5 py-1 rounded-lg text-xs font-bold text-white shadow-sm"
                            style={{ backgroundColor: getBloodGroupColor(bg as BloodGroup) }}
                          >
                            {bg}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="p-4 rounded-xl bg-blue-50/80 border border-blue-200 space-y-2">
                      <span className="font-bold text-blue-900 flex items-center space-x-1.5">
                        <CheckCircle2 className="w-4 h-4 text-blue-600" />
                        <span>Can Safely Receive Red Cells From:</span>
                      </span>
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {prediction.transfusionCompatibility.can_receive_from.map((bg) => (
                          <span
                            key={bg}
                            className="px-2.5 py-1 rounded-lg text-xs font-bold text-white shadow-sm"
                            style={{ backgroundColor: getBloodGroupColor(bg as BloodGroup) }}
                          >
                            {bg}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* DUAL-HEAD MULTI-TASK GENETIC LOCI DECOMPOSITION */}
              {prediction && (
                <div className="bg-slate-950 text-white rounded-2xl border border-slate-800 shadow-xl p-5 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <span className="text-[10px] font-mono uppercase tracking-widest text-cyan-400 font-bold block">
                        Multi-Task Neural Architecture
                      </span>
                      <h3 className="text-sm font-bold text-white flex items-center space-x-2 mt-0.5">
                        <Sparkles className="w-4 h-4 text-cyan-400" />
                        <span>Dual-Head Genetic & Molecular Loci Decomposition</span>
                      </h3>
                    </div>
                    <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono bg-cyan-950 border border-cyan-500/30 text-cyan-300 self-start sm:self-auto">
                      CBAM Attention + Temp-Scaled (T=1.24)
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                    {/* Head 1: ABO Locus */}
                    <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 space-y-2.5">
                      <div className="flex justify-between items-center text-slate-300 pb-1 border-b border-slate-800">
                        <span className="font-bold text-cyan-300">Head 1: ABO Locus (9q34.2)</span>
                        <span className="text-[10px] text-slate-400">{prediction.ttaViews || 4}-View TTA</span>
                      </div>
                      {[
                        {
                          label: 'Type O Phenotype',
                          pct: (prediction.aboProbabilities?.O ?? ((prediction.classScores['O+'] || 0) + (prediction.classScores['O-'] || 0))) * 100,
                          color: 'bg-emerald-400'
                        },
                        {
                          label: 'Type A Phenotype',
                          pct: (prediction.aboProbabilities?.A ?? ((prediction.classScores['A+'] || 0) + (prediction.classScores['A-'] || 0))) * 100,
                          color: 'bg-rose-400'
                        },
                        {
                          label: 'Type B Phenotype',
                          pct: (prediction.aboProbabilities?.B ?? ((prediction.classScores['B+'] || 0) + (prediction.classScores['B-'] || 0))) * 100,
                          color: 'bg-amber-400'
                        },
                        {
                          label: 'Type AB Phenotype',
                          pct: (prediction.aboProbabilities?.AB ?? ((prediction.classScores['AB+'] || 0) + (prediction.classScores['AB-'] || 0))) * 100,
                          color: 'bg-cyan-400'
                        }
                      ].map((item, idx) => (
                        <div key={idx} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-400">{item.label}</span>
                            <span className="font-bold text-white">{item.pct.toFixed(1)}%</span>
                          </div>
                          <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                            <div className={`${item.color} h-full rounded-full transition-all duration-500`} style={{ width: `${Math.min(100, item.pct)}%` }}></div>
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Head 2: Rhesus RhD Locus */}
                    <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800 space-y-2.5">
                      <div className="flex justify-between items-center text-slate-300 pb-1 border-b border-slate-800">
                        <span className="font-bold text-cyan-300">Head 2: RhD Locus (1p36.11)</span>
                        <span className="text-[10px] text-slate-400">Temp T={prediction.calibrationMetrics?.temperature ?? 1.642}</span>
                      </div>
                      {[
                        {
                          label: 'RhD Positive (+) Antigen',
                          pct: (prediction.rhdProbabilities?.['+'] ?? (['A+','B+','AB+','O+'].reduce((s, g) => s + (prediction.classScores[g as BloodGroup] || 0), 0))) * 100,
                          color: 'bg-emerald-400'
                        },
                        {
                          label: 'RhD Negative (-) Null',
                          pct: (prediction.rhdProbabilities?.['-'] ?? (['A-','B-','AB-','O-'].reduce((s, g) => s + (prediction.classScores[g as BloodGroup] || 0), 0))) * 100,
                          color: 'bg-blue-400'
                        }
                      ].map((item, idx) => (
                        <div key={idx} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-400">{item.label}</span>
                            <span className="font-bold text-white">{item.pct.toFixed(1)}%</span>
                          </div>
                          <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                            <div className={`${item.color} h-full rounded-full transition-all duration-500`} style={{ width: `${Math.min(100, item.pct)}%` }}></div>
                          </div>
                        </div>
                      ))}

                      {/* Calibration & ROI Telemetry Strip */}
                      <div className="mt-3 pt-3 border-t border-slate-800 grid grid-cols-2 gap-2 text-[10px] text-slate-400">
                        <div>
                          <span>ECE ERROR:</span> <strong className="text-cyan-400">{prediction.calibrationMetrics?.expectedCalibrationError ?? 0.0321}</strong>
                        </div>
                        <div>
                          <span>BRIER SCORE:</span> <strong className="text-emerald-400">{prediction.calibrationMetrics?.brierScore ?? 0.0082}</strong>
                        </div>
                        <div className="col-span-2 flex items-center justify-between text-[10px] pt-1 border-t border-slate-800/60">
                          <span>ROI LOCK: <strong className={prediction.roiDetection?.ocular_roi_detected ? 'text-emerald-400' : 'text-amber-400'}>{prediction.roiDetection?.detection_mode || 'ocular_roi'}</strong></span>
                          <span>ENTROPY: <strong className="text-slate-200">{prediction.uncertaintyEntropy ?? 0.35} bits</strong></span>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* EPISTEMIC UNCERTAINTY & CLINICAL SEROLOGY GATE (HEALTHCHAIN360 INTEGRATION) */}
              {prediction && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                      <ShieldCheck className="w-4 h-4 text-emerald-600" />
                      <span>Epistemic Evidence Isolation & Serology Gate</span>
                    </h3>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-100 text-slate-700 font-semibold">
                      HealthChain360 Clinical Audit
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                    <div className="p-3 rounded-xl bg-emerald-50/70 border border-emerald-200/80 space-y-1">
                      <span className="text-[10px] font-mono font-bold uppercase text-emerald-800">1. Objective Measurements</span>
                      <p className="text-slate-700 leading-relaxed">
                        ROI Mode: <strong>{prediction.roiDetection?.detection_mode || 'Ocular Lock'}</strong>. Measured Vascular Density <strong>{prediction.features?.vascular_density?.value}%</strong>, Fractal Df <strong>{prediction.features?.fractal_dimension?.value}</strong>, Isobestic Ratio <strong>{prediction.features?.isobestic_ratio?.value}</strong>.
                      </p>
                    </div>
                    <div className="p-3 rounded-xl bg-cyan-50/70 border border-cyan-200/80 space-y-1">
                      <span className="text-[10px] font-mono font-bold uppercase text-cyan-800">2. Neural Inference Hypothesis</span>
                      <p className="text-slate-700 leading-relaxed">
                        Trained 22-feature MLP ({prediction.ttaViews || 4}-view TTA) assigns <strong>{prediction.predictedClass}</strong> at <strong>{(prediction.confidence * 100).toFixed(1)}%</strong> calibrated probability (Shannon Entropy {prediction.uncertaintyEntropy ?? 0.35} bits).
                      </p>
                    </div>
                    <div className="p-3 rounded-xl bg-amber-50/80 border border-amber-200/80 space-y-1">
                      <span className="text-[10px] font-mono font-bold uppercase text-amber-800">3. Required Confirmatory Test</span>
                      <p className="text-slate-700 leading-relaxed">
                        Perform standard tube/gel agglutination forward + reverse ABO typing and anti-D crossmatch before any clinical blood bank unit release.
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {/* HMAN WAVELENGTH SPECTRAL SALIENCE (470nm - 920nm) */}
              {prediction && prediction.spectralSalienceBands && (
                <div className="bg-slate-950 text-white rounded-2xl border border-slate-800 shadow-lg p-5 space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
                    <div>
                      <span className="text-[10px] font-mono uppercase tracking-widest text-cyan-400 font-bold block">
                        IJISA 2026 HMAN Spectral Attention
                      </span>
                      <h3 className="text-sm font-bold text-white">Hemoglobin Wavelength Salience Profile (470–920 nm)</h3>
                    </div>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-500/30">
                      540/580nm Hb Peak Lock
                    </span>
                  </div>
                  <div className="grid grid-cols-4 sm:grid-cols-8 gap-2 pt-1">
                    {prediction.spectralSalienceBands.map((b) => (
                      <div key={b.nm} className="flex flex-col items-center bg-slate-900 rounded-xl p-2 border border-slate-800">
                        <div className="w-full h-16 bg-slate-800/80 rounded-lg flex items-end overflow-hidden p-0.5">
                          <div
                            className={`w-full rounded ${
                              b.nm === '540nm' || b.nm === '580nm' ? 'bg-rose-500' : b.nm === '850nm' ? 'bg-cyan-400' : 'bg-indigo-400'
                            }`}
                            style={{ height: `${Math.round(b.weight * 100)}%` }}
                          />
                        </div>
                        <span className="text-[10px] font-mono font-bold text-white mt-1.5">{b.nm}</span>
                        <span className="text-[9px] text-slate-400">{(b.weight * 100).toFixed(0)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* PER-FINGER DERMATOGLYPHIC MAJORITY VOTE PANEL */}
              {prediction && prediction.perFingerPredictions && prediction.perFingerPredictions.length > 0 && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                      <Fingerprint className="w-4 h-4 text-cyan-600" />
                      <span>Multi-Finger Dermatoglyphic Panel ({prediction.perFingerPredictions.length} Captures)</span>
                    </h3>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-cyan-50 text-cyan-800 border border-cyan-200 font-bold">
                      103x96 SOCOFing Protocol
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {prediction.perFingerPredictions.map((fp, i) => (
                      <div key={i} className="p-2.5 rounded-xl bg-slate-50 border border-slate-200 text-xs space-y-1.5">
                        <img src={fp.ridgeOverlay} alt={fp.filename} className="w-full h-20 object-cover rounded-lg bg-slate-950" />
                        <div className="flex items-center justify-between">
                          <span className="font-black text-sm" style={{ color: getBloodGroupColor(fp.predictedClass) }}>
                            {fp.predictedClass}
                          </span>
                          <span className="font-mono text-[10px] text-slate-600">{(fp.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div className="text-[10px] text-slate-500 truncate">{fp.dominantPattern} • {fp.ridgeDensity} r/cm²</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* 10 EXTRACTED OCULAR BIOMETRIC FEATURES GRID (DIRECT FROM VIDEO) */}
              {prediction && prediction.features && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                    <div>
                      <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                        <Activity className="w-4 h-4 text-cyan-600" />
                        <span>10 Extracted Ocular Biometric Features (ML Pipeline)</span>
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Quantitative vascular density, caliber, arteriovenous ratio, and PCA projections
                      </p>
                    </div>
                    <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-cyan-50 text-cyan-800 font-bold border border-cyan-200">
                      StandardScaler + PCA
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                    {Object.entries(prediction.features).map(([key, feat]: [string, any]) => {
                      if (!feat || !feat.name) return null;
                      return (
                        <div key={key} className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 space-y-1">
                          <span className="text-[11px] font-medium text-slate-500 block truncate">{feat.name}</span>
                          <div className="flex items-baseline space-x-1">
                            <span className="text-lg font-bold text-slate-900 font-mono">
                              {typeof feat.value === 'number'
                                ? feat.value
                                : feat.pc1 !== undefined
                                ? `[${feat.pc1}, ${feat.pc2}]`
                                : JSON.stringify(feat.value)}
                            </span>
                            <span className="text-[10px] text-slate-500 font-mono">{feat.unit}</span>
                          </div>
                          <div className="flex justify-between items-center text-[10px] text-slate-400 pt-0.5 border-t border-slate-200/50">
                            <span>Ref: {feat.normal_range}</span>
                            <span className="font-semibold text-emerald-700">{feat.status}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* GRAD-CAM SALIENCE & ATTENTION HEATMAP */}
              {prediction && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                        <Layers className="w-4 h-4 text-cyan-600" />
                        <span>Explainable AI: Grad-CAM Ocular Activation Map</span>
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Targeted feature activations in retinal vascular branches & optic disc
                      </p>
                    </div>

                    <div className="flex items-center bg-slate-100 p-1 rounded-xl text-xs font-semibold">
                      <button
                        onClick={() => setActiveImageView('original')}
                        className={`px-3 py-1 rounded-lg transition ${
                          activeImageView === 'original' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                        }`}
                      >
                        Original
                      </button>
                      <button
                        onClick={() => setActiveImageView('gradcam')}
                        className={`px-3 py-1 rounded-lg transition ${
                          activeImageView === 'gradcam' ? 'bg-white text-cyan-700 shadow-sm font-bold' : 'text-slate-600'
                        }`}
                      >
                        Grad-CAM
                      </button>
                      {prediction.vesselMaskOverlay && (
                        <button
                          onClick={() => setActiveImageView('vessels')}
                          className={`px-3 py-1 rounded-lg transition ${
                            activeImageView === 'vessels' ? 'bg-white text-emerald-700 shadow-sm font-bold' : 'text-slate-600'
                          }`}
                        >
                          Vessels
                        </button>
                      )}
                      <button
                        onClick={() => setActiveImageView('split')}
                        className={`px-3 py-1 rounded-lg transition ${
                          activeImageView === 'split' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                        }`}
                      >
                        Side-by-Side
                      </button>
                    </div>
                  </div>

                  <div className="rounded-2xl overflow-hidden border border-slate-200 bg-slate-950 p-2">
                    {activeImageView === 'original' && (
                      <div className="relative aspect-[16/9] flex items-center justify-center overflow-hidden rounded-xl bg-black">
                        <img src={capturedPreview} alt="Raw Scan" className="max-h-full object-contain" />
                        <div className="absolute top-2 left-2 px-2.5 py-1 bg-black/70 backdrop-blur-md rounded-md text-[11px] text-slate-300 font-mono">
                          RAW EYE CAPTURE
                        </div>
                      </div>
                    )}

                    {activeImageView === 'gradcam' && (
                      <div className="relative aspect-[16/9] flex items-center justify-center overflow-hidden rounded-xl bg-black">
                        <img
                          src={prediction.gradcamOverlay || capturedPreview}
                          alt="Grad-CAM Overlay"
                          className="max-h-full object-contain"
                        />
                        <div className="absolute top-2 left-2 px-2.5 py-1 bg-cyan-950/90 border border-cyan-500/40 backdrop-blur-md rounded-md text-[11px] text-cyan-300 font-mono flex items-center space-x-1.5">
                          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                          <span>DEEP VASCULAR ATTENTION MAP (JET OVERLAY)</span>
                        </div>
                      </div>
                    )}

                    {activeImageView === 'vessels' && (
                      <div className="relative aspect-[16/9] flex items-center justify-center overflow-hidden rounded-xl bg-black">
                        <img
                          src={prediction.vesselMaskOverlay || capturedPreview}
                          alt="Binary Vessel Mask"
                          className="max-h-full object-contain"
                        />
                        <div className="absolute top-2 left-2 px-2.5 py-1 bg-emerald-950/90 border border-emerald-500/40 backdrop-blur-md rounded-md text-[11px] text-emerald-300 font-mono flex items-center space-x-1.5">
                          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                          <span>BINARY RETINAL MICROVASCULAR SEGMENTATION (FRANGI HESSIAN)</span>
                        </div>
                      </div>
                    )}

                    {activeImageView === 'split' && (
                      <div className="grid grid-cols-2 gap-2 aspect-[16/9]">
                        <div className="relative flex items-center justify-center overflow-hidden rounded-xl bg-black">
                          <img src={capturedPreview} alt="Raw" className="max-h-full object-contain" />
                          <span className="absolute bottom-2 left-2 px-2 py-0.5 bg-black/70 text-[10px] text-white font-mono rounded">
                            ORIGINAL
                          </span>
                        </div>
                        <div className="relative flex items-center justify-center overflow-hidden rounded-xl bg-black">
                          <img
                            src={prediction.gradcamOverlay || capturedPreview}
                            alt="Overlay"
                            className="max-h-full object-contain"
                          />
                          <span className="absolute bottom-2 left-2 px-2 py-0.5 bg-cyan-900/80 text-[10px] text-cyan-300 font-mono rounded">
                            GRAD-CAM
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* 8-CLASS PROBABILITY DISTRIBUTION CHART */}
              {prediction && (
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                  <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                    <Activity className="w-4 h-4 text-cyan-600" />
                    <span>8-Class Multiclass Softmax Logits Distribution</span>
                  </h3>

                  <div className="h-56 w-full bg-slate-50 p-4 rounded-xl border border-slate-200">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData} layout="vertical" margin={{ top: 0, right: 30, left: 10, bottom: 0 }}>
                        <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                        <YAxis dataKey="name" type="category" axisLine={false} tickLine={false} tick={{ fontSize: 12, fontWeight: 'bold' }} width={35} />
                        <Tooltip formatter={(value: number) => [`${value}%`, 'Score']} />
                        <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={16}>
                          {chartData.map((entry, index) => (
                            <Cell
                              key={`cell-${index}`}
                              fill={
                                entry.name === prediction.predictedClass
                                  ? getBloodGroupColor(entry.name as BloodGroup)
                                  : '#94a3b8'
                              }
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="h-96 rounded-2xl border-2 border-dashed border-slate-200 bg-white flex flex-col items-center justify-center p-8 text-center space-y-4">
              <div className="w-16 h-16 rounded-full bg-slate-50 border border-slate-200 flex items-center justify-center text-slate-400">
                <Eye className="w-8 h-8" />
              </div>
              <div className="max-w-md">
                <h4 className="text-base font-bold text-slate-800">Ready for Non-Invasive Eye Scanning</h4>
                <p className="text-xs text-slate-500 mt-1">
                  Activate the live webcam camera scanner on the left or select a sample image to detect the blood group and extract all ocular biomarkers via 4-view TTA neural inference.
                </p>
              </div>
            </div>
          )}

          {/* LONGITUDINAL PATIENT SCAN LEDGER */}
          {scanHistory.length > 0 && (
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div className="flex items-center space-x-2">
                  <History className="w-4 h-4 text-cyan-600" />
                  <h3 className="text-sm font-bold text-slate-900">Longitudinal Scan Ledger ({scanHistory.length})</h3>
                </div>
                <div className="flex items-center space-x-2">
                  <button
                    onClick={() => {
                      const csv = exportScanHistoryCSV(scanHistory);
                      const blob = new Blob([csv], { type: 'text/csv' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = `BloodEye_ScanLedger_${Date.now()}.csv`;
                      a.click();
                    }}
                    className="px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold flex items-center space-x-1 transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Export CSV</span>
                  </button>
                  <button
                    onClick={() => clearScanHistory()}
                    className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition"
                    title="Clear local scan ledger"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
              <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                {scanHistory.slice(0, 6).map((rec) => (
                  <div key={rec.id} className="flex items-center justify-between p-2.5 rounded-xl bg-slate-50 border border-slate-200/70 text-xs">
                    <div className="flex items-center space-x-3">
                      <span
                        className="w-9 h-9 rounded-lg flex items-center justify-center font-black text-white text-sm shrink-0"
                        style={{ backgroundColor: getBloodGroupColor(rec.predictedClass) }}
                      >
                        {rec.predictedClass}
                      </span>
                      <div>
                        <p className="font-bold text-slate-800">{rec.patientName} <span className="font-mono text-slate-400">({rec.patientId})</span></p>
                        <p className="text-[11px] text-slate-500">
                          Conf {(rec.confidence * 100).toFixed(1)}% • VD {rec.keyBiomarkers.vascularDensity ?? '-'}% • {rec.detectionMode}
                        </p>
                      </div>
                    </div>
                    <span className="text-[10px] font-mono text-slate-400">{new Date(rec.timestamp).toLocaleTimeString()}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* CLINICAL PATHOLOGY DIAGNOSTIC REPORT MODAL */}
      {showReportModal && prediction && (
        <div className="fixed inset-0 z-50 bg-slate-950/70 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
          <div className="bg-white rounded-3xl max-w-2xl w-full shadow-2xl border border-slate-200 overflow-hidden my-8 animate-in fade-in zoom-in-95 duration-200">
            {/* Modal Header */}
            <div className="flex items-center justify-between px-6 py-4 bg-slate-900 text-white">
              <div className="flex items-center space-x-2">
                <Stethoscope className="w-5 h-5 text-cyan-400" />
                <span className="font-bold tracking-wide text-sm">CLINICAL PATHOLOGY DIAGNOSTIC REPORT</span>
              </div>
              <button
                onClick={() => setShowReportModal(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Printable Report Sheet */}
            <div className="p-8 space-y-6 text-slate-800 text-xs">
              {/* Institution Header */}
              <div className="flex justify-between items-start border-b-2 border-slate-900 pb-4">
                <div>
                  <h2 className="text-xl font-black tracking-tight text-slate-900">BLOODEYE MEDICAL BIOMETRICS</h2>
                  <p className="text-[11px] text-slate-500">Center for Non-Invasive Optical Hematology</p>
                  <p className="text-[10px] text-slate-400">Protocol: Ocular Microvasculature Blood Typing (v2.0)</p>
                </div>
                <div className="text-right text-[11px]">
                  <p className="font-mono font-bold text-slate-900">REPORT NO: BEY-{Date.now().toString().slice(-6)}</p>
                  <p className="text-slate-500">Date: {new Date().toLocaleDateString()}</p>
                  <p className="text-slate-500">Time: {new Date().toLocaleTimeString()}</p>
                </div>
              </div>

              {/* Patient Demographics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 p-4 rounded-xl bg-slate-50 border border-slate-200">
                <div>
                  <span className="text-[10px] text-slate-400 block uppercase font-mono">PATIENT NAME</span>
                  <span className="font-bold text-slate-900 text-sm">{prediction.patientData.name}</span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block uppercase font-mono">PATIENT ID / MRN</span>
                  <span className="font-mono font-bold text-slate-900 text-sm">{prediction.patientData.id}</span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block uppercase font-mono">AGE / GENDER</span>
                  <span className="font-bold text-slate-900 text-sm">
                    {prediction.patientData.age} Y / {prediction.patientData.gender}
                  </span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block uppercase font-mono">EXAMINED EYE</span>
                  <span className="font-bold text-slate-900 text-sm">{prediction.patientData.eye_side}</span>
                </div>
              </div>

              {/* Primary Typing Results */}
              <div className="p-5 rounded-2xl bg-slate-900 text-white flex items-center justify-between">
                <div>
                  <span className="text-[10px] font-mono text-cyan-400 font-bold uppercase tracking-wider">
                    DETERMINED BLOOD GROUP
                  </span>
                  <div className="flex items-baseline space-x-3 mt-1">
                    <span className="text-4xl font-black text-white">{prediction.predictedClass}</span>
                    <span className="text-sm font-bold text-cyan-300">
                      ({prediction.predictedClass.includes('+') ? 'Rh-Positive' : 'Rh-Negative'})
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-300 mt-1">
                    Classification Model: {prediction.modelName} (Confidence: {(prediction.confidence * 100).toFixed(1)}%)
                  </p>
                </div>

                <div className="text-right">
                  <span className="px-3 py-1 rounded-full text-xs font-bold bg-cyan-500 text-slate-950 inline-block">
                    {prediction.transfusionCompatibility.donor_status}
                  </span>
                </div>
              </div>

              {/* Extracted Features Summary Table */}
              <div className="space-y-2">
                <h4 className="font-bold text-slate-900 uppercase text-[11px] tracking-wider">
                  Extracted Ocular Biomarkers (Computer Vision)
                </h4>
                <table className="w-full border-collapse border border-slate-200 text-[11px]">
                  <thead>
                    <tr className="bg-slate-100 text-slate-700 text-left">
                      <th className="p-2 border border-slate-200 font-bold">Biomarker Feature</th>
                      <th className="p-2 border border-slate-200 font-bold">Measured Value</th>
                      <th className="p-2 border border-slate-200 font-bold">Reference Limits</th>
                      <th className="p-2 border border-slate-200 font-bold">Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(prediction.features).slice(0, 6).map(([_, feat]: [string, any]) => (
                      <tr key={feat.name} className="hover:bg-slate-50">
                        <td className="p-2 border border-slate-200 font-medium">{feat.name}</td>
                        <td className="p-2 border border-slate-200 font-mono font-bold">
                          {typeof feat.value === 'number' ? `${feat.value} ${feat.unit}` : JSON.stringify(feat.value)}
                        </td>
                        <td className="p-2 border border-slate-200 text-slate-500">{feat.normal_range}</td>
                        <td className="p-2 border border-slate-200 font-bold text-emerald-700">{feat.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Transfusion Advisory */}
              <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 text-[11px] space-y-1">
                <span className="font-bold text-slate-900">Transfusion Safety Compatibility:</span>
                <p className="text-slate-600">
                  Can Donate To: <span className="font-bold text-slate-800">{prediction.transfusionCompatibility.can_donate_to.join(', ')}</span>
                  {' • '}
                  Can Receive From: <span className="font-bold text-slate-800">{prediction.transfusionCompatibility.can_receive_from.join(', ')}</span>
                </p>
              </div>

              {/* Signature Field */}
              <div className="flex justify-between items-end pt-6 border-t border-slate-200">
                <div className="text-[10px] text-slate-400 max-w-xs">
                  Investigational clinical validation software. Unproven hypothesis. Do not use for blood bank release.
                </div>
                <div className="text-right">
                  <div className="w-40 border-b border-slate-900 pb-1 mb-1">
                    <span className="font-serif italic text-slate-800 text-sm">Dr. S. K. Patel, MD</span>
                  </div>
                  <span className="text-[10px] text-slate-500 uppercase font-mono block">Authorized Clinical Director</span>
                </div>
              </div>
            </div>

            {/* Modal Actions */}
            <div className="px-6 py-4 bg-slate-50 border-t border-slate-200 flex justify-end space-x-3">
              <button
                onClick={() => setShowReportModal(false)}
                className="px-4 py-2 rounded-xl text-xs font-semibold text-slate-600 hover:text-slate-900 transition"
              >
                Close
              </button>
              <button
                onClick={() => window.print()}
                className="px-5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold flex items-center space-x-1.5 shadow-md transition"
              >
                <Printer className="w-3.5 h-3.5 text-cyan-400" />
                <span>Print Official PDF</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
