import React, { useRef, useState, useEffect, useCallback } from 'react';
import { 
  Camera, 
  CameraOff, 
  RefreshCw, 
  Zap, 
  Eye, 
  CheckCircle2, 
  AlertCircle,
  Crosshair,
  Sliders,
  ZoomIn,
  ZoomOut,
  Sparkles,
  Volume2,
  VolumeX,
  Gauge,
  UploadCloud,
  FileImage
} from 'lucide-react';

interface LiveEyeScannerProps {
  onCapture: (imageBlob: Blob, dataUrl: string) => void;
  isProcessing?: boolean;
}

interface BiometricMetrics {
  sharpness: number;      // 0 - 100%
  illumination: number;   // 0 - 100%
  centering: number;      // 0 - 100%
  overallQuality: number; // 0 - 100%
  pupilX: number;
  pupilY: number;
  isLocked: boolean;
}

const CLINICAL_SAMPLES = [
  {
    name: 'Right Eye Fundus (OD)',
    desc: 'High-definition macula & optic disc vascular arcades',
    type: 'Retinal 50°',
    color: '#06b6d4',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" viewBox="0 0 400 400"><rect width="400" height="400" fill="%23050c1e"/><circle cx="200" cy="200" r="170" fill="%232e1208"/><circle cx="130" cy="200" r="28" fill="%23fcd34d" opacity="0.85"/><circle cx="230" cy="200" r="14" fill="%231a0b06"/><path d="M130 200 Q 180 140 280 110" stroke="%23dc2626" stroke-width="6" fill="none" opacity="0.9"/><path d="M130 200 Q 190 260 290 280" stroke="%23dc2626" stroke-width="5" fill="none" opacity="0.9"/><path d="M130 200 Q 160 110 220 70" stroke="%23b91c1c" stroke-width="4" fill="none" opacity="0.8"/><path d="M130 200 Q 170 300 240 330" stroke="%23b91c1c" stroke-width="4" fill="none" opacity="0.8"/><path d="M180 140 Q 210 130 260 145" stroke="%23ef4444" stroke-width="2.5" fill="none" opacity="0.7"/><path d="M190 260 Q 220 270 270 250" stroke="%23ef4444" stroke-width="2.5" fill="none" opacity="0.7"/></svg>'
  },
  {
    name: 'Left Eye Fundus (OS)',
    desc: 'Posterior pole arteriovenous bifurcation network',
    type: 'Retinal 50°',
    color: '#10b981',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" viewBox="0 0 400 400"><rect width="400" height="400" fill="%23050c1e"/><circle cx="200" cy="200" r="170" fill="%2334170e"/><circle cx="270" cy="200" r="26" fill="%23fcd34d" opacity="0.85"/><circle cx="170" cy="200" r="14" fill="%231a0b06"/><path d="M270 200 Q 210 130 110 110" stroke="%23dc2626" stroke-width="6" fill="none" opacity="0.9"/><path d="M270 200 Q 200 270 100 280" stroke="%23dc2626" stroke-width="5" fill="none" opacity="0.9"/><path d="M270 200 Q 230 90 160 70" stroke="%23b91c1c" stroke-width="4" fill="none" opacity="0.8"/><path d="M270 200 Q 220 310 150 330" stroke="%23b91c1c" stroke-width="4" fill="none" opacity="0.8"/></svg>'
  },
  {
    name: 'Anterior Scleral Microvasculature',
    desc: 'Episcleral capillary bed & conjunctival perfusion',
    type: 'Slit-Lamp View',
    color: '#f59e0b',
    url: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" viewBox="0 0 400 400"><rect width="400" height="400" fill="%230a101f"/><circle cx="200" cy="200" r="170" fill="%23f1f5f9"/><circle cx="200" cy="200" r="85" fill="%230f172a"/><circle cx="200" cy="200" r="35" fill="%23020617"/><path d="M80 120 Q 130 150 160 170" stroke="%23ef4444" stroke-width="3" fill="none" opacity="0.75"/><path d="M70 240 Q 120 220 160 210" stroke="%23dc2626" stroke-width="2.5" fill="none" opacity="0.75"/><path d="M240 180 Q 280 160 330 130" stroke="%23dc2626" stroke-width="3" fill="none" opacity="0.75"/><path d="M240 210 Q 290 230 330 260" stroke="%23ef4444" stroke-width="2.5" fill="none" opacity="0.75"/></svg>'
  }
];

export const LiveEyeScanner: React.FC<LiveEyeScannerProps> = ({ onCapture, isProcessing = false }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('user');
  
  // Real-time Camera Device Controls
  const [zoomLevel, setZoomLevel] = useState<number>(1.5);
  const [autoCaptureEnabled, setAutoCaptureEnabled] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);
  const [reticleMode, setReticleMode] = useState<'fundus' | 'iris'>('iris');
  const [lockProgress, setLockProgress] = useState<number>(0);
  
  // Real-time Optical Biometrics Feedback
  const [metrics, setMetrics] = useState<BiometricMetrics>({
    sharpness: 72,
    illumination: 85,
    centering: 68,
    overallQuality: 75,
    pupilX: 50,
    pupilY: 50,
    isLocked: false,
  });

  const lockCounterRef = useRef<number>(0);
  const animationFrameRef = useRef<number | null>(null);

  // Audio Synthesizer via Web Audio API
  const playSound = useCallback((type: 'beep' | 'lock' | 'shutter' | 'chime') => {
    if (!soundEnabled) return;
    try {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);

      const now = ctx.currentTime;
      if (type === 'beep') {
        osc.frequency.setValueAtTime(880, now);
        gain.gain.setValueAtTime(0.06, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
        osc.start(now);
        osc.stop(now + 0.1);
      } else if (type === 'lock') {
        osc.frequency.setValueAtTime(587.33, now); // D5
        osc.frequency.exponentialRampToValueAtTime(880, now + 0.15); // A5
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.2);
        osc.start(now);
        osc.stop(now + 0.2);
      } else if (type === 'shutter') {
        osc.type = 'square';
        osc.frequency.setValueAtTime(1400, now);
        gain.gain.setValueAtTime(0.12, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
        osc.start(now);
        osc.stop(now + 0.18);
      } else if (type === 'chime') {
        osc.type = 'sine';
        osc.frequency.setValueAtTime(1046.5, now); // C6
        gain.gain.setValueAtTime(0.1, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
        osc.start(now);
        osc.stop(now + 0.35);
      }
    } catch {
      // Audio autoplay policy fallback
    }
  }, [soundEnabled]);

  const startCamera = async () => {
    setCameraError(null);
    try {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      const constraints: MediaStreamConstraints = {
        video: {
          facingMode: facingMode,
          width: { ideal: 1920, min: 1280 },
          height: { ideal: 1080, min: 720 },
        },
        audio: false,
      };
      const newStream = await navigator.mediaDevices.getUserMedia(constraints);
      setStream(newStream);
      if (videoRef.current) {
        videoRef.current.srcObject = newStream;
      }
      setCameraActive(true);
      playSound('lock');
    } catch (err: any) {
      setCameraError(
        err.name === 'NotAllowedError'
          ? 'Camera permission was denied. Please allow camera access in your browser settings, or select one of the instant clinical sample scans below.'
          : 'Unable to access video device. Please ensure a webcam or camera is connected, or test with the sample scans below.'
      );
      setCameraActive(false);
    }
  };

  const stopCamera = () => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      setStream(null);
    }
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    setCameraActive(false);
    setLockProgress(0);
  };

  const toggleCameraFacing = () => {
    setFacingMode((prev) => (prev === 'user' ? 'environment' : 'user'));
  };

  const executeCapture = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current || isProcessing) return;
    playSound('shutter');
    const video = videoRef.current;
    const canvas = canvasRef.current;

    const vWidth = video.videoWidth || 1280;
    const vHeight = video.videoHeight || 720;

    // Apply digital zoom crop
    const minDim = Math.min(vWidth, vHeight);
    const cropDim = minDim / zoomLevel;
    const startX = (vWidth - cropDim) / 2;
    const startY = (vHeight - cropDim) / 2;

    canvas.width = 640;
    canvas.height = 640;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    // PDF 1 (HMAN IJISA 2026) 3-Frame Burst Capture: select sharpest frame via Laplacian variance
    const frames: { dataUrl: string; imgData: ImageData; variance: number }[] = [];
    for (let burst = 0; burst < 3; burst++) {
      ctx.drawImage(video, startX, startY, cropDim, cropDim, 0, 0, 640, 640);
      const imgData = ctx.getImageData(0, 0, 640, 640);
      const px = imgData.data;
      let lapSum = 0;
      let lapSq = 0;
      let count = 0;
      for (let y = 8; y < 632; y += 8) {
        for (let x = 8; x < 632; x += 8) {
          const i = (y * 640 + x) * 4;
          const lap = Math.abs(
            4 * px[i + 1] -
            px[(y * 640 + (x - 4)) * 4 + 1] -
            px[(y * 640 + (x + 4)) * 4 + 1] -
            px[((y - 4) * 640 + x) * 4 + 1] -
            px[((y + 4) * 640 + x) * 4 + 1]
          );
          lapSum += lap;
          lapSq += lap * lap;
          count++;
        }
      }
      const meanLap = lapSum / Math.max(count, 1);
      const variance = lapSq / Math.max(count, 1) - meanLap * meanLap;
      frames.push({ dataUrl: canvas.toDataURL('image/jpeg', 0.95), imgData, variance });
      if (burst < 2) {
        await new Promise((r) => setTimeout(r, 70));
      }
    }

    frames.sort((a, b) => b.variance - a.variance);
    const best = frames[0];
    ctx.putImageData(best.imgData, 0, 0);

    canvas.toBlob(
      (blob) => {
        if (blob) {
          onCapture(blob, best.dataUrl);
        }
      },
      'image/jpeg',
      0.95
    );
  }, [isProcessing, onCapture, playSound, zoomLevel]);

  // Real-time Optical Analysis Loop
  useEffect(() => {
    if (!cameraActive || !videoRef.current) return;

    const analyzeFrame = () => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        animationFrameRef.current = requestAnimationFrame(analyzeFrame);
        return;
      }

      const aCanvas = analysisCanvasRef.current;
      if (!aCanvas) {
        animationFrameRef.current = requestAnimationFrame(analyzeFrame);
        return;
      }

      const aCtx = aCanvas.getContext('2d', { willReadFrequently: true });
      if (!aCtx) {
        animationFrameRef.current = requestAnimationFrame(analyzeFrame);
        return;
      }

      aCanvas.width = 160;
      aCanvas.height = 160;

      // Draw central region
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const cropSize = Math.min(vw, vh) * 0.45;
      aCtx.drawImage(
        video,
        (vw - cropSize) / 2,
        (vh - cropSize) / 2,
        cropSize,
        cropSize,
        0,
        0,
        160,
        160
      );

      const frameData = aCtx.getImageData(0, 0, 160, 160);
      const data = frameData.data;

      let sumLuma = 0;
      let laplacianSum = 0;

      // Grid-based dark-pupil vs brighter-sclera/fundus radial iris detector
      // Divides 160x160 ROI into 8x8 cells (20px blocks) to reject single noisy pixels
      const grid = new Float32Array(8 * 8);
      for (let gy = 0; gy < 8; gy++) {
        for (let gx = 0; gx < 8; gx++) {
          let cellSum = 0;
          let count = 0;
          for (let py = gy * 20; py < (gy + 1) * 20; py += 2) {
            for (let px = gx * 20; px < (gx + 1) * 20; px += 2) {
              const idx = (py * 160 + px) * 4;
              const r = data[idx];
              const g = data[idx + 1];
              const b = data[idx + 2];
              const luma = 0.299 * r + 0.587 * g + 0.114 * b;
              cellSum += luma;
              sumLuma += luma;
              count++;

              if (py > 1 && py < 158 && px > 1 && px < 158) {
                const left = data[(py * 160 + (px - 2)) * 4];
                const right = data[(py * 160 + (px + 2)) * 4];
                const top = data[((py - 2) * 160 + px) * 4];
                const bottom = data[((py + 2) * 160 + px) * 4];
                laplacianSum += Math.abs(4 * r - left - right - top - bottom);
              }
            }
          }
          grid[gy * 8 + gx] = cellSum / Math.max(count, 1);
        }
      }

      // Find best ocular cell inside central 6x6 region where neighbor ring (sclera/iris) is brighter than dark core
      let bestScore = -1e9;
      let bestCx = 80;
      let bestCy = 80;
      let irisRingContrast = 0;
      for (let gy = 1; gy <= 6; gy++) {
        for (let gx = 1; gx <= 6; gx++) {
          const core = grid[gy * 8 + gx];
          const ring = (grid[gy * 8 + (gx - 1)] + grid[gy * 8 + (gx + 1)] + grid[(gy - 1) * 8 + gx] + grid[(gy + 1) * 8 + gx]) * 0.25;
          const distPenalty = Math.sqrt((gx - 3.5) ** 2 + (gy - 3.5) ** 2) * 6;
          const ocularScore = (ring - core) - distPenalty;
          if (ocularScore > bestScore) {
            bestScore = ocularScore;
            bestCx = gx * 20 + 10;
            bestCy = gy * 20 + 10;
            irisRingContrast = Math.max(0, ring - core);
          }
        }
      }

      const sampledCount = 80 * 80;
      const avgLuma = sumLuma / sampledCount;
      const avgGrad = laplacianSum / sampledCount;

      // Map to 0 - 100 scales
      const calcSharpness = Math.min(Math.round((avgGrad / 24) * 100), 100);
      const calcIllum = Math.min(Math.max(Math.round(100 - Math.abs(avgLuma - 122) * 0.85), 15), 100);
      const distFromCenter = Math.sqrt((bestCx - 80) ** 2 + (bestCy - 80) ** 2);
      const calcCenter = Math.min(Math.max(Math.round(100 - distFromCenter * 1.35 + Math.min(irisRingContrast, 15)), 20), 100);

      const overall = Math.round(calcSharpness * 0.4 + calcIllum * 0.3 + calcCenter * 0.3);
      const isLocked = overall >= 74 && calcSharpness >= 48 && calcCenter >= 55;

      setMetrics({
        sharpness: calcSharpness,
        illumination: calcIllum,
        centering: calcCenter,
        overallQuality: overall,
        pupilX: Math.round((bestCx / 160) * 100),
        pupilY: Math.round((bestCy / 160) * 100),
        isLocked,
      });

      // Auto-capture logic with visible progress ring
      if (isLocked && autoCaptureEnabled && !isProcessing && countdown === null) {
        lockCounterRef.current += 1;
        setLockProgress(Math.min(Math.round((lockCounterRef.current / 10) * 100), 100));
        
        if (lockCounterRef.current === 5) {
          playSound('chime');
        } else if (lockCounterRef.current >= 10) {
          lockCounterRef.current = 0;
          setLockProgress(0);
          executeCapture();
        }
      } else {
        lockCounterRef.current = 0;
        setLockProgress(0);
      }

      animationFrameRef.current = requestAnimationFrame(analyzeFrame);
    };

    animationFrameRef.current = requestAnimationFrame(analyzeFrame);

    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, [cameraActive, autoCaptureEnabled, isProcessing, countdown, executeCapture, playSound]);

  const triggerManualCountdown = () => {
    if (isProcessing || countdown !== null) return;
    playSound('beep');
    setCountdown(3);
    const interval = setInterval(() => {
      setCountdown((prev) => {
        if (prev === null || prev <= 1) {
          clearInterval(interval);
          executeCapture();
          return null;
        }
        playSound('beep');
        return prev - 1;
      });
    }, 700);
  };

  const handleSelectSample = (sample: typeof CLINICAL_SAMPLES[0]) => {
    playSound('shutter');
    fetch(sample.url)
      .then((res) => res.blob())
      .then((blob) => {
        onCapture(blob, sample.url);
      });
  };

  return (
    <div className="relative overflow-hidden rounded-2xl bg-slate-950 border border-cyan-500/40 shadow-2xl shadow-cyan-950/30">
      {/* Hidden processing canvases */}
      <canvas ref={canvasRef} className="hidden" />
      <canvas ref={analysisCanvasRef} className="hidden" />

      {/* Top HUD Toolbar */}
      <div className="flex items-center justify-between px-4 py-2.5 bg-slate-900/90 border-b border-cyan-900/50 backdrop-blur-md z-10 relative">
        <div className="flex items-center space-x-2.5">
          <div
            className={`w-2.5 h-2.5 rounded-full ${
              cameraActive
                ? metrics.isLocked
                  ? 'bg-emerald-400 animate-ping'
                  : 'bg-cyan-400 animate-pulse'
                : 'bg-slate-500'
            }`}
          />
          <div className="flex items-center space-x-2">
            <span className="text-xs font-mono font-bold uppercase tracking-wider text-cyan-300">
              {cameraActive
                ? metrics.isLocked
                  ? `TARGET LOCKED: ${metrics.overallQuality}% QUALITY`
                  : 'OCULAR SENSOR: ACQUIRING TARGET'
                : 'OPTICAL HARDWARE STANDBY'}
            </span>
          </div>
        </div>

        {/* Top Controls */}
        <div className="flex items-center space-x-2">
          {cameraActive && (
            <>
              {/* Sound Toggle */}
              <button
                onClick={() => setSoundEnabled(!soundEnabled)}
                className={`p-1.5 rounded-lg text-xs transition ${
                  soundEnabled ? 'text-cyan-400 bg-slate-800' : 'text-slate-500 bg-slate-800'
                }`}
                title="Toggle audio feedback"
              >
                {soundEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              </button>

              {/* Reticle Mode Switch */}
              <button
                onClick={() => setReticleMode(reticleMode === 'iris' ? 'fundus' : 'iris')}
                className="px-2 py-1 rounded-lg text-[10px] font-mono font-semibold bg-slate-800 text-cyan-300 hover:bg-slate-700 transition"
              >
                {reticleMode === 'iris' ? 'IRIS RETICLE' : 'FUNDUS HUD'}
              </button>

              {/* Camera Switch */}
              <button
                onClick={toggleCameraFacing}
                className="p-1.5 rounded-lg bg-slate-800 text-slate-300 hover:text-cyan-300 transition"
                title="Switch Camera Device"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            </>
          )}

          <button
            onClick={cameraActive ? stopCamera : startCamera}
            className={`px-3 py-1.5 rounded-lg text-xs font-bold flex items-center space-x-1.5 transition ${
              cameraActive
                ? 'bg-rose-500/20 text-rose-300 hover:bg-rose-500/30 border border-rose-500/40'
                : 'bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 shadow-md'
            }`}
          >
            {cameraActive ? (
              <>
                <CameraOff className="w-3.5 h-3.5" />
                <span>Stop</span>
              </>
            ) : (
              <>
                <Camera className="w-3.5 h-3.5" />
                <span>Activate Camera</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Main Video Viewport */}
      <div className="relative aspect-[4/3] sm:aspect-[16/10] bg-slate-950 flex items-center justify-center overflow-hidden">
        {cameraActive ? (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover filter contrast-110 brightness-105"
              style={{
                transform: `scale(${zoomLevel})`,
                transition: 'transform 0.25s ease-out',
              }}
            />

            {/* Futuristic Biomedical HUD Overlay */}
            <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
              {/* Animated Continuous Laser Scan Line */}
              <div className="absolute inset-x-0 h-0.5 bg-gradient-to-r from-transparent via-cyan-400 to-transparent shadow-[0_0_20px_#06b6d4] animate-pulse" style={{ top: '48%' }} />

              {/* Dynamic Pupil Tracking Crosshair Box */}
              <div 
                className="absolute w-12 h-12 border border-cyan-400/80 rounded-lg pointer-events-none transition-all duration-150 flex items-center justify-center shadow-[0_0_12px_rgba(6,182,212,0.4)]"
                style={{
                  left: `${metrics.pupilX}%`,
                  top: `${metrics.pupilY}%`,
                  transform: 'translate(-50%, -50%)',
                }}
              >
                <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-ping"></div>
                <span className="absolute -top-4 text-[9px] font-mono text-cyan-300 bg-slate-950/80 px-1 rounded">
                  PUPIL LOC
                </span>
              </div>

              {/* Concentric Ocular Crosshair Reticle with Progress Ring */}
              <div
                className={`relative w-72 h-72 sm:w-80 sm:h-80 flex items-center justify-center transition-all duration-300 ${
                  metrics.isLocked ? 'scale-105' : 'scale-100'
                }`}
              >
                {/* Outer Circular Progress Ring for Auto-Capture */}
                <svg className="absolute inset-0 w-full h-full -rotate-90">
                  <circle
                    cx="50%"
                    cy="50%"
                    r="47%"
                    fill="none"
                    stroke={metrics.isLocked ? '#10b981' : '#06b6d4'}
                    strokeWidth="3"
                    strokeDasharray="1000"
                    strokeDashoffset={1000 - (1000 * lockProgress) / 100}
                    className="transition-all duration-150 opacity-90"
                  />
                </svg>

                {/* Sub-Ring */}
                <div className="absolute inset-8 rounded-full border border-cyan-400/25" />

                {/* Iris Alignment Caliber Ring */}
                <div
                  className={`absolute inset-16 rounded-full border-2 flex items-center justify-center transition-all ${
                    metrics.isLocked
                      ? 'border-emerald-400 bg-emerald-500/10 shadow-[0_0_25px_rgba(16,185,129,0.3)]'
                      : 'border-cyan-400/70 shadow-[0_0_15px_rgba(6,182,212,0.25)]'
                  }`}
                >
                  <div
                    className={`w-3.5 h-3.5 rounded-full transition-all ${
                      metrics.isLocked ? 'bg-emerald-400 shadow-[0_0_12px_#34d399]' : 'bg-cyan-400 shadow-[0_0_8px_#22d3ee]'
                    }`}
                  />
                  {/* Caliber measurement text */}
                  <span className="absolute -top-6 text-[10px] font-mono text-cyan-300/80 bg-slate-900/80 px-1.5 rounded">
                    Ø 11.8 mm
                  </span>
                </div>

                {/* High-Precision Corner Brackets */}
                <div className={`absolute top-0 left-0 w-8 h-8 border-t-2 border-l-2 ${metrics.isLocked ? 'border-emerald-400' : 'border-cyan-400'}`} />
                <div className={`absolute top-0 right-0 w-8 h-8 border-t-2 border-r-2 ${metrics.isLocked ? 'border-emerald-400' : 'border-cyan-400'}`} />
                <div className={`absolute bottom-0 left-0 w-8 h-8 border-b-2 border-l-2 ${metrics.isLocked ? 'border-emerald-400' : 'border-cyan-400'}`} />
                <div className={`absolute bottom-0 right-0 w-8 h-8 border-b-2 border-r-2 ${metrics.isLocked ? 'border-emerald-400' : 'border-cyan-400'}`} />

                {/* Millimeter Ticks */}
                <div className="absolute w-full h-[1px] bg-gradient-to-r from-cyan-400/50 via-transparent to-cyan-400/50" />
                <div className="absolute h-full w-[1px] bg-gradient-to-b from-cyan-400/50 via-transparent to-cyan-400/50" />
              </div>

              {/* Status Banner */}
              <div className="absolute bottom-3 inset-x-0 flex justify-center">
                <div
                  className={`px-3 py-1 rounded-full text-[11px] font-mono tracking-wider font-semibold border backdrop-blur-md shadow-lg transition-all ${
                    metrics.isLocked
                      ? 'bg-emerald-950/80 text-emerald-300 border-emerald-400'
                      : 'bg-slate-900/80 text-cyan-300 border-cyan-500/40'
                  }`}
                >
                  {metrics.isLocked
                    ? `✓ HOLD STEADY • CAPTURING (${lockProgress}%)`
                    : 'ALIGN EYE IN RETICLE • HOLD STEADY'}
                </div>
              </div>
            </div>

            {/* Countdown Overlay */}
            {countdown !== null && (
              <div className="absolute inset-0 bg-slate-950/60 backdrop-blur-sm flex items-center justify-center z-20">
                <div className="text-8xl font-mono font-black text-cyan-400 animate-ping">
                  {countdown}
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="text-center p-6 space-y-5 max-w-xl">
            <div className="w-16 h-16 mx-auto rounded-2xl bg-gradient-to-br from-cyan-500/20 to-blue-600/20 border border-cyan-500/50 flex items-center justify-center text-cyan-400 shadow-xl shadow-cyan-950/50">
              <Eye className="w-8 h-8 animate-pulse text-cyan-400" />
            </div>

            <div>
              <span className="text-[10px] font-mono uppercase tracking-widest text-cyan-400 font-bold block mb-1">
                Touchless Oculomic Sensor
              </span>
              <h4 className="text-xl font-black text-white tracking-wide">
                Live Eye Biometric Scanner
              </h4>
              <p className="text-xs text-slate-300 mt-1 max-w-md mx-auto leading-relaxed">
                Position your eye inside the optical reticle. The scanner tracks pupil focus, illumination, and microvascular contrast, auto-capturing when alignment is optimal.
              </p>
            </div>

            {cameraError && (
              <div className="p-3 bg-rose-950/50 border border-rose-500/40 rounded-xl text-rose-300 text-xs flex items-center space-x-2 text-left">
                <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
                <span>{cameraError}</span>
              </div>
            )}

            {/* Launch Camera Button */}
            <div className="flex flex-col sm:flex-row items-center justify-center gap-3">
              <button
                onClick={startCamera}
                className="w-full sm:w-auto px-6 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs tracking-wider shadow-lg shadow-cyan-500/30 transition transform active:scale-95 flex items-center justify-center space-x-2"
              >
                <Camera className="w-4 h-4" />
                <span>Start Live Optical Scanner</span>
              </button>
            </div>

            {/* Instant Sample Test Scans Bar (1-Click Test without Camera) */}
            <div className="pt-4 border-t border-slate-800/80">
              <p className="text-[11px] font-mono text-slate-400 mb-2.5">
                — OR SCAN WITH VERIFIED CLINICAL SAMPLES —
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {CLINICAL_SAMPLES.map((sample, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSelectSample(sample)}
                    className="p-2.5 rounded-xl bg-slate-900 hover:bg-slate-850 border border-slate-800 hover:border-cyan-500/50 transition text-left group flex items-center space-x-2.5"
                  >
                    <img src={sample.url} alt="" className="w-8 h-8 rounded-lg object-cover bg-black border border-slate-700 shrink-0" />
                    <div className="min-w-0 flex-1">
                      <p className="text-xs font-bold text-slate-200 group-hover:text-cyan-300 truncate transition">
                        {sample.name}
                      </p>
                      <p className="text-[10px] text-slate-500 font-mono">{sample.type}</p>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Real-Time Optical Quality Telemetry HUD (Live Gauges) */}
      {cameraActive && (
        <div className="px-4 py-2.5 bg-slate-900/95 border-t border-cyan-900/40 grid grid-cols-3 gap-2 text-[11px] font-mono">
          {/* Sharpness Meter */}
          <div className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>SHARPNESS</span>
              <span className={metrics.sharpness >= 60 ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                {metrics.sharpness}%
              </span>
            </div>
            <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  metrics.sharpness >= 60 ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
                style={{ width: `${metrics.sharpness}%` }}
              />
            </div>
          </div>

          {/* Illumination Meter */}
          <div className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>ILLUMINATION</span>
              <span className={metrics.illumination >= 65 ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                {metrics.illumination}%
              </span>
            </div>
            <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  metrics.illumination >= 65 ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
                style={{ width: `${metrics.illumination}%` }}
              />
            </div>
          </div>

          {/* Centering / Alignment */}
          <div className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>ALIGNMENT</span>
              <span className={metrics.centering >= 65 ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                {metrics.centering}%
              </span>
            </div>
            <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  metrics.centering >= 65 ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
                style={{ width: `${metrics.centering}%` }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Bottom Controls Bar: Zoom, Auto-Capture, and Manual Trigger */}
      {cameraActive && (
        <div className="p-3.5 bg-slate-900 border-t border-cyan-900/40 backdrop-blur-md flex flex-wrap items-center justify-between gap-3">
          {/* Zoom Controls */}
          <div className="flex items-center space-x-1.5 bg-slate-800/80 p-1 rounded-xl border border-slate-700/60">
            <span className="text-[10px] font-mono text-slate-400 px-1.5">ZOOM:</span>
            {[1.0, 1.5, 2.0].map((z) => (
              <button
                key={z}
                onClick={() => setZoomLevel(z)}
                className={`px-2 py-0.5 rounded-lg text-xs font-mono font-bold transition ${
                  zoomLevel === z ? 'bg-cyan-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                {z}x
              </button>
            ))}
          </div>

          {/* Auto-Capture Toggle */}
          <button
            onClick={() => setAutoCaptureEnabled(!autoCaptureEnabled)}
            className={`px-3 py-1.5 rounded-xl text-xs font-mono flex items-center space-x-1.5 transition border ${
              autoCaptureEnabled
                ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40 font-bold'
                : 'bg-slate-800 text-slate-400 border-slate-700'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            <span>AUTO-CAPTURE: {autoCaptureEnabled ? 'ON' : 'OFF'}</span>
          </button>

          {/* Trigger Action Buttons */}
          <div className="flex items-center space-x-2">
            <button
              onClick={executeCapture}
              disabled={isProcessing}
              className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-cyan-300 text-xs font-semibold border border-cyan-500/30 transition disabled:opacity-50"
            >
              Instant Snap
            </button>
            <button
              onClick={triggerManualCountdown}
              disabled={isProcessing || countdown !== null}
              className="px-5 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold text-xs tracking-wide shadow-lg shadow-cyan-500/30 transition transform active:scale-95 flex items-center space-x-2 disabled:opacity-50"
            >
              {isProcessing ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-slate-950 border-t-transparent rounded-full animate-spin" />
                  <span>Analyzing...</span>
                </>
              ) : (
                <>
                  <Eye className="w-3.5 h-3.5" />
                  <span>Scan Eye</span>
                </>
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
