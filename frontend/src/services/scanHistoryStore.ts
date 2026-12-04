/**
 * BloodEye Longitudinal Scan Ledger (Adapted from HealthChain360)
 * =================================================================
 * Local-first encrypted/persistent browser storage for ocular blood group
 * screenings, extracted biomarkers, epistemic evidence breakdown, and clinician briefs.
 */

import { BloodGroup } from '../types';

export interface ScanRecord {
  id: string;
  timestamp: string;
  patientName: string;
  patientId: string;
  age: number;
  gender: string;
  eyeSide: string;
  predictedClass: BloodGroup;
  confidence: number;
  aboType: string;
  rhdType: string;
  detectionMode: string;
  roiDetected: boolean;
  qualityScore: number;
  uncertaintyEntropy: number;
  classScores: Record<string, number>;
  keyBiomarkers: {
    vascularDensity?: number;
    avrRatio?: number;
    fractalDimension?: number;
    rednessIndex?: number;
    isobesticRatio?: number;
  };
  thumbnail?: string;
}

const STORAGE_KEY = 'bloodeye_longitudinal_scans_v3';

export function getScanHistory(): ScanRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveScanRecord(record: ScanRecord): ScanRecord[] {
  const existing = getScanHistory();
  const filtered = existing.filter((r) => r.id !== record.id);
  const updated = [record, ...filtered].slice(0, 50);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    window.dispatchEvent(new CustomEvent('bloodeye-history-updated', { detail: updated }));
  } catch {
    // Handle storage quota overflow gracefully by trimming thumbnails
    const compact = updated.map((r, i) => (i > 4 ? { ...r, thumbnail: undefined } : r));
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    } catch {
      // Ignore if storage is disabled
    }
  }
  return updated;
}

export function clearScanHistory(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
    window.dispatchEvent(new CustomEvent('bloodeye-history-updated', { detail: [] }));
  } catch {
    // Ignore
  }
}

export function exportScanHistoryCSV(records: ScanRecord[]): string {
  const headers = [
    'Scan ID',
    'Timestamp',
    'Patient Name',
    'Patient ID',
    'Age',
    'Gender',
    'Eye',
    'Predicted Blood Group',
    'Confidence (%)',
    'ABO Locus',
    'RhD Locus',
    'Detection Mode',
    'ROI Locked',
    'Vascular Density (%)',
    'AVR Ratio',
    'Fractal Dim (Df)',
    'Redness Index',
    'Isobestic 540/577 Ratio',
  ];
  const rows = records.map((r) => [
    r.id,
    r.timestamp,
    `"${r.patientName}"`,
    r.patientId,
    r.age,
    r.gender,
    `"${r.eyeSide}"`,
    r.predictedClass,
    (r.confidence * 100).toFixed(2),
    r.aboType,
    r.rhdType,
    r.detectionMode,
    r.roiDetected ? 'YES' : 'NO',
    r.keyBiomarkers.vascularDensity ?? '',
    r.keyBiomarkers.avrRatio ?? '',
    r.keyBiomarkers.fractalDimension ?? '',
    r.keyBiomarkers.rednessIndex ?? '',
    r.keyBiomarkers.isobesticRatio ?? '',
  ]);
  return [headers.join(','), ...rows.map((row) => row.join(','))].join('\n');
}
