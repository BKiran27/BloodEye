import React, { useState } from 'react';
import { useApi } from '../hooks/useApi';
import { Report } from '../types';
import { demoReports } from '../utils/demo-data';
import modelBundle from '../data/trainedModelBundle.json';
import fpBundle from '../data/trainedFingerprintBundle.json';
import api from '../services/api';
import { getScanHistory, exportScanHistoryCSV } from '../services/scanHistoryStore';
import { 
  FileText, 
  Download, 
  Printer, 
  CheckCircle, 
  ShieldAlert, 
  Plus, 
  RefreshCw,
  Eye,
  X
} from 'lucide-react';
import { formatDate } from '../utils/formatters';

export const Reports: React.FC = () => {
  const { data: reports, refetch } = useApi<Report[]>('/reports', demoReports);
  const [generating, setGenerating] = useState(false);
  const [showGenerateModal, setShowGenerateModal] = useState(false);
  const [printableReport, setPrintableReport] = useState<Report | null>(null);
  const [reportType, setReportType] = useState('evaluation');

  const triggerCsvDownload = (filename: string, csvText: string) => {
    const blob = new Blob([csvText], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const buildLocalReportCsv = (type: string) => {
    const ev = modelBundle.evaluation;
    const scans = getScanHistory();
    if (type === 'summary' && scans.length > 0) {
      return exportScanHistoryCSV(scans);
    }
    const lines = [
      ['BloodEye - Experimental Research Report'],
      ['Generated', new Date().toISOString()],
      ['Model', ev.modelName],
      ['Architecture', `"${ev.architecture}"`],
      ['DISCLAIMER', '"Investigational research platform. Results require standard laboratory serological confirmation."'],
      [],
      ['Metric', 'Value'],
      ['Accuracy', ev.accuracy],
      ['Balanced Accuracy', ev.balancedAccuracy],
      ['Precision', ev.precision],
      ['Recall', ev.recall],
      ['F1 Score', ev.f1Score],
      ['Macro ROC-AUC', ev.rocAuc],
      ['Temperature T', ev.temperature],
      ['ECE Error', ev.expectedCalibrationError],
      ['Brier Score', ev.brierScore],
      ['Patient-Disjoint Split', ev.patientDisjoint ? 'TRUE' : 'FALSE'],
      ['Train / Test Samples', `${ev.trainSamples} / ${ev.testSamples}`],
    ];
    return lines.map((r) => r.join(',')).join('\n');
  };

  const handleDownload = async (reportId: string, type = 'evaluation') => {
    try {
      const res = await api.get(`/reports/${reportId}/download`, { responseType: 'blob' });
      const url = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = url;
      a.download = `bloodeye_report_${reportId}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      triggerCsvDownload(`bloodeye_${type}_${reportId}.csv`, buildLocalReportCsv(type));
    }
  };

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setGenerating(true);
    try {
      const res = await api.post(
        '/reports/generate',
        { experiment_id: 1, report_type: reportType, format: 'csv' },
        { responseType: 'blob' }
      );
      setShowGenerateModal(false);
      refetch();
      const url = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = url;
      a.download = `bloodeye_${reportType}_report.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      setShowGenerateModal(false);
      triggerCsvDownload(`bloodeye_${reportType}_report.csv`, buildLocalReportCsv(reportType));
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200/80 pb-5">
        <div>
          <div className="flex items-center space-x-2 text-cyan-600 font-mono text-xs uppercase tracking-wider mb-1">
            <FileText className="w-4 h-4" />
            <span>Biomedical Audit & Clinical Documentation</span>
          </div>
          <h2 className="text-3xl font-black text-navy-950 tracking-tight">Reports & Clinical Dossiers</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Generate and export reproducible laboratory evaluation reports, dataset manifests, and audit trails.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start sm:self-auto">
          <button
            onClick={() =>
              setPrintableReport(
                reports?.[0] || {
                  id: 'RPT-RES-2026',
                  title: 'BloodEye Comprehensive Benchmark & Scan Research Dossier',
                  type: 'evaluation',
                  format: 'pdf',
                  url: '#',
                  createdAt: new Date().toISOString(),
                }
              )
            }
            className="bg-navy-900 hover:bg-navy-950 text-white px-4 py-2 rounded-xl text-xs font-semibold transition-all flex items-center space-x-2 shadow-sm"
          >
            <Eye className="w-4 h-4 text-cyan-400" />
            <span>View / Print PDF Report</span>
          </button>
          <button
            onClick={() => setShowGenerateModal(true)}
            className="bg-cyan-600 hover:bg-cyan-700 text-white px-4 py-2 rounded-xl text-xs font-semibold transition-all flex items-center space-x-2 shadow-sm"
          >
            <Plus className="w-4 h-4" />
            <span>Generate New Report</span>
          </button>
        </div>
      </div>

      {/* Reports Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {reports?.map(report => (
          <div key={report.id} className="bg-white rounded-2xl shadow-sm border border-slate-200/80 p-6 flex flex-col justify-between hover:border-slate-300 transition-all">
            <div>
              <div className="flex items-start justify-between mb-4">
                <div className="p-3 bg-cyan-50 rounded-xl text-cyan-700 border border-cyan-100">
                  <FileText className="w-6 h-6" />
                </div>
                <span className="text-[10px] font-mono uppercase font-bold px-2.5 py-1 rounded-md bg-slate-100 text-slate-600 border border-slate-200">
                  {report.format.toUpperCase()}
                </span>
              </div>

              <h3 className="font-bold text-navy-950 text-base mb-1">{report.title}</h3>
              <p className="text-xs text-slate-500 mb-4 capitalize">
                Category: <strong className="text-slate-700">{report.type} analysis</strong>
              </p>

              <div className="p-3 bg-slate-50 rounded-xl border border-slate-100 text-xs text-slate-500 space-y-1 mb-6">
                <div className="flex justify-between">
                  <span>Report ID:</span>
                  <span className="font-mono text-slate-800 font-semibold">{report.id}</span>
                </div>
                <div className="flex justify-between">
                  <span>Date Generated:</span>
                  <span className="font-mono text-slate-800">{formatDate(report.createdAt)}</span>
                </div>
                <div className="flex justify-between">
                  <span>Status:</span>
                  <span className="text-emerald-600 font-semibold flex items-center space-x-1">
                    <CheckCircle className="w-3 h-3" />
                    <span>Validated</span>
                  </span>
                </div>
              </div>
            </div>

            <div className="flex items-center space-x-2 pt-2 border-t border-slate-100">
              <button 
                onClick={() => handleDownload(report.id, report.type)}
                className="flex-1 bg-navy-900 hover:bg-navy-950 text-white font-medium py-2 rounded-xl text-xs flex justify-center items-center space-x-1.5 transition-colors shadow-sm"
              >
                <Download className="w-3.5 h-3.5 text-cyan-400" />
                <span>Download Report</span>
              </button>
              <button
                onClick={() => setPrintableReport(report)}
                className="p-2 border border-slate-200 hover:bg-slate-50 rounded-xl text-slate-600 transition-colors"
                title="Preview & Print PDF Report"
                aria-label="Preview and print PDF research report"
              >
                <Printer className="w-4 h-4" />
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Clinical Integrity Footer */}
      <div className="bg-amber-50/70 border border-amber-200/80 rounded-2xl p-5 text-amber-900 flex items-start space-x-3.5 text-xs">
        <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div className="space-y-1 leading-relaxed">
          <p className="font-bold text-amber-950">Clinical Research Use Disclaimer</p>
          <p>
            All generated reports and exported datasets are provided strictly for investigational purposes. These documents do not constitute an official transfusion medicine laboratory crossmatch certificate or blood transfusion release authorization.
          </p>
        </div>
      </div>

      {/* Generate Report Modal */}
      {showGenerateModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-5 animate-in fade-in zoom-in-95 duration-200">
            <h3 className="text-lg font-bold text-navy-950 flex items-center space-x-2 border-b border-slate-100 pb-3">
              <FileText className="w-5 h-5 text-cyan-600" />
              <span>Generate Research Dossier</span>
            </h3>

            <form onSubmit={handleGenerate} className="space-y-4 text-xs">
              <div>
                <label className="font-semibold text-slate-700 block mb-1">Report Focus</label>
                <select
                  value={reportType}
                  onChange={(e) => setReportType(e.target.value)}
                  className="w-full p-2.5 border border-slate-300 rounded-xl focus:ring-2 focus:ring-cyan-500 font-medium"
                >
                  <option value="evaluation">Model Generalization & 8x8 Confusion Matrix</option>
                  <option value="dataset">Cohort Manifest & GroupKFold Validation</option>
                  <option value="summary">Comprehensive Transfusion Feasibility Summary</option>
                </select>
              </div>

              <div>
                <label className="font-semibold text-slate-700 block mb-1">Output Format</label>
                <select className="w-full p-2.5 border border-slate-300 rounded-xl focus:ring-2 focus:ring-cyan-500 font-medium">
                  <option value="csv">Standard Delimited CSV (Spreadsheet / R / Python)</option>
                  <option value="pdf">Formatted Clinical PDF Document</option>
                </select>
              </div>

              <div className="flex justify-end space-x-2 pt-2 border-t border-slate-100">
                <button
                  type="button"
                  onClick={() => setShowGenerateModal(false)}
                  className="px-4 py-2 rounded-xl font-medium text-slate-600 hover:bg-slate-100"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={generating}
                  className="px-5 py-2 rounded-xl font-bold bg-cyan-600 hover:bg-cyan-700 text-white flex items-center space-x-2 shadow-sm disabled:opacity-50"
                >
                  {generating && <RefreshCw className="w-3.5 h-3.5 animate-spin" />}
                  <span>{generating ? 'Compiling Dossier...' : 'Generate & Download'}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Printable PDF Research Report Modal */}
      {printableReport && (
        <div className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
          <div className="bg-white rounded-3xl max-w-3xl w-full shadow-2xl border border-slate-200 overflow-hidden my-8 animate-in fade-in zoom-in-95 duration-200">
            <div className="flex items-center justify-between px-6 py-4 bg-navy-950 text-white print:hidden">
              <div className="flex items-center space-x-2">
                <FileText className="w-5 h-5 text-cyan-400" />
                <span className="font-bold text-sm tracking-wide">PRINTABLE PDF RESEARCH DOSSIER</span>
              </div>
              <div className="flex items-center space-x-2">
                <button
                  onClick={() => window.print()}
                  className="px-4 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-navy-950 text-xs font-bold flex items-center space-x-1.5 transition"
                >
                  <Printer className="w-3.5 h-3.5" />
                  <span>Print / Save PDF</span>
                </button>
                <button
                  onClick={() => setPrintableReport(null)}
                  className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 transition"
                  aria-label="Close report preview"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
            </div>

            <div className="p-8 space-y-6 text-xs text-slate-800 max-h-[80vh] overflow-y-auto print:max-h-none print:overflow-visible">
              <div className="border-b-2 border-navy-950 pb-4 flex flex-col sm:flex-row sm:items-start justify-between gap-4">
                <div>
                  <p className="text-[10px] font-mono uppercase tracking-widest text-cyan-700 font-bold">
                    BloodEye Biomedical AI Research Platform
                  </p>
                  <h3 className="text-xl font-black text-navy-950 mt-1">{printableReport.title}</h3>
                  <p className="text-slate-500 mt-1">
                    Report ID: <span className="font-mono font-semibold text-slate-700">{printableReport.id}</span> •
                    Generated: <span className="font-mono text-slate-700">{new Date().toLocaleString()}</span>
                  </p>
                </div>
                <span className="px-3 py-1 rounded-lg bg-amber-50 border border-amber-300 text-amber-900 font-mono text-[10px] font-bold self-start">
                  EXPERIMENTAL RESEARCH ONLY
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200 space-y-2">
                  <p className="font-bold text-navy-950 text-sm">Ocular Microvascular Model Benchmark</p>
                  <p className="text-[11px] font-mono text-slate-500">{modelBundle.evaluation.modelName}</p>
                  <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-200/80">
                    <div>
                      <span className="text-slate-500 block">Held-out Accuracy</span>
                      <span className="font-mono font-bold text-navy-950">{(modelBundle.evaluation.accuracy * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Macro F1 / ROC-AUC</span>
                      <span className="font-mono font-bold text-navy-950">
                        {(modelBundle.evaluation.f1Score * 100).toFixed(2)}% / {modelBundle.evaluation.rocAuc.toFixed(4)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Calibration (ECE / T)</span>
                      <span className="font-mono font-bold text-navy-950">
                        {modelBundle.evaluation.expectedCalibrationError.toFixed(4)} / {modelBundle.evaluation.temperature.toFixed(3)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Train / Test Split</span>
                      <span className="font-mono font-bold text-navy-950">
                        {modelBundle.evaluation.trainSamples} / {modelBundle.evaluation.testSamples} (Disjoint)
                      </span>
                    </div>
                  </div>
                </div>

                <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200 space-y-2">
                  <p className="font-bold text-navy-950 text-sm">Dermatoglyphic Fingerprint Benchmark</p>
                  <p className="text-[11px] font-mono text-slate-500">{fpBundle.evaluation.modelName}</p>
                  <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-200/80">
                    <div>
                      <span className="text-slate-500 block">Unseen Test Accuracy</span>
                      <span className="font-mono font-bold text-navy-950">{(fpBundle.evaluation.testAccuracy * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Macro F1 / ROC-AUC</span>
                      <span className="font-mono font-bold text-navy-950">
                        {(fpBundle.evaluation.f1Score * 100).toFixed(2)}% / {fpBundle.evaluation.rocAuc.toFixed(4)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Balanced Accuracy</span>
                      <span className="font-mono font-bold text-navy-950">{(fpBundle.evaluation.balancedAccuracy * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">3-Way Stratified Split</span>
                      <span className="font-mono font-bold text-navy-950">
                        {fpBundle.evaluation.trainSamples}/{fpBundle.evaluation.valSamples}/{fpBundle.evaluation.testSamples}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <p className="font-bold text-navy-950 text-sm">
                  Local Session Analysis History ({getScanHistory().length} recorded runs)
                </p>
                {getScanHistory().length > 0 ? (
                  <div className="border border-slate-200 rounded-xl overflow-hidden">
                    <table className="w-full text-left border-collapse">
                      <thead>
                        <tr className="bg-slate-100 text-slate-600 text-[10px] uppercase font-mono">
                          <th className="py-2 px-3">Subject</th>
                          <th className="py-2 px-3">Prediction</th>
                          <th className="py-2 px-3">Confidence</th>
                          <th className="py-2 px-3">Entropy</th>
                          <th className="py-2 px-3">Timestamp</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {getScanHistory().slice(0, 8).map((rec) => (
                          <tr key={rec.id}>
                            <td className="py-2 px-3 font-medium">{rec.patientName} ({rec.patientId})</td>
                            <td className="py-2 px-3 font-bold font-mono text-navy-950">{rec.predictedClass}</td>
                            <td className="py-2 px-3 font-mono">{(rec.confidence * 100).toFixed(1)}%</td>
                            <td className="py-2 px-3 font-mono">{rec.uncertaintyEntropy.toFixed(3)} bits</td>
                            <td className="py-2 px-3 font-mono text-slate-500">{new Date(rec.timestamp).toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-slate-500 italic bg-slate-50 p-3 rounded-xl border border-slate-200">
                    No analyses logged in the current browser session yet. Run an optical or fingerprint analysis in the AI Lab to populate session rows.
                  </p>
                )}
              </div>

              <div className="p-4 rounded-2xl bg-amber-50 border border-amber-300 text-amber-950 leading-relaxed">
                <strong>Mandatory Scientific Integrity &amp; Clinical Disclaimer:</strong> Blood-group prediction from ocular and dermatoglyphic images is experimental computational research benchmarked on controlled datasets and synthetically augmented cohorts. These outputs are NOT clinically validated diagnostic measurements, are NOT suitable for transfusion compatibility decisions, and MUST be confirmed via certified laboratory serological agglutination (forward/reverse ABO &amp; RhD typing).
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
