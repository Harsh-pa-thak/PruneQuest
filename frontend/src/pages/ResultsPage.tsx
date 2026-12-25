import React, { Suspense, useState, useEffect, useRef } from 'react';
import {
  CheckCircle2,
  Copy,
  Download,
  ArrowRight,
  RotateCcw,
  AlertCircle,
  Trash2,
} from 'lucide-react';
import { RunDetailItem, RunArtifactsResponse, FrontierCheckpoint } from '../types';
import {
  fetchRunDetails,
  fetchRunReport,
  fetchRunArtifacts,
  fetchRunFrontier,
  exportFrontierCheckpoint,
  resumeRun,
  deleteRun,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';

const ReportMarkdown = React.lazy(() => import('../components/ReportMarkdown'));

interface ResultsPageProps {
  runId: string;
  onNavigate: (tab: string, runId?: string) => void;
}

export const ResultsPage: React.FC<ResultsPageProps> = ({ runId, onNavigate }) => {
  const [details, setDetails] = useState<RunDetailItem | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState<boolean>(false);
  const [copiedPath, setCopiedPath] = useState<boolean>(false);
  const [reportMarkdown, setReportMarkdown] = useState<string | null>(null);
  const [showMarkdownModal, setShowMarkdownModal] = useState<boolean>(false);
  const [artifacts, setArtifacts] = useState<RunArtifactsResponse | null>(null);
  const [frontier, setFrontier] = useState<FrontierCheckpoint[]>([]);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportingId, setExportingId] = useState<string | null>(null);
  const [activeArtifactTab, setActiveArtifactTab] = useState<'config' | 'history' | 'pareto'>('config');
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const pageSignal = useRef<AbortSignal | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    pageSignal.current = signal;

    fetchRunDetails(runId, signal)
      .then((data) => {
        if (!signal.aborted) setDetails(data);
      })
      .catch((err) => {
        if (!signal.aborted) setError(err.message);
      })
      .finally(() => {
        if (!signal.aborted) setLoading(false);
      });

    fetchRunReport(runId, signal)
      .then((data) => {
        if (!signal.aborted) setReportMarkdown(data.summary_markdown);
      })
      .catch(() => {});

    fetchRunArtifacts(runId, signal)
      .then((data) => {
        if (!signal.aborted) {
          setArtifacts(data);
          if (data.resolved_config_yaml) {
            setActiveArtifactTab('config');
          } else if (data.history_csv) {
            setActiveArtifactTab('history');
          } else if (data.pareto_frontier_json) {
            setActiveArtifactTab('pareto');
          }
        }
      })
      .catch(() => {});

    fetchRunFrontier(runId, signal)
      .then((data) => {
        if (!signal.aborted) setFrontier(data.frontier || []);
      })
      .catch(() => {});

    return () => controller.abort();
  }, [runId]);

  const bestCheckpointPath = details?.best_checkpoint;

  const pythonSnippet = bestCheckpointPath ? `from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint_path = ${JSON.stringify(bestCheckpointPath)}
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint_path,
    device_map="auto",
    torch_dtype="auto"
)
` : '';

  const handleCopySnippet = () => {
    if (!navigator.clipboard?.writeText) {
      setActionError('Clipboard access is unavailable in this browser context.');
      return;
    }
    navigator.clipboard
      .writeText(pythonSnippet)
      .then(() => {
        setCopiedSnippet(true);
        setTimeout(() => setCopiedSnippet(false), 2000);
      })
      .catch((e: any) => {
        setActionError(`Could not copy snippet: ${e?.message || 'clipboard permission denied'}`);
      });
  };

  const handleCopyPath = () => {
    if (!bestCheckpointPath) return;
    if (!navigator.clipboard?.writeText) {
      setActionError('Clipboard access is unavailable in this browser context.');
      return;
    }
    navigator.clipboard
      .writeText(bestCheckpointPath)
      .then(() => {
        setCopiedPath(true);
        setTimeout(() => setCopiedPath(false), 2000);
      })
      .catch((e: any) => {
        setActionError(`Could not copy path: ${e?.message || 'clipboard permission denied'}`);
      });
  };

  const handleDownloadReport = () => {
    if (!reportMarkdown) return;
    const blob = new Blob([reportMarkdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `prunequest_summary_${runId}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleResume = async () => {
    const signal = pageSignal.current;
    setActionError(null);
    try {
      const res = await resumeRun(runId);
      if (!signal?.aborted) onNavigate('running', res.run_id);
    } catch (e: any) {
      if (!signal?.aborted) setActionError(`Could not resume: ${e.message}`);
    }
  };

  const handleDelete = async () => {
    setDeleting(true);
    setActionError(null);
    try {
      await deleteRun(runId);
      onNavigate('library');
    } catch (e: any) {
      setActionError(`Could not delete run: ${e.message}`);
      setConfirmDelete(false);
    } finally {
      setDeleting(false);
    }
  };

  const handleExportFrontier = async (iterationId: string) => {
    setExportingId(iterationId);
    setExportStatus(null);
    setActionError(null);
    try {
      const res = await exportFrontierCheckpoint(runId, iterationId);
      setExportStatus(`Exported ${iterationId} to ${res.output_dir}`);
    } catch (e: any) {
      setActionError(`Frontier export failed: ${e.message}`);
    } finally {
      setExportingId(null);
    }
  };

  if (loading) {
    return (
      <div className="text-center py-24">
        <span className="w-6 h-6 border-2 border-sage-600 border-t-transparent rounded-full animate-spin inline-block" />
        <p className="text-xs text-stone-500 mt-2">Loading optimization results...</p>
      </div>
    );
  }

  if (error || !details) {
    return (
      <div className="bg-rose-50 border border-rose-200 rounded-2xl p-8 text-center max-w-lg mx-auto">
        <AlertCircle className="w-8 h-8 text-rose-500 mx-auto mb-2" />
        <h2 className="text-base font-bold text-rose-900">Run Not Found</h2>
        <p className="text-xs text-rose-700 mt-1">{error || 'Could not find details for this run.'}</p>
        <button
          onClick={() => onNavigate('library')}
          className="mt-4 bg-white border border-rose-200 text-rose-800 text-xs font-semibold px-4 py-2 rounded-xl"
        >
          Return to Library
        </button>
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto space-y-8">
      {actionError && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center justify-between">
          <span>{actionError}</span>
          <button onClick={() => setActionError(null)} className="font-semibold underline ml-4">Dismiss</button>
        </div>
      )}
      {/* Hero Completion Card */}
      <div className="bg-white border border-surface-border rounded-2xl p-8 shadow-sm space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <StatusBadge status={details.status} />
              {details.reload_verified && (
                <span className="inline-flex items-center gap-1 bg-emerald-50 text-emerald-800 border border-emerald-200 px-2.5 py-0.5 rounded-full text-xs font-semibold">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  Reload Verified
                </span>
              )}
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
              {details.model_id}
            </h1>
            <p className="text-xs text-stone-500 mt-1">
              Pruned with <span className="font-semibold capitalize">{details.strategy}</span> on{' '}
              <span className="font-semibold">{details.benchmark}</span> benchmark
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            {!confirmDelete ? (
              <button
                onClick={() => setConfirmDelete(true)}
                className="inline-flex items-center gap-1.5 bg-rose-50 hover:bg-rose-100 text-rose-800 border border-rose-200 text-xs font-semibold px-3 py-2 rounded-xl transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete Run</span>
              </button>
            ) : (
              <div className="inline-flex items-center gap-2 bg-rose-50 border border-rose-200 rounded-xl px-3 py-1.5">
                <span className="text-xs font-medium text-rose-900">Delete run?</span>
                <button
                  onClick={handleDelete}
                  disabled={deleting}
                  className="bg-rose-700 hover:bg-rose-800 text-white text-xs font-semibold px-2.5 py-1 rounded-lg disabled:opacity-50"
                >
                  {deleting ? 'Deleting...' : 'Confirm'}
                </button>
                <button
                  onClick={() => setConfirmDelete(false)}
                  disabled={deleting}
                  className="bg-white text-stone-700 border border-stone-200 text-xs font-semibold px-2 py-1 rounded-lg"
                >
                  Cancel
                </button>
              </div>
            )}
            {details.resumable && (
              <button
                onClick={handleResume}
                className="inline-flex items-center gap-1.5 bg-amber-50 hover:bg-amber-100 text-amber-900 border border-amber-200 text-xs font-semibold px-3.5 py-2 rounded-xl transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Resume Search</span>
              </button>
            )}
            {reportMarkdown && (
              <button
                onClick={handleDownloadReport}
                className="inline-flex items-center gap-1.5 bg-surface-100 hover:bg-surface-200 text-stone-700 border border-surface-border text-xs font-semibold px-3.5 py-2 rounded-xl transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Summary Report</span>
              </button>
            )}
            <button
              onClick={() => onNavigate('new')}
              className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl shadow-sm transition-colors"
            >
              <span>Optimize Another</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 4 Primary KPI Metrics */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2">
          <div className="bg-surface-50 border border-surface-border rounded-xl p-4">
            <span className="text-stone-400 text-xs uppercase font-medium block">
              Parameter Reduction
            </span>
            <div className="text-2xl font-extrabold text-stone-900 mt-0.5">
              -{details.compression_pct.toFixed(1)}%
            </div>
            <p className="text-[11px] text-stone-500 mt-1">
              {(details.original_parameters / 1e9).toFixed(2)}B →{' '}
              {(details.final_parameters / 1e9).toFixed(2)}B
            </p>
          </div>

          <div className="bg-surface-50 border border-surface-border rounded-xl p-4">
            <span className="text-stone-400 text-xs uppercase font-medium block">
              Accuracy Retention
            </span>
            <div className="text-2xl font-extrabold text-stone-900 mt-0.5">
              {details.accuracy_retention_pct.toFixed(1)}%
            </div>
            <p className="text-[11px] text-stone-500 mt-1">
              Target: ≥ {details.retention_target_pct.toFixed(1)}%
            </p>
          </div>

          <div className="bg-surface-50 border border-surface-border rounded-xl p-4">
            <span className="text-stone-400 text-xs uppercase font-medium block">
              Benchmark Accuracy
            </span>
            <div className="text-2xl font-extrabold text-stone-900 mt-0.5">
              {(details.final_accuracy * 100).toFixed(1)}%
            </div>
            <p className="text-[11px] text-stone-500 mt-1">
              Baseline: {(details.baseline_accuracy * 100).toFixed(1)}%
            </p>
          </div>

          <div className="bg-surface-50 border border-surface-border rounded-xl p-4">
            <span className="text-stone-400 text-xs uppercase font-medium block">
              Execution Time
            </span>
            <div className="text-2xl font-extrabold text-stone-900 mt-0.5">
              {details.elapsed_time_sec < 60
                ? `${details.elapsed_time_sec.toFixed(0)}s`
                : `${(details.elapsed_time_sec / 60).toFixed(1)}m`}
            </div>
            <p className="text-[11px] text-stone-500 mt-1">Device: {details.device}</p>
          </div>
        </div>
      </div>

      {/* Deployment & Checkpoint Card */}
      {bestCheckpointPath ? (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-stone-900">Verified Hugging Face Checkpoint</h2>
              <p className="text-xs text-stone-500">
                Directly loadable with AutoModelForCausalLM without custom code
              </p>
            </div>
            <button
              onClick={handleCopyPath}
              className="inline-flex items-center gap-1.5 text-xs text-sage-800 bg-sage-100 hover:bg-sage-200 px-3 py-1.5 rounded-lg font-medium transition-colors"
            >
              <Copy className="w-3.5 h-3.5" />
              <span>{copiedPath ? 'Path Copied!' : 'Copy Path'}</span>
            </button>
          </div>

          <div className="bg-surface-100 border border-surface-border rounded-xl p-3 font-mono text-xs text-stone-800 break-all select-all">
            {bestCheckpointPath}
          </div>

          {/* Python Snippet */}
          <div className="space-y-2 pt-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-stone-700">Python Loading Snippet</span>
              <button
                onClick={handleCopySnippet}
                className="text-xs text-sage-700 hover:text-sage-900 font-semibold inline-flex items-center gap-1"
              >
                <Copy className="w-3 h-3" />
                <span>{copiedSnippet ? 'Copied to Clipboard!' : 'Copy Snippet'}</span>
              </button>
            </div>
            <pre className="bg-stone-900 text-stone-100 p-4 rounded-xl text-xs font-mono overflow-x-auto leading-relaxed">
              {pythonSnippet}
            </pre>
          </div>
        </div>
      ) : (
        <p className="text-sm text-stone-600">No best checkpoint is available for this run.</p>
      )}

      {/* Pareto Frontier Checkpoints (#81) */}
      {frontier.length > 0 && (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-3 overflow-x-auto">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-stone-900">Pareto Frontier Checkpoints</h2>
            {exportStatus && <span className="text-xs text-emerald-700 font-semibold">{exportStatus}</span>}
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-surface-border text-stone-500">
                <th className="py-1.5 pr-3">Checkpoint</th>
                <th className="py-1.5 pr-3">Params</th>
                <th className="py-1.5 pr-3">Quality</th>
                <th className="py-1.5 pr-3">Retention</th>
                <th className="py-1.5 pr-3">Status</th>
                <th className="py-1.5">Action</th>
              </tr>
            </thead>
            <tbody>
              {frontier.map((pt) => (
                <tr key={pt.iteration_id} className="border-b border-surface-border/60">
                  <td className="py-2 pr-3 font-mono">{pt.iteration_id}</td>
                  <td className="py-2 pr-3 font-mono">{(pt.params / 1e6).toFixed(1)}M</td>
                  <td className="py-2 pr-3 font-mono">{(pt.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 pr-3 font-mono">{pt.accuracy_retention_pct.toFixed(1)}%</td>
                  <td className="py-2 pr-3">{pt.artifact_available ? 'Available' : 'Missing'}</td>
                  <td className="py-2">
                    <button
                      disabled={!pt.artifact_available || exportingId === pt.iteration_id}
                      onClick={() => handleExportFrontier(pt.iteration_id)}
                      className="bg-sage-700 hover:bg-sage-800 text-white px-2.5 py-1 rounded-lg font-semibold disabled:opacity-40"
                    >
                      {exportingId === pt.iteration_id ? 'Exporting...' : 'Export'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Inspectable Run Artifacts */}
      {artifacts && (artifacts.resolved_config_yaml || artifacts.history_csv || artifacts.pareto_frontier_json) && (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-bold text-stone-900">Inspectable Run Artifacts</h2>
            <div className="flex items-center gap-2">
              {artifacts.resolved_config_yaml && (
                <button
                  onClick={() => setActiveArtifactTab('config')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'config' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  resolved_config.yaml
                </button>
              )}
              {artifacts.history_csv && (
                <button
                  onClick={() => setActiveArtifactTab('history')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'history' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  history.csv
                </button>
              )}
              {artifacts.pareto_frontier_json && (
                <button
                  onClick={() => setActiveArtifactTab('pareto')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'pareto' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  pareto_frontier.json
                </button>
              )}
            </div>
          </div>
          <pre className="bg-surface-50 border border-surface-border rounded-xl p-4 text-xs font-mono text-stone-800 max-h-80 overflow-auto">
            {activeArtifactTab === 'config'
              ? artifacts.resolved_config_yaml || 'Not available'
              : activeArtifactTab === 'history'
                ? artifacts.history_csv || 'Not available'
                : artifacts.pareto_frontier_json || 'Not available'}
          </pre>
        </div>
      )}

      {/* Markdown Report Preview (if available) */}
      {reportMarkdown && (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-stone-900">Summary Report</h2>
            <button
              onClick={() => setShowMarkdownModal(!showMarkdownModal)}
              className="text-xs text-sage-700 font-semibold hover:text-sage-900"
            >
              {showMarkdownModal ? 'Hide Report Preview' : 'Show Report Preview'}
            </button>
          </div>
          {showMarkdownModal && (
            <Suspense fallback={<p className="text-xs text-stone-500">Loading report preview…</p>}>
              <ReportMarkdown source={reportMarkdown} />
            </Suspense>
          )}
        </div>
      )}
    </div>
  );
};
