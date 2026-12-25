import React, { useState, useEffect, useRef } from 'react';
import { DatasetPreview } from '../components/DatasetPreview';
import {
  Sparkles,
  ChevronDown,
  ChevronUp,
  AlertCircle,
  CheckCircle2,
  Sliders,
  ArrowRight,
} from 'lucide-react';
import {
  BenchmarkInfo,
  ModelInspectResult,
  PreflightResponse,
  StartOptimizationRequest,
} from '../types';
import {
  fetchBenchmarks,
  fetchPopularModels,
  fetchStrategySupport,
  inspectModel,
  runPreflight,
  startOptimization,
} from '../services/api';

interface NewOptimizationPageProps {
  onStartJob: (runId: string) => void;
}

export const NewOptimizationPage: React.FC<NewOptimizationPageProps> = ({ onStartJob }) => {
  // Form State
  const [modelId, setModelId] = useState<string>('Qwen/Qwen2.5-0.5B-Instruct');
  const [modelRevision, setModelRevision] = useState('');
  const [benchmarkSource, setBenchmarkSource] = useState<'native' | 'custom'>('native');
  const [benchmarkQuery, setBenchmarkQuery] = useState('');
  const [selectedBenchmark, setSelectedBenchmark] = useState<string>('gsm8k');
  const [customDataset, setCustomDataset] = useState<string>('');
  const [inputColumn, setInputColumn] = useState<string>('');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [validatedDataset, setValidatedDataset] = useState<string | null>(null);
  const [retention, setRetention] = useState<number>(0.99);
  const [preset, setPreset] = useState<string>('balanced');

  // Advanced Settings State
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [strategy, setStrategy] = useState<string>('auto');
  const [device, setDevice] = useState<string>('auto');
  const [batchSize, setBatchSize] = useState<number | undefined>(undefined);
  const [maxIterations, setMaxIterations] = useState<number | undefined>(undefined);
  const [outputDir, setOutputDir] = useState<string>('');
  const [calibrationDataset, setCalibrationDataset] = useState<string>('');
  const [metric, setMetric] = useState<string>('');
  const [customSplit, setCustomSplit] = useState<string>('');
  const nextConstraintIdRef = useRef<number>(1);
  const [extraConstraints, setExtraConstraints] = useState<
    Array<{ id: string; benchmark: string; retention: number; retentionInput: string }>
  >([]);

  // Catalog & Inspection State
  const [benchmarks, setBenchmarks] = useState<BenchmarkInfo[]>([]);
  const [strategySupport, setStrategySupport] = useState<Record<string, string[]>>({});
  const [popularModels, setPopularModels] = useState<any[]>([]);
  const [inspectingModel, setInspectingModel] = useState<boolean>(false);
  const [modelReport, setModelReport] = useState<ModelInspectResult | null>(null);

  // Preflight Planning State
  const [preflightPlan, setPreflightPlan] = useState<PreflightResponse | null>(null);
  const [preflightError, setPreflightError] = useState<string | null>(null);
  const [preflightLoading, setPreflightLoading] = useState<boolean>(false);
  const [starting, setStarting] = useState<boolean>(false);
  const [startError, setStartError] = useState<string | null>(null);

  // Initial Data Fetch
  useEffect(() => {
    fetchBenchmarks().then(setBenchmarks).catch(console.error);
    fetchPopularModels().then(setPopularModels).catch(console.error);
    fetchStrategySupport().then(setStrategySupport).catch(console.error);
  }, []);

  // Inspect model when modelId changes (debounced)
  useEffect(() => {
    const model = modelId.trim();
    setModelReport(null);
    setInspectingModel(Boolean(model));
    if (!model) return;

    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const report = await inspectModel(model, controller.signal, modelRevision.trim() || undefined);
        if (!controller.signal.aborted) setModelReport(report);
      } catch (e: any) {
        if (!controller.signal.aborted) {
          setModelReport({
            model_id: model,
            supported: false,
            architecture: 'unknown',
            tier: 'LEVEL_0',
            error: e.message,
          });
        }
      } finally {
        if (!controller.signal.aborted) setInspectingModel(false);
      }
    }, 400);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [modelId, modelRevision]);

  // Run Preflight Plan when primary configuration changes
  useEffect(() => {
    const hasInputs = Boolean(modelId.trim()) &&
      (benchmarkSource === 'native' || Boolean(customDataset.trim()));
    setPreflightPlan(null);
    setPreflightError(null);
    setPreflightLoading(hasInputs);
    if (!hasInputs) return;

    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const req: StartOptimizationRequest = {
          model_id: modelId.trim(),
          benchmark: benchmarkSource === 'native' ? selectedBenchmark : undefined,
          dataset: benchmarkSource === 'custom' ? customDataset.trim() : undefined,
          input_column: inputColumn.trim() || undefined,
          target_column: targetColumn.trim() || undefined,
          retain: retention,
          preset,
          strategy,
          device,
          output_dir: outputDir.trim() || undefined,
          batch_size: batchSize,
          max_iterations: maxIterations,
          calibration_dataset: calibrationDataset.trim() || undefined,
          metric: metric.trim() || undefined,
          split: customSplit.trim() || undefined,
          model_revision: modelRevision.trim() || undefined,
          benchmark_constraints:
          extraConstraints.length > 0
            ? extraConstraints.map(({ benchmark, retention: r }) => ({ benchmark, retention: r }))
            : undefined,
        };
        const plan = await runPreflight(req, controller.signal);
        if (!controller.signal.aborted) {
          setPreflightPlan(plan);
          setPreflightError(null);
        }
      } catch (e: any) {
        if (!controller.signal.aborted) {
          setPreflightPlan(null);
          setPreflightError(e.message || 'Preflight validation failed.');
        }
      } finally {
        if (!controller.signal.aborted) setPreflightLoading(false);
      }
    }, 500);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    modelId,
    benchmarkSource,
    selectedBenchmark,
    customDataset,
    inputColumn,
    targetColumn,
    retention,
    preset,
    strategy,
    device,
    batchSize,
    maxIterations,
    outputDir,
    calibrationDataset,
    metric,
    customSplit,
    modelRevision,
    extraConstraints,
  ]);

  const handleStartOptimization = async () => {
    setStarting(true);
    setStartError(null);
    try {
      const req: StartOptimizationRequest = {
        model_id: modelId.trim(),
        benchmark: benchmarkSource === 'native' ? selectedBenchmark : undefined,
        dataset: benchmarkSource === 'custom' ? customDataset.trim() : undefined,
        input_column: inputColumn.trim() || undefined,
        target_column: targetColumn.trim() || undefined,
        retain: retention,
        preset,
        strategy,
        device,
        output_dir: outputDir.trim() || undefined,
        batch_size: batchSize,
        max_iterations: maxIterations,
        calibration_dataset: calibrationDataset.trim() || undefined,
        metric: metric.trim() || undefined,
        split: customSplit.trim() || undefined,
        model_revision: modelRevision.trim() || undefined,
        benchmark_constraints:
          extraConstraints.length > 0
            ? extraConstraints.map(({ benchmark, retention: r }) => ({ benchmark, retention: r }))
            : undefined,
      };
      const res = await startOptimization(req);
      onStartJob(res.run_id);
    } catch (e: any) {
      setStartError(e.message || 'Failed to start optimization');
      setStarting(false);
    }
  };

  const needsLmEval = benchmarks.some((b) => b.requires_extra === 'eval' && b.available === false);
  const query = benchmarkQuery.trim().toLowerCase();
  const visibleBenchmarks = benchmarks.filter((benchmark) =>
    [benchmark.name, benchmark.category, benchmark.description].some((value) =>
      value?.toLowerCase().includes(query)
    )
  );

  const datasetKey = JSON.stringify([customDataset.trim(), inputColumn.trim(), targetColumn.trim()]);
  const customDatasetReady = validatedDataset === datasetKey;

  const isFormValid =
    modelId.trim().length > 0 &&
    (benchmarkSource === 'native' || customDatasetReady) &&
    !preflightError &&
    (!preflightPlan || preflightPlan.valid);

  return (
    <div className="max-w-4xl mx-auto space-y-8">
      {/* Header */}
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
          New Optimization
        </h1>
        <p className="text-sm text-stone-500 mt-1">
          Configure an autonomous pruning run. PruneQuest automatically handles profiling, candidate
          screening, iterative pruning, and export reload validation.
        </p>
      </div>

      {startError && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-xl p-4 text-sm flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-rose-500 flex-shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold">Unable to start optimization:</span> {startError}
          </div>
        </div>
      )}

      <div className="bg-white border border-surface-border rounded-2xl p-6 sm:p-8 shadow-sm space-y-8">
        {/* Step 1: Model Selection */}
        <div className="space-y-3">
          <label className="block text-sm font-bold text-stone-900">
            1. Target Hugging Face Model
          </label>
          <div className="relative">
            <input
              type="text"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              placeholder="e.g. Qwen/Qwen2.5-0.5B-Instruct or meta-llama/Llama-3.2-1B-Instruct"
              className="w-full px-4 py-2.5 rounded-xl border border-surface-border bg-surface-50 focus:bg-white focus:outline-none focus:ring-2 focus:ring-sage-500 text-stone-900 text-sm font-mono"
            />
            {inspectingModel && (
              <span className="absolute right-3 top-3 text-xs text-stone-400 animate-pulse">
                Inspecting architecture...
              </span>
            )}
          </div>

          <label className="block text-xs font-semibold text-stone-700">
            Model revision for inspection (optional)
            <input
              type="text"
              value={modelRevision}
              onChange={(event) => setModelRevision(event.target.value)}
              placeholder="Commit SHA or tag"
              className="mt-1 block w-full rounded-lg border border-surface-border bg-white px-3 py-2 font-mono text-sm"
            />
          </label>

          {/* Quick Popular Model Chips */}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs text-stone-400">Popular:</span>
            {popularModels.map((m) => (
              <button
                key={m.model_id}
                type="button"
                onClick={() => setModelId(m.model_id)}
                className={`text-xs px-2.5 py-1 rounded-lg border transition-colors ${
                  modelId === m.model_id
                    ? 'bg-sage-100 border-sage-300 text-sage-900 font-medium'
                    : 'bg-surface-100 border-surface-border text-stone-600 hover:bg-surface-200'
                }`}
              >
                {m.name} ({m.params})
              </button>
            ))}
          </div>

          {/* Architecture Inspection Feedback Card */}
          {modelReport && (
            <div
              className={`p-3.5 rounded-xl border text-xs flex items-center justify-between gap-4 ${
                modelReport.supported
                  ? 'bg-emerald-50/60 border-emerald-200 text-emerald-900'
                  : 'bg-amber-50/60 border-amber-200 text-amber-900'
              }`}
            >
              <div className="flex items-center gap-2.5">
                {modelReport.supported ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 flex-shrink-0" />
                ) : (
                  <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0" />
                )}
                <div>
                  <span className="font-semibold capitalize">
                    {modelReport.architecture} architecture
                  </span>{' '}
                  • {modelReport.tier}
                  {modelReport.revision && <span className="ml-1 font-mono">({modelReport.revision})</span>}
                  {modelReport.error && <p className="mt-1 break-words">{modelReport.error}</p>}
                  {modelReport.estimated_params != null && modelReport.estimated_params > 0 && (
                    <span className="ml-1 text-stone-600">
                      (~{(modelReport.estimated_params / 1e9).toFixed(2)}B params, ~
                      {modelReport.estimated_weights_gb} GB weights)
                    </span>
                  )}
                </div>
              </div>
              <span
                className={`font-semibold px-2 py-0.5 rounded text-[11px] ${
                  modelReport.supported
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-amber-100 text-amber-800'
                }`}
              >
                {modelReport.supported ? 'Supported' : 'Experimental / Untested'}
              </span>
            </div>
          )}
        </div>

        {/* Step 2: Benchmark or Custom Dataset */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <label className="block text-sm font-bold text-stone-900">
              2. Evaluation Benchmark / Dataset
            </label>
            <div className="inline-flex rounded-lg border border-surface-border p-0.5 bg-surface-100 text-xs">
              <button
                type="button"
                onClick={() => { setBenchmarkSource('native'); setValidatedDataset(null); }}
                className={`px-3 py-1 rounded-md font-medium transition-colors ${
                  benchmarkSource === 'native'
                    ? 'bg-white text-stone-900 shadow-sm'
                    : 'text-stone-500 hover:text-stone-900'
                }`}
              >
                Catalog Benchmark
              </button>
              <button
                type="button"
                onClick={() => setBenchmarkSource('custom')}
                className={`px-3 py-1 rounded-md font-medium transition-colors ${
                  benchmarkSource === 'custom'
                    ? 'bg-white text-stone-900 shadow-sm'
                    : 'text-stone-500 hover:text-stone-900'
                }`}
              >
                Custom Dataset
              </button>
            </div>
          </div>

          {benchmarkSource === 'native' ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-end justify-between gap-2">
                <label className="block text-xs font-semibold text-stone-700">
                  Find a benchmark
                  <input type="search" value={benchmarkQuery} onChange={(event) => setBenchmarkQuery(event.target.value)}
                    placeholder="Search by name or category"
                    className="mt-1 block w-full rounded-lg border border-surface-border bg-white px-3 py-2 text-sm font-normal" />
                </label>
                <p className="text-xs text-stone-600" role="status">
                  {visibleBenchmarks.length} of {benchmarks.length} benchmarks · Selected: {selectedBenchmark}
                </p>
              </div>
              {needsLmEval && (
                <p id="lm-eval-hint" className="text-xs text-stone-700">
                  To enable LM Eval benchmarks, run <code>pip install &quot;prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git&quot;</code> (or <code>pip install -e &quot;.[eval]&quot;</code> from a checkout) in
                  the environment running Studio, then restart Studio.
                </p>
              )}
              {visibleBenchmarks.length === 0 && (
                <p className="text-xs text-stone-600">{query ? 'No benchmarks match your search.' : 'No catalog benchmarks available.'}</p>
              )}
              <fieldset className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <legend className="sr-only">Catalog benchmark</legend>
                {visibleBenchmarks.map((b) => (
                  <label
                    key={b.name}
                    className={`block p-3.5 rounded-xl border transition-all focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-sage-700 ${
                      b.available === false
                        ? 'border-surface-border bg-surface-100 cursor-not-allowed'
                        : selectedBenchmark === b.name
                          ? 'cursor-pointer border-sage-500 bg-sage-50/60 ring-2 ring-sage-500/20'
                          : 'cursor-pointer border-surface-border bg-surface-50 hover:bg-surface-100'
                    }`}
                  >
                    <input
                      type="radio"
                      name="benchmark"
                      value={b.name}
                      checked={selectedBenchmark === b.name}
                      disabled={b.available === false}
                      aria-describedby={b.available === false ? 'lm-eval-hint' : undefined}
                      onChange={() => setSelectedBenchmark(b.name)}
                      className="sr-only"
                    />
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-stone-900 text-sm">{b.name}</span>
                      {b.requires_extra === 'eval' && (
                        <span className="text-xs font-medium text-stone-700">
                          {b.available === false ? 'Unavailable · LM Eval extra required' : 'LM Eval'}
                        </span>
                      )}
                      {b.recommended && b.available !== false && (
                        <span className="text-[10px] font-bold uppercase tracking-wider bg-sage-200 text-sage-800 px-1.5 py-0.5 rounded">
                          Recommended
                        </span>
                      )}
                    </div>
                    {b.category && <p className="mt-1 text-[11px] font-medium capitalize text-sage-800">{b.category}</p>}
                    <p className="text-xs text-stone-500 mt-1 line-clamp-2">{b.description}</p>
                  </label>
                ))}
              </fieldset>
            </div>
          ) : (
            <div className="space-y-3 p-4 rounded-xl border border-surface-border bg-surface-50">
              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1">
                  Local File Path or Hugging Face Dataset ID
                </label>
                <input
                  type="text"
                  value={customDataset}
                  onChange={(e) => { setCustomDataset(e.target.value); setValidatedDataset(null); }}
                  placeholder="e.g. ./data/math.jsonl, data/test.parquet, or cais/mmlu"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white text-sm focus:outline-none focus:ring-2 focus:ring-sage-500"
                />
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="block font-medium text-stone-600 mb-1">
                    Input Column (Optional)
                  </label>
                  <input
                    type="text"
                    value={inputColumn}
                    onChange={(e) => { setInputColumn(e.target.value); setValidatedDataset(null); }}
                    placeholder="Auto-detected if empty"
                    className="w-full px-3 py-1.5 rounded-lg border border-surface-border bg-white"
                  />
                </div>
                <div>
                  <label className="block font-medium text-stone-600 mb-1">
                    Target Column (Optional)
                  </label>
                  <input
                    type="text"
                    value={targetColumn}
                    onChange={(e) => { setTargetColumn(e.target.value); setValidatedDataset(null); }}
                    placeholder="Auto-detected if empty"
                    className="w-full px-3 py-1.5 rounded-lg border border-surface-border bg-white"
                  />
                </div>
              </div>
              {customDataset.trim() && (
                <DatasetPreview
                  key={datasetKey}
                  onValidationChange={(valid) => setValidatedDataset(valid ? datasetKey : null)}
                  input={{
                    source: customDataset.trim(),
                    input_column: inputColumn.trim() || undefined,
                    target_column: targetColumn.trim() || undefined,
                  }}
                />
              )}
            </div>
          )}
        </div>

        {/* Step 3: Retention Constraint */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <label className="block text-sm font-bold text-stone-900">
              3. Minimum Performance Retention Constraint
            </label>
            <span className="text-sm font-mono font-bold text-sage-800 bg-sage-100 px-2 py-0.5 rounded">
              {(retention * 100).toFixed(1)}%
            </span>
          </div>
          <input
            type="range"
            min="0.80"
            max="1.0"
            step="0.005"
            value={retention}
            onChange={(e) => setRetention(parseFloat(e.target.value))}
            className="w-full accent-sage-700 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] text-stone-400">
            <span>80.0% (Aggressive Pruning)</span>
            <span>95.0% (High Compression)</span>
            <span className="text-sage-800 font-semibold">99.0% (Default Safe)</span>
            <span>100.0% (Zero Degradation)</span>
          </div>
        </div>

        {/* Step 4: Optimization Preset */}
        <fieldset className="space-y-3">
          <legend className="block text-sm font-bold text-stone-900">
            4. Compute & Search Budget Preset
          </legend>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {[
              {
                id: 'quick',
                name: 'Quick Check',
                desc: 'Fast screening and diagnostic pass. Best for sanity testing in under 5 minutes.',
              },
              {
                id: 'balanced',
                name: 'Balanced (Recommended)',
                desc: 'Optimal trade-off between search thoroughness and evaluation time.',
              },
              {
                id: 'thorough',
                name: 'Thorough Search',
                desc: 'Deep multi-step search with large acceptance verification budgets.',
              },
            ].map((p) => (
              <label
                key={p.id}
                className={`block p-3.5 rounded-xl border cursor-pointer transition-all focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-sage-700 ${
                  preset === p.id
                    ? 'border-sage-500 bg-sage-50/60 ring-2 ring-sage-500/20'
                    : 'border-surface-border bg-surface-50 hover:bg-surface-100'
                }`}
              >
                <input
                  type="radio"
                  name="preset"
                  value={p.id}
                  checked={preset === p.id}
                  onChange={() => setPreset(p.id)}
                  className="sr-only"
                />
                <div className="font-semibold text-stone-900 text-sm">{p.name}</div>
                <p className="text-xs text-stone-500 mt-1">{p.desc}</p>
              </label>
            ))}
          </div>
        </fieldset>

        {/* Step 5: Live Preflight Plan Card */}
        {preflightError && (
          <div className="bg-rose-50 border border-rose-200 rounded-xl p-4 text-xs text-rose-800">
            <span className="font-semibold">Preflight check failed:</span> {preflightError}
          </div>
        )}
        {preflightPlan && (
          <div className="bg-surface-100 border border-surface-border rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-sage-700" />
                <h3 className="text-xs font-bold uppercase tracking-wider text-stone-800">
                  Preflight Diagnostic Plan
                </h3>
                {preflightLoading && (
                  <span className="w-3 h-3 border-2 border-sage-600 border-t-transparent rounded-full animate-spin inline-block ml-1" />
                )}
              </div>
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded-full ${
                  preflightPlan.valid
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-rose-100 text-rose-800'
                }`}
              >
                {preflightPlan.valid ? 'Ready to Prune' : 'Configuration Issues'}
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="bg-white p-2.5 rounded-lg border border-surface-border">
                <span className="text-stone-400 block text-[10px] uppercase">Strategy</span>
                <span className="font-bold text-stone-900 uppercase">
                  {preflightPlan.strategy}
                </span>
              </div>
              <div className="bg-white p-2.5 rounded-lg border border-surface-border">
                <span className="text-stone-400 block text-[10px] uppercase">
                  {preflightPlan.device === 'cpu' ? 'Estimated RAM' : 'Estimated VRAM'}
                </span>
                <span className="font-bold text-stone-900">
                  {preflightPlan.estimated_peak_memory_gb.toFixed(1)} GB est. /{' '}
                  {preflightPlan.hardware_memory_gb.toFixed(1)} GB{' '}
                  {preflightPlan.device === 'cpu' ? 'RAM' : 'VRAM'}
                </span>
              </div>
              <div className="bg-white p-2.5 rounded-lg border border-surface-border">
                <span className="text-stone-400 block text-[10px] uppercase">Iterations</span>
                <span className="font-bold text-stone-900">{preflightPlan.max_iterations} max</span>
              </div>
              <div className="bg-white p-2.5 rounded-lg border border-surface-border">
                <span className="text-stone-400 block text-[10px] uppercase">Disk Check</span>
                <span className="font-bold text-stone-900">
                  {preflightPlan.disk_sufficient ? 'Sufficient' : 'Insufficient Space'}
                </span>
              </div>
            </div>

            {preflightPlan.warnings.length > 0 && (
              <div className="text-xs text-amber-800 bg-amber-50 p-2.5 rounded-lg border border-amber-200">
                <span className="font-semibold">Notice:</span> {preflightPlan.warnings.join(' • ')}
              </div>
            )}
            {preflightPlan.errors.length > 0 && (
              <div className="text-xs text-rose-800 bg-rose-50 p-2.5 rounded-lg border border-rose-200">
                <span className="font-semibold">Error:</span> {preflightPlan.errors.join(' • ')}
              </div>
            )}
          </div>
        )}

        {/* Collapsible Advanced Settings */}
        <div className="border-t border-surface-border pt-4">
          <button
            type="button"
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="flex items-center justify-between w-full text-xs font-semibold text-stone-600 hover:text-stone-900 py-1"
          >
            <span>Advanced Search Configuration (Optional)</span>
            {showAdvanced ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>

          {showAdvanced && (
            <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs pt-2">
              <div>
                <label htmlFor="pruning-strategy" className="block font-medium text-stone-700 mb-1">Pruning Strategy</label>
                <select
                  id="pruning-strategy"
                  aria-describedby={strategySupport[strategy] ? 'pruning-strategy-support' : undefined}
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                >
                  <option value="auto">Auto (Hardware & Architecture Guided)</option>
                  <option value="joint">Joint (JIPO Width + Depth)</option>
                  <option value="flap">FLAP (Width / Channel Pruning Only)</option>
                  <option value="block">Block (Depth / Layer Pruning Only)</option>
                </select>
                {strategySupport[strategy] && (
                  <p id="pruning-strategy-support" className="mt-2 leading-relaxed text-stone-600" aria-live="polite">
                    Supported model families: {strategySupport[strategy].join(', ')}
                  </p>
                )}
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Execution Device</label>
                <select
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                >
                  <option value="auto">Auto-detect best device</option>
                  <option value="cuda:0">cuda:0 (NVIDIA GPU)</option>
                  <option value="cpu">cpu (Inference fallback)</option>
                </select>
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">
                  Evaluation Batch Size
                </label>
                <input
                  type="number"
                  min="1"
                  value={batchSize ?? ''}
                  onChange={(e) => {
                    if (!e.target.value) {
                      setBatchSize(undefined);
                      return;
                    }
                    const parsed = Number.parseInt(e.target.value, 10);
                    setBatchSize(Number.isFinite(parsed) && parsed >= 1 ? parsed : undefined);
                  }}
                  placeholder="Auto (based on VRAM)"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Max Iterations</label>
                <input
                  type="number"
                  min="1"
                  value={maxIterations ?? ''}
                  onChange={(e) => {
                    if (!e.target.value) {
                      setMaxIterations(undefined);
                      return;
                    }
                    const parsed = Number.parseInt(e.target.value, 10);
                    setMaxIterations(Number.isFinite(parsed) && parsed >= 1 ? parsed : undefined);
                  }}
                  placeholder="Auto (based on preset)"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Calibration Dataset (Optional)</label>
                <input
                  type="text"
                  value={calibrationDataset}
                  onChange={(e) => setCalibrationDataset(e.target.value)}
                  placeholder="e.g. wikitext or path/to/calib.jsonl"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Evaluation Metric (Optional)</label>
                <input
                  type="text"
                  value={metric}
                  onChange={(e) => setMetric(e.target.value)}
                  placeholder="e.g. exact_match, math_verify, perplexity"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Dataset Split (Optional)</label>
                <input
                  type="text"
                  value={customSplit}
                  onChange={(e) => setCustomSplit(e.target.value)}
                  placeholder="e.g. validation, test, dev"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>

              <div className="sm:col-span-2 space-y-2 border-t border-surface-border pt-3">
                <div className="flex items-center justify-between">
                  <label className="font-medium text-stone-700">Additional Benchmark Retention Constraints (#82)</label>
                  <button
                    type="button"
                    onClick={() => {
                      const used = new Set([
                        ...(benchmarkSource === 'native' ? [selectedBenchmark] : []),
                        ...extraConstraints.map((item) => item.benchmark),
                      ]);
                      const candidates = [
                        'arc_challenge',
                        'hellaswag',
                        'mmlu',
                        'winogrande',
                        'gsm8k',
                        ...benchmarks.map((b) => b.name),
                      ];
                      const nextBenchmark = candidates.find((name) => !used.has(name)) ?? '';
                      const id = `constraint-${nextConstraintIdRef.current++}`;
                      setExtraConstraints([
                        ...extraConstraints,
                        { id, benchmark: nextBenchmark, retention: 0.95, retentionInput: '0.95' },
                      ]);
                    }}
                    className="text-sage-700 hover:text-sage-900 font-semibold"
                  >
                    + Add Constraint
                  </button>
                </div>
                {extraConstraints.map((c) => (
                  <div key={c.id} className="flex items-center gap-2">
                    <input
                      type="text"
                      value={c.benchmark}
                      onChange={(e) => {
                        setExtraConstraints((prev) =>
                          prev.map((item) =>
                            item.id === c.id ? { ...item, benchmark: e.target.value } : item
                          )
                        );
                      }}
                      placeholder="Benchmark name"
                      className="flex-1 px-3 py-1.5 rounded-lg border border-surface-border bg-white"
                    />
                    <input
                      type="number"
                      step="0.01"
                      min="0.5"
                      max="1.0"
                      value={c.retentionInput}
                      onChange={(e) => {
                        const raw = e.target.value;
                        const parsed = Number.parseFloat(raw);
                        setExtraConstraints((prev) =>
                          prev.map((item) =>
                            item.id === c.id
                              ? {
                                  ...item,
                                  retentionInput: raw,
                                  retention:
                                    Number.isFinite(parsed) && parsed > 0 && parsed <= 1
                                      ? parsed
                                      : item.retention,
                                }
                              : item
                          )
                        );
                      }}
                      onBlur={() => {
                        setExtraConstraints((prev) =>
                          prev.map((item) => {
                            if (item.id !== c.id) return item;
                            const parsed = Number.parseFloat(item.retentionInput);
                            return Number.isFinite(parsed) && parsed > 0 && parsed <= 1
                              ? item
                              : { ...item, retentionInput: String(item.retention) };
                          })
                        );
                      }}
                      className="w-24 px-3 py-1.5 rounded-lg border border-surface-border bg-white"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        setExtraConstraints((prev) => prev.filter((item) => item.id !== c.id))
                      }
                      className="text-rose-600 font-semibold px-2"
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </div>

              <div>
                <label className="block font-medium text-stone-700 mb-1">Output Directory</label>
                <input
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder="Auto (e.g. runs/model_timestamp)"
                  className="w-full px-3 py-2 rounded-lg border border-surface-border bg-white"
                />
              </div>
            </div>
          )}
        </div>

        {/* Start Button */}
        <div className="pt-2">
          {benchmarkSource === 'custom' && !customDatasetReady && (
            <p className="mb-2 text-xs text-stone-600">Validate the custom dataset to start optimization.</p>
          )}
          <button
            type="button"
            disabled={!isFormValid || starting}
            onClick={handleStartOptimization}
            className={`w-full py-3.5 rounded-xl font-bold text-sm flex items-center justify-center gap-2 shadow-sm transition-all ${
              isFormValid && !starting
                ? 'bg-sage-700 hover:bg-sage-800 text-white hover:shadow-md cursor-pointer'
                : 'bg-stone-200 text-stone-400 cursor-not-allowed'
            }`}
          >
            {starting ? (
              <>
                <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                <span>Initializing Worker...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                <span>Start Optimization</span>
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
