import { useEffect, useRef, useState } from 'react';
import { inspectDataset, previewDataset, validateDataset } from '../services/api';
import { DatasetInput, DatasetInspectResult, DatasetPreviewSample, DatasetValidationResult } from '../types';

interface DatasetPreviewProps {
  input: DatasetInput;
  onValidationChange: (valid: boolean) => void;
}

export function DatasetPreview({ input, onValidationChange }: DatasetPreviewProps) {
  const request = useRef<AbortController | null>(null);
  const [inspection, setInspection] = useState<DatasetInspectResult | null>(null);
  const [samples, setSamples] = useState<DatasetPreviewSample[]>([]);
  const [validation, setValidation] = useState<DatasetValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  async function loadPreview() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setInspection(null);
    setValidation(null);
    setValidationError(null);
    onValidationChange(false);
    setSamples([]);
    setError(null);
    setValidating(false);
    setLoading(true);

    const [report, preview] = await Promise.allSettled([
      inspectDataset(input, controller.signal),
      previewDataset(input, controller.signal),
    ]);

    if (controller.signal.aborted) return;
    if (report.status === 'fulfilled') setInspection(report.value);
    if (preview.status === 'fulfilled') setSamples(preview.value);
    const failures = [report, preview].filter((result) => result.status === 'rejected');
    if (failures.length) {
      setError([...new Set(failures.map((result) => String(result.reason?.message ?? result.reason)))].join(' '));
    }
    setLoading(false);
  }

  async function runValidation() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setValidationError(null);
    setValidation(null);
    setLoading(false);
    setValidating(true);
    onValidationChange(false);
    try {
      const result = await validateDataset(input, controller.signal);
      if (controller.signal.aborted) return;
      setValidation(result);
      onValidationChange(result.valid);
    } catch (failure) {
      if (!controller.signal.aborted) {
        setValidationError(failure instanceof Error ? failure.message : String(failure));
      }
    } finally {
      if (!controller.signal.aborted) setValidating(false);
    }
  }

  return (
    <div className="space-y-3 border-t border-surface-border pt-3 text-xs">
      <button type="button" onClick={loadPreview} disabled={loading || validating}
        className="rounded-lg border border-surface-border bg-white px-3 py-2 font-semibold text-stone-700 disabled:opacity-60">
        {loading ? 'Inspecting dataset…' : 'Inspect and preview dataset'}
      </button>
      {error && <p role="alert" className="text-rose-800">{error}</p>}
      {inspection && (
        <div className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
          <h3 className="font-semibold text-stone-900">Dataset inspection</h3>
          <p>Task: {inspection.detected_task} · Source: {inspection.source_type}</p>
          <p>Columns: {inspection.schema_info.columns.join(', ') || 'Unavailable'}</p>
          <p>Input: {inspection.field_mapping.input_column ?? 'Unavailable'} · Target: {inspection.field_mapping.target_column ?? 'Unavailable'}</p>
          {inspection.warnings.length > 0 && (
            <ul className="list-disc space-y-1 pl-4 text-amber-900">
              {inspection.warnings.map((warning) => <li key={warning}>{warning}</li>)}
            </ul>
          )}
        </div>
      )}
      {samples.length > 0 && (
        <div className="space-y-2">
          <h3 className="font-semibold text-stone-900">Sample prompts and targets</h3>
          {samples.map((sample, index) => (
            <dl key={`${sample.id}-${index}`} className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
              <dt className="font-semibold">Prompt</dt>
              <dd className="whitespace-pre-wrap break-words">{sample.rendered_prompt}</dd>
              <dt className="font-semibold">Expected target</dt>
              <dd className="whitespace-pre-wrap break-words">{sample.target}</dd>
            </dl>
          ))}
        </div>
      )}
      {inspection && !samples.length && !error && <p>No sample prompts were returned.</p>}
      {inspection && (
        <button type="button" onClick={runValidation} disabled={loading || validating}
          className="rounded-lg bg-sage-700 px-3 py-2 font-semibold text-white disabled:opacity-60">
          {validating ? 'Validating dataset…' : 'Validate dataset'}
        </button>
      )}
      {validationError && <p role="alert" className="text-rose-800">{validationError}</p>}
      {validation && (
        <div role="status" className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
          <h3 className="font-semibold">{validation.valid ? 'Dataset ready' : 'Dataset needs changes'}</h3>
          {validation.valid && <p>Recommended scorer: {validation.summary.recommended_scorer}</p>}
          {Object.entries(validation.summary.partition_counts).length > 0 && (
            <p>{Object.entries(validation.summary.partition_counts).map(([split, total]) => `${split}: ${total}`).join(' · ')}</p>
          )}
          {validation.errors.length > 0 && (
            <ul className="list-disc pl-4 text-rose-800">
              {validation.errors.map((item, index) => <li key={index}>{item}</li>)}
            </ul>
          )}
          {validation.warnings.length > 0 && (
            <ul className="list-disc pl-4 text-amber-900">
              {validation.warnings.map((item, index) => <li key={index}>{item}</li>)}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
