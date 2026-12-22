import { RunSummaryItem } from '../types';

interface RunDeleteActionProps {
  run: Pick<RunSummaryItem, 'run_id' | 'status'>;
  confirming: boolean;
  busy: boolean;
  deleting: boolean;
  onRequest: (id: string | null) => void;
  onDelete: (id: string) => void;
}

export function RunDeleteAction({
  run, confirming, busy, deleting, onRequest, onDelete,
}: RunDeleteActionProps) {
  const active = ['queued', 'pending', 'running', 'cancelling'].includes(run.status.toLowerCase());
  if (!confirming || active) {
    return (
      <button
        aria-label={`Delete run ${run.run_id}`}
        disabled={active || busy}
        onClick={() => onRequest(run.run_id)}
        className="font-semibold text-rose-700 hover:text-rose-900 disabled:text-stone-400 disabled:cursor-not-allowed"
      >
        Delete
      </button>
    );
  }

  return (
    <span className="inline-flex flex-wrap items-center justify-end gap-2 rounded-lg bg-rose-50 px-2 py-1">
      <span className="text-rose-900">Delete files permanently?</span>
      <button
        aria-label={`Confirm deletion of run ${run.run_id}`}
        disabled={busy}
        onClick={() => onDelete(run.run_id)}
        className="rounded bg-rose-700 px-2 py-1 font-semibold text-white disabled:opacity-50"
      >
        {deleting ? 'Deleting…' : 'Confirm'}
      </button>
      <button
        disabled={deleting}
        onClick={() => onRequest(null)}
        className="font-semibold text-stone-700 disabled:opacity-50"
      >
        Cancel
      </button>
    </span>
  );
}
