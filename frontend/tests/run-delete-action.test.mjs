import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('library deletion requires confirmation and only allows inactive runs', async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)),
    server: { middlewareMode: true, hmr: false, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { RunDeleteAction } = await server.ssrLoadModule('/src/components/RunDeleteAction.tsx');
  const render = (status, props = {}) => renderToStaticMarkup(createElement(RunDeleteAction, {
    run: { run_id: 'trial-1', status },
    confirming: false, busy: false, deleting: false, ...props,
  }));

  for (const status of ['queued', 'pending', 'running', 'cancelling']) {
    const html = render(status, { confirming: true });
    assert.match(html, /<button[^>]* disabled=/);
    assert.doesNotMatch(html, /Confirm/);
  }
  for (const status of ['completed', 'failed', 'interrupted']) {
    const html = render(status);
    assert.match(html, /Delete run trial-1/);
    assert.doesNotMatch(html, / disabled=|Confirm/);
  }
  const confirm = render('failed', { confirming: true });
  assert.match(confirm, /Confirm deletion of run trial-1/);
  assert.match(confirm, /Cancel/);
  const pending = render('failed', { confirming: true, busy: true, deleting: true });
  assert.equal(pending.match(/ disabled=/g)?.length, 2);
});
