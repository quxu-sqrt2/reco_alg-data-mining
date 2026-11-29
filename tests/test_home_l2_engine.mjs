import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

test('interactive L2 sends a valid instruction without a cache file', async () => {
  let calls = 0;
  const context = {
    window: { RECO_RECOM: () => Array.from({ length: 30 }, (_, i) => i + 3) },
    localStorage: { getItem: () => null },
    document: { getElementById: () => null },
    performance,
    fetch: async (_, options) => {
      calls++;
      const request = JSON.parse(options.body);
      assert.ok(request.state.length > 0);
      for (const question of Object.values(request.questions)) {
        assert.equal(question.type, 'choice');
        assert.match(question.instructions, /reader's taste profile/);
        assert.ok(question.criteria.A.length > 0);
        assert.ok(question.criteria.B.length > 0);
      }
      return { ok: true, json: async () => ({ answers: Object.fromEntries(
        Object.keys(request.questions).map(key => [key, { probabilities: { A: .5, B: .5 } }])) }) };
    },
  };
  vm.createContext(context);
  for (const name of ['reco_data.js', 'l2engine.js']) {
    vm.runInContext(fs.readFileSync(new URL(`../demo_goodreads/${name}`, import.meta.url), 'utf8'), context);
  }
  const engine = context.window.L2Engine;
  engine.base = 'http://model.test';
  const result = await engine.rerank([0, 1, 2], []);
  assert.equal(result.source, 'online');
  assert.equal(result.order.length, 10);
  assert.equal(new Set(result.order).size, 10);
  assert.equal(calls, 10);
});
