import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const candidates = Array.from({ length: 30 }, (_, i) => i + 3);

function loadEngine(fetchImpl, recom, numeric = false) {
  const context = {
    window: { RECO_RECOM: recom || (() => candidates.slice()) },
    localStorage: { getItem: () => null },
    document: { getElementById: () => null },
    performance,
    fetch: fetchImpl,
  };
  vm.createContext(context);
  for (const name of ['reco_data.js', 'l2engine.js']) {
    vm.runInContext(fs.readFileSync(new URL(`../demo_goodreads/${name}`, import.meta.url), 'utf8'), context);
    if (numeric && name === 'reco_data.js') context.window.RECO.books.forEach((b, i) => { b.en = String(i); });
  }
  context.window.L2Engine.base = 'http://model.test';
  return context.window.L2Engine;
}

function tieResponse(request) {
  return { ok: true, json: async () => ({ answers: Object.fromEntries(
    Object.keys(request.questions).map(key => [key, { probabilities: { A: .5, B: .5 } }])) }) };
}

test('interactive L2 runs five real rounds with one L1 call and valid snapshots', async () => {
  let calls = 0, recomCalls = 0;
  const snapshots = [];
  const engine = loadEngine(async (_, options) => {
    calls++;
    const request = JSON.parse(options.body);
    assert.ok(request.state.length > 0);
    for (const question of Object.values(request.questions)) {
      assert.equal(question.type, 'choice');
      assert.match(question.instructions, /reader's taste profile/);
      assert.ok(question.criteria.A.length > 0);
      assert.ok(question.criteria.B.length > 0);
    }
    return tieResponse(request);
  }, () => { recomCalls++; return candidates.slice(); });
  engine.onRound = order => snapshots.push(order);
  assert.equal(engine.batcherRounds(30).length, 15);
  assert.equal(engine.batcherRounds(30).flat().length, 178);
  assert.deepEqual(Array.from(engine.batcherRounds(30), row => row.length),
    [15, 14, 14, 10, 9, 11, 11, 8, 12, 13, 13, 8, 12, 14, 14]);
  const result = await engine.rerank([0, 1, 2], []);
  assert.equal(result.source, 'online');
  assert.equal(result.rounds, 5);
  assert.equal(result.order.length, 10);
  assert.equal(new Set(result.order).size, 10);
  assert.equal(calls, 5);
  assert.equal(recomCalls, 1);
  assert.equal(snapshots.length, 5);
  for (const order of snapshots) {
    assert.equal(order.length, 30);
    assert.equal(new Set(order).size, 30);
  }
});

test('full network moves the first item and sorts non-power-of-two candidate counts', async () => {
  const engine = loadEngine(async (_, options) => {
    const request = JSON.parse(options.body);
    return {ok:true, json:async()=>({answers:Object.fromEntries(Object.entries(request.questions).map(([k,q])=>
      [k,{probabilities:Number(q.criteria.A)>Number(q.criteria.B)?{A:.9,B:.1}:{A:.1,B:.9}}]))})};
  }, undefined, true);
  for (const size of [2, 3, 5, 20, 30, 33]) {
    const input = Array.from({length:size},(_,i)=>i);
    const result = await engine.online([0,1,2], [], {candidates:input,profile:'numeric test',rounds:100,quiet:true});
    assert.deepEqual(Array.from(result.order),input.slice().reverse().slice(0,10));
  }
});

test('A/B orientation is deterministic for the same seed and candidate order', async () => {
  const bodies = [];
  const engine = loadEngine(async (_, options) => {
    bodies.push(JSON.parse(options.body));
    return tieResponse(bodies.at(-1));
  });
  const options = { candidates, profile: 'Loves: Sci-Fi.', seed: 'fixed-demo', quiet: true };
  await engine.online([0, 1, 2], [], options);
  await engine.online([0, 1, 2], [], options);
  assert.equal(bodies.length, 10);
  assert.deepEqual(bodies.slice(0, 5), bodies.slice(5));
});

test('an obsolete request aborts without starting later rounds', async () => {
  let calls = 0;
  const engine = loadEngine((_, options) => {
    calls++;
    return new Promise((_, reject) => {
      options.signal.addEventListener('abort', () => {
        const error = new Error('aborted'); error.name = 'AbortError'; reject(error);
      }, { once: true });
    });
  });
  const controller = new AbortController();
  const running = engine.online([0, 1, 2], [], {
    candidates, profile: 'Loves: Sci-Fi.', signal: controller.signal, quiet: true,
  });
  controller.abort();
  await assert.rejects(running, { name: 'AbortError' });
  assert.equal(calls, 1);
});
