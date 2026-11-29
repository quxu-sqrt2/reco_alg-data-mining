/* Extend the existing page while preserving its layout and graph benchmark. */
if (DATA.l2) {
  const l2 = DATA.l2;
  const panel = document.createElement('section');
  panel.className = 'panel history';
  panel.innerHTML = `<div><h3>文本 L2 已接入 · 0.8B + LoRA</h3><p class="mini" style="margin:0;line-height:1.7">图模型先选 30 本，再根据读者的训练历史两两比较、调整顺序。</p></div><div style="align-self:center"><button id="l2-compare" class="case" style="margin:0;text-align:center;border-color:var(--accent,#3775c7);color:var(--accent,#3775c7);font-weight:600">查看同一读者的 L1 → L2</button></div>`;
  document.querySelector('.history').before(panel);
  for (const side of ['left', 'right']) {
    $(side + '-model').querySelector(`option[value="${l2.model}"]`).textContent = '图推荐 + 文本 L2 · 0.8B';
  }
  const originalRender = render;
  const originalContext = $('context').textContent;
  const originalIntro = $('intro').textContent;
  const originalSampling = $('case-sampling').textContent;
  const usersLabel = $('users').previousElementSibling;
  const originalUsersLabel = usersLabel.textContent;
  const statLabels = Object.fromEntries(['left', 'right'].map(side => [side, $(side + '-stat').previousElementSibling.textContent]));
  const heroLabel = $('gain').previousElementSibling;
  const fullHeroLabel = heroLabel.textContent;
  render = function () {
    originalRender();
    const left = $('left-model').value, right = $('right-model').value;
    const caseScope = left === l2.model || right === l2.model;
    $('intro').textContent = caseScope ? '先用图推荐筛选，再用文本 L2 调整顺序；查看同一读者的推荐变化。' : originalIntro;
    $('case-sampling').textContent = caseScope ? '沿用原来的 12 个固定案例；改善、变差、持平按当前左右对比显示。' : originalSampling;
    document.querySelectorAll('[data-case]').forEach(button => {
      const c = DATA.cases[Number(button.dataset.case)];
      const delta = c.metrics[right]['ndcg@10'] - c.metrics[left]['ndcg@10'];
      button.querySelector('span').textContent = caseScope ? (delta > 1e-12 ? '改善' : delta < -1e-12 ? '变差' : '持平') : c.kind;
    });
    $('users').textContent = (caseScope ? l2.users : DATA.users).toLocaleString();
    usersLabel.textContent = caseScope ? '当前展示案例' : originalUsersLabel;
    for (const side of ['left', 'right']) {
      const name = $(side + '-model').value;
      $(side + '-stat').previousElementSibling.textContent = caseScope ? `${side === 'left' ? '左' : '右'}侧 · 展示案例 NDCG@10` : statLabels[side];
      if (caseScope) $(side + '-stat').textContent = l2.case_results[name]['ndcg@10'].toFixed(5);
    }
    heroLabel.textContent = caseScope ? `${l2.users} 个展示案例 · NDCG@10 相对变化` : fullHeroLabel;
    if (caseScope) {
      const a = l2.case_results[left]['ndcg@10'], b = l2.case_results[right]['ndcg@10'];
      const gain = a ? (b / a - 1) * 100 : null;
      $('gain').textContent = gain === null ? '—' : `${gain >= 0 ? '+' : ''}${gain.toFixed(2)}%`;
      $('gain').style.color = gain !== null && gain < 0 ? '#f4b4a8' : '';
      $('hero-comparison').textContent = `${a.toFixed(5)} → ${b.toFixed(5)}`;
      $('context').textContent = `当前比较来自这 ${l2.users} 个固定展示案例；切换案例可查看每位读者的变化。L2 已使用本地基座与训练后的 LoRA 真实推理，书单已离线保存。`;
    } else {
      $('gain').style.color = '';
      $('context').textContent = originalContext;
    }
  };
  // Rebind change handlers: the original handlers retain the earlier function.
  for (const side of ['left', 'right']) {
    $(side + '-model').removeEventListener('change', originalRender);
    $(side + '-model').addEventListener('change', render);
  }
  $('l2-compare').addEventListener('click', () => {
    $('left-model').value = l2.parent;
    $('right-model').value = l2.model;
    render();
  });
  const rows = $('results').querySelectorAll('tr');
  rows[rows.length - 1].firstElementChild.textContent = `图推荐 + 文本 L2（${l2.users} 个展示案例）`;
  render();
}
