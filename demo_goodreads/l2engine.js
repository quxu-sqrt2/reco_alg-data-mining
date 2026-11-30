/* L2 重排：先查离线缓存，没有就走在线引擎（/v1/systemone）。
 * 完整 Batcher 网络为 15 轮、178 对；现场展示只取前 5 轮（62 对）。
 * 缓存键 = 喜欢书 idx 排序串 // 不喜欢 idx 排序串 // 网络与配置版本
 */
(function(){
  // 同步 SHA1（与后端 hashlib.sha1(...).hexdigest()[:16] 对齐）
  function sha1(str){
    function rotl(n,s){return (n<<s)|(n>>>(32-s));}
    var ml=str.length*8, W=[], H=[0x67452301,0xEFCDAB89,0x98BADCFE,0x10325476,0xC3D2E1F0];
    var bytes=[]; for(var i=0;i<str.length;i++){var c=str.charCodeAt(i); if(c<128)bytes.push(c); else if(c<2048){bytes.push(192|c>>6,128|c&63);} else {bytes.push(224|c>>12,128|(c>>6)&63,128|c&63);}}
    var L=bytes.length; bytes.push(0x80); while(bytes.length%64!==56)bytes.push(0); for(var i=7;i>=0;i--)bytes.push((Math.floor(L*8/Math.pow(2,i*8))&255));
    for(var off=0;off<bytes.length;off+=64){ for(var j=0;j<16;j++)W[j]=(bytes[off+j*4]<<24)|(bytes[off+j*4+1]<<16)|(bytes[off+j*4+2]<<8)|bytes[off+j*4+3];
      for(var j=16;j<80;j++)W[j]=rotl(W[j-3]^W[j-8]^W[j-14]^W[j-16],1);
      var a=H[0],b=H[1],c=H[2],d=H[3],e=H[4];
      for(var j=0;j<80;j++){ var f,k; if(j<20){f=(b&c)|(~b&d);k=0x5A827999;} else if(j<40){f=b^c^d;k=0x6ED9EBA1;} else if(j<60){f=(b&c)|(b&d)|(c&d);k=0x8F1BBCDC;} else {f=b^c^d;k=0xCA62C1D6;}
        var t=(rotl(a,5)+f+e+k+W[j])>>>0; e=d; d=c; c=rotl(b,30)>>>0; b=a; a=t; }
      H[0]=(H[0]+a)>>>0;H[1]=(H[1]+b)>>>0;H[2]=(H[2]+c)>>>0;H[3]=(H[3]+d)>>>0;H[4]=(H[4]+e)>>>0;
    }
    return H.map(function(x){return ('00000000'+x.toString(16)).slice(-8);}).join('');
  }
  window.L2Sha1 = sha1;
  var RECO = window.RECO, CACHE = window.L2CACHE || {entries:{}, instructions: "Based on the reader's taste profile, which of these two books would the reader enjoy more? Choose the one they'd like better."};

  // ---- 修正版 Batcher 调度：补回归并基例，首位也参与比较 ----
  function batcherRounds(n){
    if(n<=1) return [];
    var N = Math.pow(2, Math.ceil(Math.log2(n)));
    var last = new Array(N).fill(0), rounds = [];
    function add(i,j){ var d=Math.max(last[i],last[j])+1; while(rounds.length<d) rounds.push([]); rounds[d-1].push([i,j]); last[i]=last[j]=d; }
    function merge(lo,hi,step){ if(hi-lo>2*step){ merge(lo,hi,2*step); merge(lo+step,hi,2*step); for(var i=lo+step;i<hi-step;i+=2*step) add(i,i+step);} else add(lo,lo+step); }
    function sortseg(lo,hi){ if(hi-lo<=1) return; var mid=lo+((hi-lo)>>1); sortseg(lo,mid); sortseg(mid,hi); merge(lo,hi,1); }
    sortseg(0,N);
    return rounds.map(function(r){ return r.filter(function(p){return p[0]<n && p[1]<n;}); }).filter(function(r){ return r.length; });
  }

  function randomFor(seed){
    var a = parseInt(sha1(String(seed)).slice(0,8), 16) >>> 0;
    return function(){
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function aborted(signal){
    if(signal && signal.aborted){
      var e = new Error('L2 superseded by newer votes'); e.name = 'AbortError'; throw e;
    }
  }

  var L2 = {
    rounds: 5,
    base: localStorage.getItem('l2_base') || '',
    key:  localStorage.getItem('l2_key')  || '',
    batcherRounds: batcherRounds,
    cacheKey: function(likes, dislikes, salt){
      var a = likes.slice().sort(function(x,y){return x-y;}).join('|');
      var b = dislikes.slice().sort(function(x,y){return x-y;}).join(',');
      return sha1(a + '//' + b + '//batcher178-r5-v2' + (salt ? '//'+salt : '')).slice(0,16);
    },
    // 返回 {source:'cache'|'online', order:[...idx], detail}
    async rerank(likes, dislikes){
      var k = this.cacheKey(likes, dislikes);
      var hit = CACHE.entries[k];
      if(hit && hit.l2_top30){
        return { source:'cache', order: hit.l2_top30.slice(0,10), profile: hit.user_profile };
      }
      if(!this.base) throw new Error('NO_CACHE_NO_ENDPOINT');
      return await this.online(likes, dislikes);
    },
    async online(likes, dislikes, options){
      options = options || {};
      var status = document.getElementById('l2-status');
      var cands = options.candidates || (window.RECO_RECOM ? window.RECO_RECOM(likes, dislikes, 30) : likes);
      var profile = options.profile !== undefined ? options.profile : this.profileText(likes, dislikes);
      var perm = cands.slice();
      var sched = batcherRounds(perm.length).slice(0, options.rounds || this.rounds);
      var t0 = performance.now();
      var base = (options.base || this.base).replace(/\/+$/,'');
      var apiKey = options.key !== undefined ? options.key : this.key;
      var onRound = options.onRound || this.onRound;
      var signal = options.signal, rand = randomFor(options.seed || this.cacheKey(likes, dislikes));
      for(var r=0; r<sched.length; r++){
        aborted(signal);
        var pairs = sched[r], questions = {}, meta = [];
        pairs.forEach(function(p, kq){
          var ia = perm[p[0]], ib = perm[p[1]];
          var flip = rand() < 0.5;
          var A = flip ? text(ib) : text(ia), B = flip ? text(ia) : text(ib);
          questions['q'+kq] = { type:'choice', instructions: CACHE.instructions, criteria:{ A:A, B:B } };
          meta.push([p[0], p[1], flip]);
        });
        if(status && !this.quiet && !options.quiet) status.textContent = '在线 L2：第 '+(r+1)+'/'+sched.length+' 轮（'+pairs.length+' 对）…';
        var resp = await fetch(base+'/v1/systemone', {
          method:'POST', headers:{'Content-Type':'application/json','Authorization':'Bearer '+apiKey},
          body: JSON.stringify({ state: profile, questions: questions }), signal: signal
        });
        if(!resp.ok) throw new Error('HTTP '+resp.status);
        var ans = (await resp.json()).answers;
        aborted(signal);
        meta.forEach(function(m, kq){
          var pr = ans['q'+kq].probabilities;
          var pa = typeof pr.A === 'number' ? pr.A : 0.5, pb = typeof pr.B === 'number' ? pr.B : 0.5;
          var jBetter = m[2] ? (pa>pb) : (pb>pa);
          if(jBetter){ var t=perm[m[0]]; perm[m[0]]=perm[m[1]]; perm[m[1]]=t; }
        });
        if(onRound) onRound(perm.slice(), r+1, sched.length);
      }
      if(status && !this.quiet && !options.quiet) status.textContent = '在线 L2 完成：'+sched.length+' 轮，用时 '+(((performance.now()-t0)/1000).toFixed(1))+' 秒';
      return { source:'online', order: perm.slice(0,10), profile: profile, rounds: sched.length };
    },
    profileText: function(likes, dislikes){
      function gs(arr){ var s={}; arr.forEach(function(i){ s[RECO.books[i].group]=1; }); return Object.keys(s); }
      var p = 'Loves: '+gs(likes).join(', ')+' books, such as '+likes.slice(0,3).map(function(i){return RECO.books[i].title;}).join('; ')+'.';
      if(dislikes.length) p += ' Dislikes: '+gs(dislikes).join(', ')+'.';
      return p;
    }
  };
  function text(idx){
    var s = RECO.books[idx].en || RECO.books[idx].title;
    if(s.length > 600){  // 保持原有决策输入；完整简介只在详情页展示
      var cut = s.slice(0, 600), p = Math.max(cut.lastIndexOf('. '), cut.lastIndexOf('? '), cut.lastIndexOf('! '));
      s = p > 300 ? cut.slice(0, p + 1) : cut;
    }
    return s;
  }
  window.L2Engine = L2;
})();
