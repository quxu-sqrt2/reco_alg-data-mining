/* L2 重排：先查离线缓存，没有就走在线引擎（/v1/systemone）。
 * 图推荐给出 top-30 候选后，用 10 轮排序网络两两比较、调整顺序。
 * 缓存键 = 喜欢书 idx 排序串 // 不喜欢 idx 排序串 // v1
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

  // ---- 修正版 Batcher 奇偶归并网络（已补回归并 base case 比较，位置 0 参与；0-1 原则验证通过） ----
  function batcherRounds(n){
    if(n<=1) return [];
    var N = Math.pow(2, Math.ceil(Math.log2(n)));
    var last = new Array(N).fill(0), rounds = [];
    function add(i,j){ var d=Math.max(last[i],last[j])+1; while(rounds.length<d) rounds.push([]); rounds[d-1].push([i,j]); last[i]=last[j]=d; }
    function merge(lo,hi,step){ if(hi-lo>2*step){ merge(lo,hi,2*step); merge(lo+step,hi,2*step); for(var i=lo+step;i<hi-step;i+=2*step) add(i,i+step);} else { add(lo,lo+step);} }
    function sortseg(lo,hi){ if(hi-lo<=1) return; var mid=lo+((hi-lo)>>1); sortseg(lo,mid); sortseg(mid,hi); merge(lo,hi,1); }
    sortseg(0,N);
    return rounds.map(function(r){ return r.filter(function(p){return p[0]<n && p[1]<n;}); }).filter(function(r){ return r.length; });
  }

  var L2 = {
    rounds: 10,
    base: localStorage.getItem('l2_base') || '',
    key:  localStorage.getItem('l2_key')  || '',
    cacheKey: function(likes, dislikes){
      var a = likes.slice().sort(function(x,y){return x-y;}).join('|');
      var b = dislikes.slice().sort(function(x,y){return x-y;}).join(',');
      return sha1(a + '//' + b + '//v1').slice(0,16);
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
    async online(likes, dislikes){
      var status = document.getElementById('l2-status');
      var top30 = window.RECO_RECOM ? window.RECO_RECOM(likes, dislikes, 30) : likes;
      var cands = top30;
      var profile = this.profileText(likes, dislikes);
      var perm = cands.slice();
      var sched = batcherRounds(perm.length).slice(0, this.rounds);
      var t0 = performance.now();
      var base = this.base.replace(/\/+$/,'');
      for(var r=0; r<sched.length; r++){
        var pairs = sched[r], questions = {}, meta = [];
        pairs.forEach(function(p, kq){
          var ia = perm[p[0]], ib = perm[p[1]];
          var flip = Math.random() < 0.5;
          var A = flip ? text(ib) : text(ia), B = flip ? text(ia) : text(ib);
          questions['q'+kq] = { type:'choice', instructions: CACHE.instructions, criteria:{ A:A, B:B } };
          meta.push([p[0], p[1], flip]);
        });
        if(status) status.textContent = '在线 L2：第 '+(r+1)+'/'+sched.length+' 轮（'+pairs.length+' 对）…';
        var resp = await fetch(base+'/v1/systemone', {
          method:'POST', headers:{'Content-Type':'application/json','Authorization':'Bearer '+this.key},
          body: JSON.stringify({ state: profile, questions: questions })
        });
        if(!resp.ok) throw new Error('HTTP '+resp.status);
        var ans = (await resp.json()).answers;
        meta.forEach(function(m, kq){
          var pr = ans['q'+kq].probabilities, pa = pr.A||0.5, pb = pr.B||0.5;
          var jBetter = m[2] ? (pa>pb) : (pb>pa);
          if(jBetter){ var t=perm[m[0]]; perm[m[0]]=perm[m[1]]; perm[m[1]]=t; }
        });
      }
      if(status) status.textContent = '在线 L2 完成：'+sched.length+' 轮，用时 '+(((performance.now()-t0)/1000).toFixed(1))+' 秒';
      return { source:'online', order: perm.slice(0,10), profile: profile };
    },
    profileText: function(likes, dislikes){
      function gs(arr){ var s={}; arr.forEach(function(i){ s[RECO.books[i].group]=1; }); return Object.keys(s); }
      var p = 'Loves: '+gs(likes).join(', ')+' books, such as '+likes.slice(0,3).map(function(i){return RECO.books[i].title;}).join('; ')+'.';
      if(dislikes.length) p += ' Dislikes: '+gs(dislikes).join(', ')+'.';
      return p;
    }
  };
  function text(idx){ return RECO.books[idx].en || RECO.books[idx].title; }
  window.L2Engine = L2;
})();
