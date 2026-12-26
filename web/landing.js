(function(){
  var land = $('land'), H = {}, s = D.summary, fast = {behavior:CALM ? 'auto' : 'smooth'};
  D.homes.forEach(function(h){ H[h.id] = h; });
  function st(a, b, x){ x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); }
  function prog(id){ var r = $(id).getBoundingClientRect(); return Math.min(1, Math.max(0, -r.top / Math.max(1, r.height - innerHeight))); }
  function go(id){ $(id).scrollIntoView(fast); }
  land.querySelectorAll('[data-go]').forEach(function(b){ b.addEventListener('click', function(){ go(b.dataset.go); }); });
  land.querySelectorAll('[data-own]').forEach(function(b){ b.addEventListener('click', openOwn); });
  $('nv').textContent = s.n_val; $('na').textContent = s.n_all.toLocaleString('en-US');
  $('l-more').addEventListener('click', openModel);

  var bg = $('bg').children, bgNow = '', bgTop = 0;
  function setBg(k){ if(k == bgNow) return; bgNow = k; bgTop = 1 - bgTop; bg[bgTop].style.backgroundImage = 'url("' + D.soft[k] + '")'; bg[bgTop].classList.add('on'); bg[1 - bgTop].classList.remove('on'); }

  $('h-bg').src = D.hero; $('h-fg').src = D.heroFront; $('e-img').src = H.uni.night;
  $('h-bg').addEventListener('load', finish); if($('h-bg').complete && $('h-bg').naturalWidth) finish();
  var ICO = {green:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5.5 12.8 4.3 4.2 8.7-9.6"/></svg>', amber:'!', red:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><circle cx="10.5" cy="10.5" r="5.7"/><path d="m15 15 4.6 4.6"/></svg>'};
  function sign(v, extra){ return '<div class="sg ' + v.c + '"><i>' + ICO[v.c] + '</i><span>' + v.t + (extra ? '<small>' + extra + '</small>' : '') + '</span></div>'; }
  function gapText(ask, e){ var g = ask / e - 1; return Math.abs(g) < .01 ? 'Asking price close to our estimate' : 'Asking ' + Math.round(Math.abs(g) * 100) + '% ' + (g > 0 ? 'above' : 'below') + ' our estimate'; }
  window.sign = sign; window.gapText = gapText;
  var HP = {sky:[19.3, 45.5], uni:[44.6, 80], villa:[79.6, 76.6]};
  D.homes.forEach(function(h){ var b = el('button', h.ver.c, '<u></u><span><small>' + h.name + '</small><b>' + bm(h.asking) + '</b>' + sign(h.ver) + '</span>'); b.style.left = HP[h.id][0] + '%'; b.style.top = HP[h.id][1] + '%'; b.addEventListener('click', function(){ Tour.enter(h.id); }); $('h-pins').appendChild(b); });

  function fill(id, list){ $(id).innerHTML = list.map(function(x){ return '<option>' + x + '</option>'; }).join(''); }
  fill('q-type', D.types); fill('q-dist', D.districts);
  function avg(type){ var o = {}; D.cols.forEach(function(c, i){ o[c] = D.ref[type][i]; }); return o; }
  function quickRow(){
    var ty = $('q-type').value, a = avg(ty), r = {valuation_date:D.today, property_type:ty, district:$('q-dist').value, quality_grade:$('q-grade').value};
    NUM.forEach(function(k){ r[k] = Math.round(a[k] * 10) / 10; });
    r.bedrooms = Math.round(a.bedrooms); r.bathrooms = Math.round(a.bathrooms); r.parking_spaces = Math.round(a.parking_spaces); r.floor_level = Math.round(a.floor_level); r.recently_renovated = 0;
    r.floor_area_sqm = Math.min(1000, Math.max(15, +$('q-area').value || a.floor_area_sqm)); r.building_age_years = Math.min(60, Math.max(0, +$('q-age').value)); return r;
  }
  function preset(){ var a = avg($('q-type').value); $('q-area').value = Math.round(a.floor_area_sqm); $('q-age').value = Math.round(a.building_age_years); $('q-ask').value = Math.round(estimate(quickRow()).value * 1.12 / 50000) * 50000; }
  function quick(){
    var r = quickRow(), e = estimate(r), ask = Math.max(0, +$('q-ask').value), v = verdict(ask, e), lo = Math.min(e.lo95, ask) * .94, hi = Math.max(e.hi95, ask) * 1.06, P = function(x){ return (x - lo) / (hi - lo) * 100; };
    if(!$('q-big')) $('q-res').innerHTML = '<div id="q-s"></div><div class="evl">Estimated value</div><div class="big" id="q-big"></div><div class="rng"><i class="a" id="q-a"></i><i class="g" id="q-b"></i><u id="q-u"></u><em id="q-e"></em></div><div class="ky"><span><i style="background:#1f9d55"></i>Expected</span><span><i style="background:#ffb224"></i>Look closer</span><span><i style="background:#d9264a"></i>Investigate</span></div><p id="q-t"></p><p id="q-n" class="nx"></p><div id="q-o"></div>';
    $('q-big').textContent = bm(e.value); $('q-a').style.left = P(e.lo80) + '%'; $('q-a').style.width = P(e.hi80) - P(e.lo80) + '%'; $('q-b').style.left = P(e.lo50) + '%'; $('q-b').style.width = P(e.hi50) - P(e.lo50) + '%'; $('q-u').style.left = P(ask) + '%'; $('q-e').style.left = Math.min(82, Math.max(18, P(ask))) + '%';
    $('q-e').textContent = 'Asking ' + bm(ask); $('q-s').innerHTML = sign(v, gapText(ask, e.value)); $('q-t').innerHTML = '80% of similar homes sell between ' + bm(e.lo80) + ' and ' + bm(e.hi80) + '.'; $('q-n').innerHTML = '<b>Next step</b>' + v.n; $('q-o').innerHTML = outNote(r);
  }
  $('q-type').addEventListener('change', function(){ preset(); quick(); });
  ['q-dist', 'q-area', 'q-age', 'q-grade', 'q-ask'].forEach(function(i){ $(i).addEventListener('input', quick); });
  $('q-full').addEventListener('click', function(){ window._own = {row:quickRow(), ask:+$('q-ask').value, title:'My home'}; openOwn(); });
  preset(); quick();

  var ORD = ['uni', 'villa', 'sky'], WHY = {uni:'The asking price is close to what similar homes sell for.', villa:'Still possible, but ask the seller what justifies the difference.', sky:'Few similar homes sell this high. Ask for evidence first.'}, stk = $('st-stk'), nav = el('div', 'stn glass'), slides = [];
  ORD.forEach(function(id, i){
    var h = H[id], e = h.est.value, mx = Math.max(h.asking, e);
    var d = el('div', 'sl', '<img class="d" alt="' + h.name + ' by day"><img class="n" alt=""><div class="glass">' + sign(h.ver, gapText(h.asking, e)) + '<h2>' + h.name + '</h2><div class="sp">' + h.row.district + ' · ' + specLine(h.row) + '</div><div class="pv"><div>Asking price<b>' + bm(h.asking) + '</b><s><u data-w="' + h.asking / mx * 100 + '"></u></s></div><div>Estimated value<b>' + bm(e) + '</b><s><u class="m" data-w="' + e / mx * 100 + '"></u></s></div></div><p class="ex">' + WHY[id] + '</p><div class="rw"><button class="bt wh in">Look inside</button><button class="bt dk ck">See the reasons</button></div></div>');
    d.querySelector('.in').addEventListener('click', function(){ Tour.enter(id); }); d.querySelector('.ck').addEventListener('click', function(){ openCheck(h.name, h.row, h.asking, h.night); });
    stk.appendChild(d); slides.push({d:d, a:d.querySelector('.d'), n:d.querySelector('.n'), u:d.querySelectorAll('.pv u'), h:h});
    var b = el('button', '', '<i style="background:' + FCOL[h.ver.c] + '"></i>' + h.name); b.addEventListener('click', function(){ var r = $('l-homes').getBoundingClientRect(); land.scrollTo({top:land.scrollTop + r.top + (r.height - innerHeight) * ((i + .12) / 3), behavior:fast.behavior}); }); nav.appendChild(b);
  });
  stk.appendChild(nav);
  function need(i){ var o = slides[i]; if(o && !o.a.src){ o.a.src = o.h.day; o.n.src = o.h.night; } }

  function bars(list, two){ var mx = Math.max.apply(null, list.map(function(x){ return Math.max(x[1], x[2] || 0); })), f = two === 1 ? function(v){ return pct(v, mx > .3 ? 0 : 1); } : two === 2 ? function(v){ return v + '%'; } : function(v){ return v.toLocaleString('en-US'); };
    return '<div class="br">' + list.map(function(x){ return '<div><s>' + (two === 1 ? '<u data-h="' + x[1] / mx * 84 + '"><em>' + f(x[1]) + '</em></u><u class="m" data-h="' + x[2] / mx * 84 + '"><em>' + f(x[2]) + '</em></u>' : '<u class="m" data-h="' + x[1] / mx * 84 + '"><em>' + f(x[1]) + '</em></u>') + '</s><span>' + x[0] + '</span></div>'; }).join('') + '</div>'; }
  var F = D.checks.flags;
  var short = {'Condominium':'Condo', 'Townhouse':'Townhouse', 'Detached house':'Detached'};
  $('lstats').innerHTML = '<div class="glass"><b class="nn">' + pct(F.lr[2], 0) + '</b><p>of homes priced 20% too high turn red, against ' + pct(F.cmp[2], 0) + ' with comparable sales</p>' + bars([['10% high', F.cmp[1], F.lr[1]], ['20% high', F.cmp[2], F.lr[2]], ['30% high', F.cmp[3], F.lr[3]]], 1) + '<div class="ky"><span><i style="background:#9fb0a8"></i>Comparable sales</span><span><i style="background:#1d6b3f"></i>Our model</span></div></div>' +
    '<div class="glass"><b class="nn">' + pct(1 - s.lr_mae / s.cmp_mae, 0) + '</b><p>less average error than pricing from comparable sales</p>' + bars(D.types.map(function(t){ return [short[t], D.rel[t].cmp_med, D.rel[t].med]; }), 1) + '<div class="ky"><span><i style="background:#9fb0a8"></i>Comparable sales</span><span><i style="background:#1d6b3f"></i>Our model, typical error</span></div></div>' +
    '<div class="glass"><b class="nn">' + pct(s.lr_w10, 0) + '</b><p>of estimates land within 10% of the final sale price</p>' + bars(D.types.map(function(t){ return [short[t], Math.round(D.rel[t].w10 * 100)]; }), 2) + '</div>';
  function grow(){ document.querySelectorAll('.br u').forEach(function(u){ u.style.height = u.dataset.h + '%'; }); }
  if('IntersectionObserver' in window) new IntersectionObserver(function(es, o){ if(es[0].isIntersecting){ grow(); o.disconnect(); } }, {root:land, threshold:.2}).observe($('lstats')); else grow();

  var cur = 0, T = $('lteam');
  D.team.forEach(function(m, i){ var b = el('button', 'mb', '<div class="im"></div><div class="glass"><strong></strong><small></small></div>'), im = b.querySelector('.im'); b.querySelector('strong').textContent = m.name; b.querySelector('small').textContent = m.id; if(m.photo){ im.style.backgroundImage = 'url("' + m.photo + '")'; im.style.backgroundPosition = m.pos; } b.addEventListener('click', function(){ pick(i); }); T.appendChild(b); });
  function pick(i){ cur = (i + D.team.length) % D.team.length; [].forEach.call(T.children, function(c, j){ c.classList.toggle('on', j == cur); c.setAttribute('aria-pressed', j == cur); }); var c = T.children[cur]; if(T.scrollWidth > T.clientWidth + 4) T.scrollTo({left:c.offsetLeft - T.offsetLeft - 14, behavior:'smooth'}); }
  $('t-prev').addEventListener('click', function(){ pick(cur - 1); }); $('t-next').addEventListener('click', function(){ pick(cur + 1); }); pick(0);

  var pills = [].slice.call(land.querySelectorAll('nav [data-go]')), now = -1, sm = 0, sh = 0, ph = -1, ps = -1;
  function frame(){
    requestAnimationFrame(frame); if(land.classList.contains('off') || document.hidden) return;
    var a = prog('l-top'), b = prog('l-homes'), k = CALM ? 1 : .16; sh += (a - sh) * k; sm += (b - sm) * k;
    if(Math.abs(sh - ph) > .0004){ ph = sh; $('hz').style.transform = 'translateX(-46%) scale(' + (1 + .10 * sh).toFixed(4) + ')'; $('h-word').style.transform = 'translateY(' + (sh * 13).toFixed(2) + '%)'; }
    if(Math.abs(sm - ps) > .0002){ ps = sm; var i = Math.min(2, Math.floor(sm * 3)), t = sm * 3 - i;
      if(i != now){ now = i; slides.forEach(function(o, j){ o.d.classList.toggle('on', j == i); o.u.forEach(function(u){ u.style.width = j == i ? u.dataset.w + '%' : 0; }); nav.children[j].classList.toggle('on', j == i); }); }
      var o = slides[i], z = 'scale(' + (1 + .07 * t).toFixed(4) + ')'; o.a.style.transform = o.n.style.transform = z; o.n.style.opacity = st(.34, .72, t).toFixed(3); }
    var c = 'l-top'; ['l-check', 'l-homes', 'l-model', 'l-team'].forEach(function(i){ if($(i).getBoundingClientRect().top < innerHeight * .5) c = i; }); pills.forEach(function(p){ p.classList.toggle('on', p.dataset.go == c); });
    if($('l-homes').getBoundingClientRect().top < innerHeight * 2.2){ need(0); need(1); need(2); }
    setBg({'l-top':'villa', 'l-check':'villa', 'l-homes':'uni', 'l-model':'villa', 'l-team':'villa'}[c]);
  }
  requestAnimationFrame(frame);
})();
