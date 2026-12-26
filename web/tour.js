var CALM = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
var TOUR = {
  sky:{start:'room0', rooms:{
    room0:{at:[2.7,3.4], plan:[.385,.505], face:200, links:[['room1',4.9,3.55]]},
    room1:{at:[6.05,3.6], plan:[.552,.487], face:338, links:[['room0',4.0,3.45],['room2',6.62,3.86]]},
    room2:{at:[8.0,3.2], plan:[.65,.523], face:140, links:[['room1',6.7,3.8]]}}},
  uni:{start:'room0', rooms:{
    room0:{at:[3.0,2.95], plan:[.496,.493], face:300, links:[['room1',4.9,2.6],['room2',3.95,4.0,'Upstairs: Master bedroom']]},
    room1:{at:[6.7,2.35], plan:[.65,.537], face:85, links:[['room0',4.7,2.6]]},
    room2:{at:[31.35,1.35], plan:[.575,.36], face:20, links:[['room0',33.8,.95,'Downstairs: Living room']]}}},
  villa:{start:'room0', rooms:{
    room0:{at:[18.4,3.9], plan:[.68,.55], face:118, links:[['room1',16.0,3.9],['pool',18.6,.7]]},
    room1:{at:[9.55,3.35], plan:[.425,.53], face:285, links:[['room0',11.4,4.75],['room2',5.6,3.45],['pool',10.4,.8]]},
    room2:{at:[1.15,3.6], plan:[.27,.57], face:45, links:[['room1',4.3,3.45],['pool',2.7,.8]]},
    pool:{at:[12.6,-1.75], plan:[.53,.665], face:268, links:[['room0',16.6,-.9],['room1',9.4,-.5],['room2',4.0,-1.3]]}}}
};
var Tour = (function(){
  var box = $('tour'), cv = $('t-cv'), gl = null, prog, U = {}, tex = {}, order = [];
  var h = null, cfg = null, room = null, view = 'pano', yaw = 0, pit = -.06, fov = 92, ty = 0, tp = -.06, tf = 92, spin = false, open = false;
  var A = null, B = null, mixv = 1, anim = null, raf = 0, last = 0, hs = [];
  var rad = Math.PI / 180;
  function nameOf(r){ return r == 'pool' ? 'Pool deck' : r == 'out' ? 'Outside' : h.rooms[+r.slice(4)].name; }
  function init(){
    if(gl) return true;
    gl = cv.getContext('webgl2', {antialias:false, powerPreference:'high-performance'}); if(!gl) return false;
    var vs = '#version 300 es\nin vec2 a;out vec2 p;void main(){p=a;gl_Position=vec4(a,0.,1.);}';
    var fs = '#version 300 es\nprecision highp float;in vec2 p;out vec4 o;uniform sampler2D A,B;uniform float m,asp,ya,pa,yb,pb,fa,fb,sa,sb;' +
      'vec3 pic(sampler2D s,float yw,float pt,float f,float sh){float k=tan(f*.5);vec3 d=normalize(vec3(p.x*asp*k,p.y*k,1.));float c=cos(pt),n=sin(pt);d=vec3(d.x,c*d.y+n*d.z,-n*d.y+c*d.z);float lo=atan(d.x,d.z)+yw,la=asin(clamp(d.y,-1.,1.));vec2 u=vec2(fract(lo/6.2831853+.5),.5-la/3.14159265);vec3 q=textureLod(s,u,0.).rgb;if(sh>0.){vec2 e=1./vec2(textureSize(s,0));vec3 b=(textureLod(s,u+vec2(e.x,0.),0.).rgb+textureLod(s,u-vec2(e.x,0.),0.).rgb+textureLod(s,u+vec2(0.,e.y),0.).rgb+textureLod(s,u-vec2(0.,e.y),0.).rgb)*.25;q=clamp(q+(q-b)*sh,0.,1.);}return q;}' +
      'void main(){vec3 c=pic(B,yb,pb,fb,sb);if(m<1.)c=mix(pic(A,ya,pa,fa,sa),c,m);o=vec4(c,1.);}';
    prog = gl.createProgram(); [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(function(s){ var x = gl.createShader(s[0]); gl.shaderSource(x, s[1]); gl.compileShader(x); if(!gl.getShaderParameter(x, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(x)); gl.attachShader(prog, x); });
    gl.linkProgram(prog); gl.useProgram(prog); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1,3,-1,-1,3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.bindAttribLocation(prog, 0, 'a'); gl.vertexAttribPointer(gl.getAttribLocation(prog, 'a'), 2, gl.FLOAT, false, 0, 0);
    ['A','B','m','asp','ya','pa','yb','pb','fa','fb','sa','sb'].forEach(function(k){ U[k] = gl.getUniformLocation(prog, k); }); gl.uniform1i(U.A, 0); gl.uniform1i(U.B, 1); return true;
  }
  function load(url, cb){
    if(tex[url]){ order.splice(order.indexOf(url), 1); order.push(url); cb(tex[url]); return; }
    var im = new Image(); if(/^https?:/.test(url)) im.crossOrigin = 'anonymous';
    im.onload = function(){
      if(!tex[url]){ var mx = gl.getParameter(gl.MAX_TEXTURE_SIZE), src = im;
        if(im.naturalWidth > mx){ src = document.createElement('canvas'); src.width = mx; src.height = mx / 2; src.getContext('2d').drawImage(im, 0, 0, mx, mx / 2); }
        var x = gl.createTexture(); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, src);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        tex[url] = x; order.push(url);
        while(order.length > 9){ var o = null; for(var i = 0; i < order.length; i++) if(tex[order[i]] !== A && tex[order[i]] !== B){ o = order.splice(i, 1)[0]; break; } if(!o) break; gl.deleteTexture(tex[o]); delete tex[o]; } }
      cb(tex[url]); };
    im.src = url;
  }
  function big(r){ return h.pano[r].full; } function small(r){ return h.pano[r].small; }
  function ease(t){ return t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }
  function near(a, b){ while(a - b > Math.PI) a -= 2 * Math.PI; while(b - a > Math.PI) a += 2 * Math.PI; return a; }
  function goRoom(r, dir){
    if(r == 'out') return outside();
    var same = view == 'pano' && room && room != 'out' && room != r, want = r; room = r; view = 'pano'; run++; box.classList.remove('moving'); labels();
    load(small(r), function(tx){ if(room != want) return;
      var y1 = dir !== undefined ? dir : cfg.rooms[r].face * rad;
      if(same && B && !CALM){ A = B; B = tx; anim = {t:0, y0:yaw, y1:near(dir !== undefined ? dir : yaw, yaw), y2:y1, f0:fov}; mixv = 0; spin = false; }
      else { B = tx; mixv = 1; anim = null; yaw = ty = y1; fov = tf = 92; pit = tp = -.06; spin = !CALM; }
      load(big(r), function(t2){ if(room == want){ B = t2; cfg.rooms[r].links.forEach(function(l){ load(small(l[0]), function(){}); }); } });
    });
  }
  var OUT = {sky:[42, 82], uni:[25, 57], villa:[46, 82]}, plw = $('t-plw'), P = {}, run = 0;
  function spot(r){ return r == 'out' ? OUT[h.id] : [h.rooms[+r.slice(4)].x, h.rooms[+r.slice(4)].y]; }
  function setPlan(){ var W = innerWidth, V = innerHeight, side = W > 680 ? (W > 1120 ? 384 : 324) : 0, w = W > 680 ? Math.max(W - side, Math.min((V - 40) * 16 / 9, (W - side) * 1.14)) : W * 1.3, H1 = w * 9 / 16; P = {w:w, h:H1, l:W > 680 ? side + (W - side - w) / 2 : (W - w) / 2, t:W > 680 ? (V - H1) / 2 + 24 : 118}; plw.style.width = w + 'px'; plw.style.height = H1 + 'px'; plw.style.left = P.l + 'px'; plw.style.top = P.t + 'px'; }
  function at(r, z){ var q = spot(r), x = q[0] / 100 * P.w, y = q[1] / 100 * P.h; return 'translate(' + (innerWidth / 2 - P.l - x * z) + 'px,' + (innerHeight / 2 - P.t - y * z) + 'px) scale(' + z + ')'; }
  var FLAT = 'translate(0px,0px) scale(1)', NEAR = 5.2;
  function fly(list, ms, done){ var id = ++run; plw.getAnimations().forEach(function(a){ a.cancel(); }); plw.style.transform = list[list.length - 1]; box.classList.add('moving'); var a = plw.animate(list.map(function(t){ return {transform:t, easing:'cubic-bezier(.6,0,.2,1)'}; }), {duration:CALM ? 1 : ms}); a.onfinish = function(){ if(id == run) done(); }; }
  function goPlan(){ var from = room, was = view; view = 'plan'; labels(); if(was == 'photo' && from && from != 'pool'){ fly([at(from, NEAR), FLAT], 1100, function(){ box.classList.remove('moving'); }); } else { run++; plw.style.transform = FLAT; box.classList.remove('moving'); } }
  function goPhoto(r){ if(r == 'pool') return goRoom(r);
    var from = room, was = view, url = r == 'out' ? h.day : h.rooms[+r.slice(4)].img, alt = r == 'out' ? h.name + ' from outside' : nameOf(r); room = r; if(r == 'out') $('t-dn').value = 0; new Image().src = url;
    function land(){ view = 'photo'; show(url, alt); labels(); setTimeout(function(){ if(view == 'photo') box.classList.remove('moving'); }, 420); }
    if(was == 'plan'){ box.classList.remove('plan'); fly([FLAT, at(r, NEAR)], 1050, land); }
    else if(was == 'photo' && from && from != 'pool' && from != r){ view = 'walk'; labels(); fly([at(from, NEAR), at(from, 2.1), at(r, 2.1), at(r, NEAR)], 1700, land); }
    else { run++; land(); } }
  function pickRoom(r){ if(view == 'pano') goRoom(r); else goPhoto(r); }
  function outside(){ goPhoto('out'); }
  function labels(){
    var pano = view == 'pano'; box.classList.toggle('photo', view == 'photo'); box.classList.toggle('plan', view == 'plan'); box.classList.toggle('out', room == 'out' && view == 'photo');
    $('t-home').textContent = h.name; $('t-room').textContent = room ? nameOf(room) : '';
    $('t-360').setAttribute('aria-pressed', pano); $('t-photo').setAttribute('aria-pressed', view == 'photo' || view == 'walk'); $('t-pl').setAttribute('aria-pressed', view == 'plan');
    [].forEach.call($('t-dots').children, function(b){ b.classList.toggle('on', b.dataset.r == room); });
    $('t-hs').innerHTML = ''; hs = []; $('t-cone').style.display = pano ? '' : 'none';
    if(!pano) return;
    var c = cfg.rooms[room]; $('t-cone').style.left = c.plan[0] * 100 + '%'; $('t-cone').style.top = c.plan[1] * 100 + '%';
    c.links.forEach(function(l){ var dx = l[1] - c.at[0], dy = l[2] - c.at[1], b = el('button', 'hs', '<i>↑</i><span></span>'); b.querySelector('span').textContent = l[3] || nameOf(l[0]); var d = Math.hypot(dx, dy), y = Math.atan2(dx, dy);
      b.addEventListener('click', function(){ goRoom(l[0], y); }); $('t-hs').appendChild(b); hs.push({b:b, y:y, p:Math.max(-.36, -Math.atan2(1.25, d))}); });
  }
  function enter(id, r){
    h = D.homes.filter(function(x){ return x.id == id; })[0]; cfg = TOUR[id]; var ok = init(); room = null; B = null;
    $('t-dots').innerHTML = ''; $('t-rp').innerHTML = ''; $('t-list').innerHTML = '';
    ['room0', 'room1', 'room2', 'out'].forEach(function(k, i){
      var q = spot(k), url = k == 'out' ? h.day : h.rooms[i].img, note = k == 'out' ? 'See it by day and at dusk' : h.rooms[i].note;
      var a = el('button', 'rp', '<b>' + (i + 1) + '</b><span></span><u></u>'), l = el('button', 'rl', '<i>' + (i + 1) + '</i><span><b></b><small></small></span>'), d = el('button', 'pd', '<span>' + (i + 1) + '</span>');
      a.querySelector('span').textContent = l.querySelector('b').textContent = nameOf(k); l.querySelector('small').textContent = note; a.querySelector('u').style.backgroundImage = 'url("' + url + '")'; d.title = nameOf(k); d.setAttribute('aria-label', nameOf(k)); d.dataset.r = k;
      if(q[1] < 42){ a.querySelector('u').style.cssText += ';bottom:auto;top:96px'; }
      a.style.left = d.style.left = q[0] + '%'; a.style.top = d.style.top = q[1] + '%';
      [a, l].forEach(function(b){ b.addEventListener('click', function(){ goPhoto(k); }); }); d.addEventListener('click', function(e){ e.stopPropagation(); pickRoom(k); });
      l.addEventListener('mouseenter', function(){ a.classList.add('hot'); }); l.addEventListener('mouseleave', function(){ a.classList.remove('hot'); });
      $('t-rp').appendChild(a); $('t-list').appendChild(l); $('t-dots').appendChild(d); });
    $('t-pim').src = h.plan; $('t-big').style.background = {sky:'#2a3237', uni:'#1c1d1e', villa:'#232324'}[id]; $('t-sh').textContent = h.name; $('t-sg').innerHTML = window.sign(h.ver, window.gapText(h.asking, h.est.value)); setPlan();
    $('t-plan').style.backgroundImage = 'url("' + h.plan + '")'; $('t-ask').textContent = bm(h.asking); $('t-spec').textContent = specLine(h.row);
    box.classList.add('on'); box.setAttribute('aria-hidden', 'false'); $('land').classList.add('off'); open = true; $('t-hint').classList.remove('gone'); clearTimeout(Tour.ht); Tour.ht = setTimeout(function(){ $('t-hint').classList.add('gone'); }, 6000);
    $('t-360').style.display = ok ? '' : 'none'; view = 'none'; im[0].classList.remove('on'); im[1].classList.remove('on'); if(r) goPhoto(r); else { goPlan(); } requestAnimationFrame(pan);
    last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); $('t-back').focus({preventScroll:true});
  }
  function leave(){ open = false; box.classList.remove('on', 'moving'); run++; box.setAttribute('aria-hidden', 'true'); $('land').classList.remove('off'); if(document.fullscreenElement) document.exitFullscreen(); }
  function loop(now){
    if(!open) return; raf = requestAnimationFrame(loop); var dt = Math.min(.1, (now - last) / 1000); last = now; if(view != 'pano' || !B) return;
    var ya = yaw, fa = fov, fb = fov, yb = yaw;
    if(anim){ anim.t += dt / 1.15; var t = Math.min(1, anim.t), e = ease(t); ya = anim.y0 + (anim.y1 - anim.y0) * Math.min(1, e * 1.7); fa = anim.f0 - 34 * e; yb = near(anim.y2, ya); yb = anim.y2; fb = 104 - 12 * e; mixv = Math.max(0, Math.min(1, (t - .38) / .42)); pit += (-.06 - pit) * e; if(t >= 1){ anim = null; mixv = 1; yaw = ty = yb; fov = tf = 92; tp = pit; } }
    else { if(spin) ty += dt * .055; var k = 1 - Math.exp(-dt * 11); yaw += (ty - yaw) * k; pit += (tp - pit) * k; fov += (tf - fov) * k; ya = yb = yaw; fa = fb = fov; }
    var d = Math.min(devicePixelRatio || 1, 2), w = Math.round(cv.clientWidth * d), hh = Math.round(cv.clientHeight * d); if(cv.width != w || cv.height != hh){ cv.width = w; cv.height = hh; }
    var asp = w / hh, vf = function(f){ var x = f * rad; return asp > 1.2 ? 2 * Math.atan(Math.tan(x / 2) / Math.min(asp, 2.1)) * 1.12 : x * .95; };
    gl.viewport(0, 0, w, hh); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, A || B); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, B);
    var u = {m:mixv, asp:asp, ya:ya, pa:pit, yb:yb, pb:pit, fa:vf(fa), fb:vf(fb), sa:.7, sb:.7}; for(var i in u) gl.uniform1f(U[i], u[i]); gl.drawArrays(gl.TRIANGLES, 0, 3);
    var hd = mixv < .5 ? ya : yb; $('t-cone').style.transform = 'translate(-50%,-100%) rotate(' + hd / rad + 'deg)';
    var K = Math.tan(vf(fb) / 2), W = cv.clientWidth, H = cv.clientHeight;
    hs.forEach(function(x){ var y = x.y - yb, cp = Math.cos(x.p), X = Math.sin(y) * cp, Y = Math.sin(x.p), Z = Math.cos(y) * cp, c = Math.cos(pit), s = Math.sin(pit), y2 = c * Y - s * Z, z2 = s * Y + c * Z; var on = z2 > .15 && !anim, px = X / z2 / K / asp, py = y2 / z2 / K; on = on && Math.abs(px) < 1.05 && Math.abs(py) < 1.05; x.b.style.visibility = on ? 'visible' : 'hidden'; if(on) x.b.style.transform = 'translate(' + ((px + 1) / 2 * W) + 'px,' + Math.min(H - (W > 640 ? 205 : 175), (1 - py) / 2 * H) + 'px)'; });
  }
  var ps = {}, pd = 0;
  function pts(){ return Object.keys(ps).map(function(k){ return ps[k]; }); }
  cv.addEventListener('pointerdown', function(e){ cv.setPointerCapture(e.pointerId); ps[e.pointerId] = [e.clientX, e.clientY]; spin = false; cv.classList.add('drag'); $('t-hint').classList.add('gone'); var q = pts(); if(q.length == 2) pd = Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]); });
  cv.addEventListener('pointermove', function(e){ var o = ps[e.pointerId]; if(!o || view != 'pano') return; ps[e.pointerId] = [e.clientX, e.clientY]; var q = pts();
    if(q.length == 2){ var n = Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]); tf = Math.max(38, Math.min(110, tf * pd / n)); pd = n; return; }
    var s = fov * rad / cv.clientWidth * 1.15; ty -= (e.clientX - o[0]) * s; tp = Math.max(-1.1, Math.min(1.0, tp + (e.clientY - o[1]) * s)); });
  function up(e){ delete ps[e.pointerId]; cv.classList.remove('drag'); } cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  cv.addEventListener('wheel', function(e){ e.preventDefault(); if(view == 'pano') tf = Math.max(38, Math.min(110, tf * Math.exp(e.deltaY * .0009))); }, {passive:false});
  document.addEventListener('keydown', function(e){ if(!open || $('sheet').classList.contains('on')) return; var k = e.key;
    if(k == 'Escape'){ if(view == 'plan') leave(); else goPlan(); return; } if(view == 'plan') return; if(view == 'photo'){ if(k == 'ArrowLeft') step(-1); if(k == 'ArrowRight') step(1); return; } spin = false;
    if(k == 'ArrowLeft') ty -= .3; else if(k == 'ArrowRight') ty += .3; else if(k == 'ArrowUp') tp = Math.min(1, tp + .2); else if(k == 'ArrowDown') tp = Math.max(-1.1, tp - .2); else if(k == '+' || k == '=') tf = Math.max(38, tf - 8); else if(k == '-') tf = Math.min(110, tf + 8); else return; e.preventDefault(); });
  $('t-back').addEventListener('click', leave);
  $('t-price').addEventListener('click', function(){ openCheck(h.name, h.row, h.asking, h.night); });
  $('t-360').addEventListener('click', function(){ if(view != 'pano') goRoom(!room || room == 'out' ? cfg.start : room); }); $('t-photo').addEventListener('click', function(){ if(view != 'photo') goPhoto(!room || room == 'pool' ? 'room0' : room); });
  $('t-zi').addEventListener('click', function(){ spin = false; tf = Math.max(38, tf - 14); }); $('t-zo').addEventListener('click', function(){ spin = false; tf = Math.min(110, tf + 14); });
  $('t-fs').addEventListener('click', function(){ if(document.fullscreenElement) document.exitFullscreen(); else if(box.requestFullscreen) document.documentElement.requestFullscreen().catch(function(){}); });
  $('t-pt').addEventListener('click', goPlan); $('t-plan').addEventListener('click', goPlan); $('t-pl').addEventListener('click', function(){ if(view != 'plan') goPlan(); }); addEventListener('resize', function(){ if(open) setPlan(); });
  $('t-dn').addEventListener('input', function(){ var u = this.value > 50 ? h.night : h.day; if(im[top].src != u && nt != u){ nt = u; show(u, h.name + (u == h.night ? ' at dusk' : ' by day')); } }); $('t-in').addEventListener('click', function(){ goPhoto('room0'); });
  var im = $('t-ph').children, top = 0, px = 0, py = 0, sx = 0, sy = 0, nt = null;
  function show(url, alt){ top = 1 - top; var a = im[top], b = im[1 - top]; a.onload = function(){ a.classList.add('on'); b.classList.remove('on'); }; a.alt = alt; a.src = url; if(a.complete && a.naturalWidth) a.onload(); }
  function pan(){ if(!open) return; requestAnimationFrame(pan); sx += (px - sx) * .07; sy += (py - sy) * .07; var t = 'translate3d(' + (-sx * 1.35).toFixed(3) + '%,' + (-sy * 1.1).toFixed(3) + '%,0)'; im[0].style.transform = im[1].style.transform = t; }
  $('t-ph').addEventListener('pointermove', function(e){ if(CALM) return; px = e.clientX / innerWidth * 2 - 1; py = e.clientY / innerHeight * 2 - 1; });
  function step(d){ var l = ['room0', 'room1', 'room2', 'out'], i = (l.indexOf(room) + d + l.length) % l.length; if(view == 'photo') goPhoto(l[i < 0 ? 0 : i]); }
  $('t-l').addEventListener('click', function(){ step(-1); }); $('t-r').addEventListener('click', function(){ step(1); });
  return {enter:enter, leave:leave, state:function(){ return [room, view, yaw / rad, fov, !!anim]; }, look:function(y, p, f){ spin = false; ty = yaw = y * rad; tp = pit = p || -.06; if(f) tf = fov = f; }};
})();
