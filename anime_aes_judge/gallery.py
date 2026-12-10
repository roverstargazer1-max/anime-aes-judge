"""Render a standalone offline dark-themed Chinese visual gallery for Anime Aesthetic Judge scores.

Works directly over file:/// without CORS via data.js. Uses bounded-queue PIL thumbnailing.
Includes real-time threshold slider, tier/source/subfolder/stage/route filters, borderline &
PixAI-delta sorting, lightbox modal (ArrowLeft/Right/Esc), B-key privacy blur toggle, and
built-in human quick-rating / agreement audit (saved to localStorage + exportable CSV with
live blind-test accuracy readout).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from PIL import Image, ImageOps


def make_thumb(job: tuple[str, Path, int]) -> bool:
    src, dst, size = job
    if dst.is_file():
        return True
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("P", "PA") or (im.mode in ("RGB", "L", "I") and "transparency" in im.info):
                im = im.convert("RGBA")
            im.thumbnail((size, size), Image.Resampling.LANCZOS, reducing_gap=3.0)
            if im.mode in ("RGBA", "LA"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=78, optimize=True)
        return True
    except Exception:
        return False


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anime Aesthetic Judge · 看图评分审核</title>
<style>
:root{--bg:#0b1020;--panel:#121931;--panel2:#182240;--border:#27345b;--text:#e6ecff;--muted:#93a3cc;--acc:#6c8cff;--good:#34d399;--warn:#fbbf24;--bad:#f87171;--t0:#ef4444;--t1:#f97316;--t2:#eab308;--t3:#22c55e;--t4:#38bdf8}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
header{position:sticky;top:0;z-index:30;background:rgba(11,16,32,.95);backdrop-filter:blur(8px);border-bottom:1px solid var(--border);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
h1{font-size:15px;margin:0}
.badge{background:rgba(108,140,255,.16);border:1px solid rgba(108,140,255,.42);color:#cddaff;padding:2px 8px;border-radius:999px;font:11px Consolas,monospace}
.btn{background:var(--panel2);color:var(--text);border:1px solid var(--border);padding:5px 10px;border-radius:8px;cursor:pointer;font-size:12px}
.btn:hover{border-color:var(--acc)}
.btn.on{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
.btn.ok.on{background:#059669;border-color:#059669}
.btn.hi.on{background:#dc2626;border-color:#dc2626}
.btn.lo.on{background:#d97706;border-color:#d97706}
main{max-width:min(98vw,2400px);margin:0 auto;padding:12px 16px 40px}
.box{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px 14px;margin-bottom:12px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(138px,1fr));gap:8px;margin-top:8px}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:7px 10px}
.kpi .l{font-size:11px;color:var(--muted)}
.kpi .v{font:700 17px Consolas,monospace;margin-top:2px}
.kpi .s{font:11px Consolas,monospace;color:var(--muted)}
select,input[type=text]{background:#0e1529;color:var(--text);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12px}
input[type=range]{width:220px;accent-color:var(--acc)}
.pill{padding:3px 9px;border-radius:999px;border:1px solid var(--border);background:#0f162b;cursor:pointer;font-size:12px;user-select:none}
.pill.on{border-color:var(--acc);background:rgba(108,140,255,.24);color:#fff;font-weight:600}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,var(--card-w,460px)),1fr));gap:14px}
.gal.single{grid-template-columns:1fr;max-width:1320px;margin:0 auto;gap:20px}
.card{background:var(--panel2);border:1px solid var(--border);border-radius:10px;overflow:hidden;display:flex;flex-direction:column;transition:.1s}
.card:hover{border-color:var(--acc)}
.card.keep{box-shadow:inset 0 2px 0 var(--good)}
.tbox{position:relative;height:var(--img-h,420px);background:#070b15;cursor:pointer;overflow:hidden;display:flex;align-items:center;justify-content:center}
.gal.single .tbox{height:auto;min-height:360px;max-height:82vh}
.tbox img{width:100%;height:100%;object-fit:contain;transition:filter .12s}
.gal.single .tbox img{width:auto;height:auto;max-width:100%;max-height:82vh}
body.blur .tbox img,body.blur #mImg{filter:blur(18px)}
.sc-pill{position:absolute;top:6px;left:6px;padding:2px 7px;border-radius:6px;font:700 13px Consolas,monospace;color:#fff;background:rgba(0,0,0,.78);border:1px solid rgba(255,255,255,.18)}
.st-pill{position:absolute;top:6px;right:6px;padding:1px 6px;border-radius:5px;font:11px Consolas,monospace;background:rgba(11,16,32,.82);color:#c7d6ff;border:1px solid var(--border)}
.mk-pill{position:absolute;bottom:6px;right:6px;padding:1px 6px;border-radius:5px;font-size:11px;font-weight:700;color:#fff}
.meta{padding:7px 9px;font-size:11px;color:var(--muted);display:flex;flex-direction:column;gap:4px}
.meta .top{display:flex;justify-content:space-between;gap:6px;color:var(--text)}
.meta .sub{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rate-row{display:flex;gap:4px;padding-top:2px}
.rate-row .btn{flex:1;padding:3px 4px;font-size:11px;border-radius:6px}
.hist{display:flex;align-items:flex-end;gap:3px;height:68px;padding-top:8px}
.hbar{flex:1;border-radius:3px 3px 0 0;cursor:pointer;position:relative;min-height:2px;transition:.1s}
.hbar:hover{opacity:.82}
.hlab{display:flex;gap:3px;font:11px Consolas,monospace;color:var(--muted);margin-top:3px;text-align:center}
.hlab span{flex:1}
.mbg{position:fixed;inset:0;z-index:60;background:rgba(4,7,16,.92);display:flex;align-items:center;justify-content:center;padding:10px}
.mbg.hide{display:none}
.modal{background:var(--panel);border:1px solid var(--border);border-radius:14px;width:97vw;height:96vh;display:grid;grid-template-columns:minmax(0,1fr) 310px;overflow:hidden}
@media(max-width:900px){.modal{grid-template-columns:1fr;grid-template-rows:60% minmax(0,1fr)}}
.mleft{background:#050811;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;min-height:0}
#mImg{max-width:100%;max-height:100%;object-fit:contain;transition:filter .12s}
.navbtn{position:absolute;top:50%;transform:translateY(-50%);background:rgba(18,25,49,.78);border:1px solid var(--border);color:#fff;font-size:20px;width:38px;height:52px;border-radius:8px;cursor:pointer}
.navbtn.prev{left:10px}.navbtn.next{right:10px}
.mright{padding:14px;overflow-y:auto;display:flex;flex-direction:column;gap:10px;border-left:1px solid var(--border)}
.kv{display:grid;grid-template-columns:86px 1fr;gap:5px 8px;font-size:12px;word-break:break-all}
.kv span:nth-child(odd){color:var(--muted)}
.pager{display:flex;gap:8px;align-items:center;justify-content:center;margin-top:12px}
</style>
</head>
<body>
<header>
  <div class="row">
    <h1 id="galleryTitle">Anime Aesthetic Judge · 看图评分审核</h1>
    <span id="cntBadge" class="badge"></span>
    <span id="metaBadge" class="badge"></span>
  </div>
  <div class="row">
    <button id="blurBtn" class="btn" onclick="toggleBlur()" title="快捷键 B">模糊隐私 (B)</button>
    <button class="btn ok" onclick="markRestOk(false)" title="将所有尚未标记的图标为认同">其余未标全部认同</button>
    <button class="btn" onclick="markRestOk(true)" title="仅将当前筛选结果中未标偏高/偏低的图标为认同">当前筛选未标认同</button>
    <button id="undoBulkBtn" class="btn" style="display:none" onclick="undoBulk()">撤销上次批量</button>
    <button class="btn" onclick="exportFeedback()">导出盲测反馈 CSV</button>
    <button class="btn" onclick="clearFeedback()">清空标记</button>
  </div>
</header>

<main>
  <div class="box">
    <div class="row" style="justify-content:space-between">
      <div class="row">
        <span>入选线</span>
        <input id="thr" type="range" min="5.5" max="8.5" step="0.05" value="7.00" oninput="setThr(+this.value,true)">
        <strong id="thrLbl" style="font:700 15px Consolas,monospace;min-width:42px">7.00</strong>
        <button class="btn" onclick="setThr(6.30)">捞宝 6.30</button>
        <button class="btn" onclick="setThr(7.00)">均衡 7.00</button>
        <button class="btn" onclick="setThr(7.35)">严选 7.35</button>
        <button class="btn" onclick="setThr(8.00)">神图 8.00</button>
      </div>
      <div id="fbSummary" style="font-size:12px;color:var(--muted)">尚未标记（大图内快捷键：A=认同 / H=打高了 / L=打低了 / ←→切换）</div>
    </div>
    <div id="kpis" class="kpis"></div>
    <div id="hist" class="hist"></div>
    <div id="hlab" class="hlab"></div>
  </div>

  <div class="box">
    <div class="row" style="margin-bottom:8px">
      <div id="tierPills" class="row"></div>
      <select id="fKeep" onchange="apply(1)">
        <option value="all">全部入选/淘汰</option>
        <option value="keep">仅过线 (≥阈值)</option>
        <option value="drop">仅淘汰 (&lt;阈值)</option>
      </select>
      <select id="fSrc" onchange="apply(1)">
        <option value="all">全部来源</option>
      </select>
      <select id="fSub" onchange="apply(1)" style="max-width:210px">
        <option value="all">全部子目录</option>
      </select>
      <select id="fStage" onchange="apply(1)">
        <option value="all">全部通道</option>
        <option value="full6">仅 PixAI 复审 (full6)</option>
        <option value="fast5">仅 5 主干早退 (fast5)</option>
      </select>
      <select id="fRoute" onchange="apply(1)">
        <option value="all">全部复审原因</option>
        <option value="band">触发: 临界带 band</option>
        <option value="extreme_ar">触发: 极端长宽比</option>
        <option value="dense_comic">触发: 漫画/文字</option>
        <option value="full">全量复审</option>
      </select>
      <select id="fMark" onchange="apply(1)">
        <option value="all">全部标记</option>
        <option value="none">未标记</option>
        <option value="ok">认同</option>
        <option value="hi">打高了 (偏高)</option>
        <option value="lo">打低了 (偏低)</option>
      </select>
      <select id="fSort" onchange="apply(1)">
        <option value="sc_desc">分数：高 → 低</option>
        <option value="sc_asc">分数：低 → 高</option>
        <option value="near_thr">最贴近当前入选线</option>
        <option value="delta_desc">PixAI 改分幅度最大</option>
        <option value="rand">随机乱序盲审</option>
        <option value="name">文件名顺序</option>
      </select>
      <select id="cardSz" onchange="setCardSz(this.value)" title="调整列表单图尺寸">
        <option value="sm">尺寸：小图</option>
        <option value="md">尺寸：中图</option>
        <option value="lg" selected>尺寸：大图 460×420</option>
        <option value="xl">尺寸：超大 (2列)</option>
        <option value="single">尺寸：单列沉浸</option>
      </select>
      <button id="hdBtn" class="btn on" onclick="toggleHD()" title="切换列表加载原图或快速缩略图">原图高清</button>
      <select id="pSize" onchange="apply(1)">
        <option value="24">每页 24 张</option>
        <option value="40" selected>每页 40 张</option>
        <option value="80">每页 80 张</option>
        <option value="150">每页 150 张</option>
      </select>
      <span id="matchLbl" style="margin-left:auto;color:var(--muted);font-size:12px"></span>
    </div>
    <div id="gal" class="gal"></div>
    <div id="pager" class="pager"></div>
  </div>
</main>

<div id="mbg" class="mbg hide" onclick="if(event.target===this)closeM()">
  <div class="modal">
    <div class="mleft">
      <button class="navbtn prev" onclick="stepM(-1)">‹</button>
      <img id="mImg" alt="">
      <button class="navbtn next" onclick="stepM(1)">›</button>
    </div>
    <div id="mRight" class="mright"></div>
  </div>
</div>

<script src="data.js"></script>
<script>
const D = window.LIVE_DATA;
const ROWS = D.rows;
const STORE_KEY = "anime_aes_judge_fb_" + D.key;
let FB = {};
try { FB = JSON.parse(localStorage.getItem(STORE_KEY) || "{}"); } catch {}
const TIERS = ["1-3","4-5","6","7","8-10"];
const TCOL = {"1-3":"#ef4444","4-5":"#f97316","6":"#eab308","7":"#22c55e","8-10":"#38bdf8"};
const SZ_MAP = {sm:[240,210],md:[340,310],lg:[460,420],xl:[660,560],single:[1200,720]};
const SZ_KEY = "anime_aes_judge_sz_" + D.key;
const HD_KEY = "anime_aes_judge_hd_" + D.key;
let cardSz = "lg", useHD = true;
try {
  const s = localStorage.getItem(SZ_KEY); if(s && SZ_MAP[s]) cardSz = s;
  const h = localStorage.getItem(HD_KEY); if(h==="0"||h==="1") useHD = h==="1";
} catch {}
let THR = 7.0, selTiers = new Set(TIERS), filtered = [], page = 1, mIdx = -1;
const tierOf = x => x < 4 ? "1-3" : x < 6 ? "4-5" : x < 7 ? "6" : x < 8 ? "7" : "8-10";
const esc = s => String(s??"").replace(/[&<>"']/g,m=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m]));
function applyCardStyle(){
  const g = document.getElementById("gal");
  const [w, h] = SZ_MAP[cardSz] || SZ_MAP.lg;
  g.style.setProperty("--card-w", w + "px");
  g.style.setProperty("--img-h", h + "px");
  g.classList.toggle("single", cardSz === "single");
  document.getElementById("cardSz").value = cardSz;
  document.getElementById("hdBtn").classList.toggle("on", useHD);
}
function setCardSz(v){
  if(!SZ_MAP[v]) return;
  cardSz = v;
  useHD = v !== "sm";
  try { localStorage.setItem(SZ_KEY, cardSz); localStorage.setItem(HD_KEY, useHD?"1":"0"); } catch {}
  applyCardStyle();
  renderPage();
}
function toggleHD(){
  useHD = !useHD;
  try { localStorage.setItem(HD_KEY, useHD?"1":"0"); } catch {}
  applyCardStyle();
  renderPage();
}
function markIdx(gi, val, e){ const r = filtered[gi]; if(r) mark(r.id, val, e); }
function copyOrig(gi){ const r = filtered[gi]; if(r) navigator.clipboard?.writeText(r.op); }

function saveFB(){ try{localStorage.setItem(STORE_KEY, JSON.stringify(FB));}catch{} renderFBSum(); }
function mark(name, val, e){
  if(e) e.stopPropagation();
  if(FB[name] === val) delete FB[name]; else FB[name] = val;
  saveFB();
  renderPage();
  if(mIdx >= 0) renderModal();
}
function renderFBSum(){
  const vals = Object.values(FB);
  const n = vals.length, ok = vals.filter(v=>v==="ok").length, hi = vals.filter(v=>v==="hi").length, lo = vals.filter(v=>v==="lo").length;
  let kOk=0,kTot=0,dOk=0,dTot=0;
  for(const r of ROWS){
    const v = FB[r.id]; if(!v) continue;
    if(r.s >= THR){ kTot++; if(v==="ok"||v==="lo") kOk++; }
    else { dTot++; if(v==="ok"||v==="hi") dOk++; }
  }
  document.getElementById("fbSummary").innerHTML = n
    ? `已标记 <strong>${n}</strong> 张：认同 <span style="color:var(--good)"><strong>${ok}</strong> (${(100*ok/n).toFixed(1)}%)</span> · 打高了 <span style="color:var(--bad)"><strong>${hi}</strong></span> · 打低了 <span style="color:var(--warn)"><strong>${lo}</strong></span>`
      + (kTot ? ` ｜ 过线满意 <strong>${kOk}/${kTot} (${(100*kOk/kTot).toFixed(0)}%)</strong>` : "")
      + (dTot ? ` ｜ 淘汰合理 <strong>${dOk}/${dTot} (${(100*dOk/dTot).toFixed(0)}%)</strong>` : "")
    : "尚未标记（卡片按钮或大图快捷键：A=认同 / H=打高了 / L=打低了 / ←→切换）";
}

function init(){
  document.title = D.title;
  document.getElementById("galleryTitle").textContent = D.title;
  document.getElementById("cntBadge").textContent = `共 ${ROWS.length} 张`;
  document.getElementById("metaBadge").textContent = D.subtitle || "";
  const srcs = [...new Set(ROWS.map(r=>r.src))].sort();
  document.getElementById("fSrc").innerHTML = `<option value="all">全部来源 (${ROWS.length})</option>` + srcs.map(s=>`<option value="${esc(s)}">${esc(s)} (${ROWS.filter(r=>r.src===s).length})</option>`).join("");
  const subMap = Object.create(null); ROWS.forEach(r=>subMap[r.sub]=(subMap[r.sub]||0)+1);
  const subs = Object.entries(subMap).sort((a,b)=>b[1]-a[1]);
  document.getElementById("fSub").innerHTML = `<option value="all">全部子目录 (${subs.length})</option>` + subs.map(([k,v])=>`<option value="${esc(k)}">${esc(k)} (${v})</option>`).join("");
  applyCardStyle();
  renderPills();
  renderStats();
  renderFBSum();
  apply(1);
}
function renderPills(){
  document.getElementById("tierPills").innerHTML = TIERS.map(t=>{
    const c = ROWS.filter(r=>r.t===t).length;
    return `<span class="pill ${selTiers.has(t)?'on':''}" style="border-left:3px solid ${TCOL[t]}" onclick="togTier('${t}')">${t}分 (${c})</span>`;
  }).join("");
}
function togTier(t){
  if(selTiers.size===1 && selTiers.has(t)) selTiers = new Set(TIERS);
  else if(selTiers.size===TIERS.length) selTiers = new Set([t]);
  else { selTiers.has(t)?selTiers.delete(t):selTiers.add(t); if(!selTiers.size) selTiers = new Set(TIERS); }
  renderPills(); apply(1);
}
function setThr(v, fromSlider){
  THR = Math.round(v*100)/100;
  if(!fromSlider) document.getElementById("thr").value = THR.toFixed(2);
  document.getElementById("thrLbl").textContent = THR.toFixed(2);
  renderStats(); renderFBSum(); apply(1);
}
function renderStats(){
  const n = ROWS.length;
  const kept = ROWS.filter(r=>r.s>=THR).length;
  const full = ROWS.filter(r=>r.st==="full6").length;
  const sc = ROWS.map(r=>r.s).sort((a,b)=>a-b);
  const mean = sc.reduce((a,b)=>a+b,0)/Math.max(1,n);
  const med = sc[Math.floor(n/2)]||0;
  const g8 = ROWS.filter(r=>r.s>=8).length;
  const l4 = ROWS.filter(r=>r.s<4).length;
  const percent = x => (100*x/Math.max(1,n)).toFixed(1);
  const items = [
    ["总样本", n, `${new Set(ROWS.map(r=>r.src)).size} 个来源`],
    [`过线 (≥${THR.toFixed(2)})`, `${kept}`, `${percent(kept)}%`],
    ["8–10 分神图", g8, `${percent(g8)}%`],
    ["1–3 分淘汰", l4, `${percent(l4)}%`],
    ["均分 / 中位数", mean.toFixed(2), `中位 ${med.toFixed(2)}`],
    ["PixAI 复审", `${full}`, `${percent(full)}% (余下fast5)`],
  ];
  document.getElementById("kpis").innerHTML = items.map(([l,v,s])=>`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");
  const bins = Array(18).fill(0);
  ROWS.forEach(r=>{ const b = Math.min(17, Math.max(0, Math.floor((r.s-1)/0.5))); bins[b]++; });
  const mx = Math.max(1, ...bins);
  document.getElementById("hist").innerHTML = bins.map((c,i)=>{
    const lo = 1 + i*0.5;
    const col = TCOL[tierOf(lo+0.01)];
    const dim = lo + 0.5 <= THR ? "opacity:.55;" : "";
    return `<div class="hbar" style="height:${Math.max(2,Math.round(c/mx*60))}px;background:${col};${dim}" title="${lo.toFixed(1)}–${(lo+0.5).toFixed(1)} 分：${c} 张"></div>`;
  }).join("");
  document.getElementById("hlab").innerHTML = bins.map((_,i)=>`<span>${i%2===0?(1+i*0.5).toFixed(0):""}</span>`).join("");
}
function apply(p){
  const fk=document.getElementById("fKeep").value, fs=document.getElementById("fSrc").value,
        fsub=document.getElementById("fSub").value, fst=document.getElementById("fStage").value,
        fr=document.getElementById("fRoute").value, fm=document.getElementById("fMark").value, sort=document.getElementById("fSort").value;
  filtered = ROWS.filter(r=>{
    if(!selTiers.has(r.t)) return false;
    if(fk==="keep" && r.s<THR) return false;
    if(fk==="drop" && r.s>=THR) return false;
    if(fs!=="all" && r.src!==fs) return false;
    if(fsub!=="all" && r.sub!==fsub) return false;
    if(fst==="full6" && r.st!=="full6") return false;
    if(fst==="fast5" && r.st!=="fast5") return false;
    if(fr!=="all" && !r.rr.split(/[;+]/).includes(fr)) return false;
    const mv = FB[r.id] || "none";
    if(fm!=="all" && mv!==fm) return false;
    return true;
  });
  if(sort==="sc_desc") filtered.sort((a,b)=>b.s-a.s);
  else if(sort==="sc_asc") filtered.sort((a,b)=>a.s-b.s);
  else if(sort==="near_thr") filtered.sort((a,b)=>Math.abs(a.s-THR)-Math.abs(b.s-THR));
  else if(sort==="delta_desc") filtered.sort((a,b)=>(b.sf===null?0:Math.abs(b.s-b.sf))-(a.sf===null?0:Math.abs(a.s-a.sf)));
  else if(sort==="rand"){ for(let i=filtered.length-1;i>0;i--){ const j=Math.floor(Math.random()*(i+1)); [filtered[i],filtered[j]]=[filtered[j],filtered[i]]; } }
  else filtered.sort((a,b)=>a.n.localeCompare(b.n));
  page = p;
  document.getElementById("matchLbl").textContent = `当前筛选 ${filtered.length} 张`;
  renderPage();
}
function renderPage(){
  const ps = +document.getElementById("pSize").value;
  const pages = Math.max(1, Math.ceil(filtered.length / ps));
  page = Math.min(page, pages);
  const sl = filtered.slice((page-1)*ps, page*ps);
  const mlbl = {ok:["认同","#059669"],hi:["偏高","#dc2626"],lo:["偏低","#d97706"]};
  document.getElementById("gal").innerHTML = sl.map((r,idx)=>{
    const gi = (page-1)*ps + idx;
    const mv = FB[r.id];
    const d = r.sf===null ? null : r.s - r.sf;
    const stTxt = r.st==="full6" ? "6主干" + (d===null ? "" : " " + (d>=0?"+":"") + d.toFixed(2)) : "5主干";
    const imgSrc = useHD ? r.u : `thumbs/${r.th}`;
    return `<div class="card ${r.s>=THR?'keep':''}">
      <div class="tbox" onclick="openM(${gi})">
        <img loading="lazy" decoding="async" src="${esc(imgSrc)}" data-fb="thumbs/${esc(r.th)}" onerror="if(this.src!==this.dataset.fb){this.onerror=null;this.src=this.dataset.fb;}" alt="">
        <span class="sc-pill" style="border-left:3px solid ${TCOL[r.t]}">${r.s.toFixed(2)}</span>
        <span class="st-pill">${stTxt}</span>
        ${mv?`<span class="mk-pill" style="background:${mlbl[mv][1]}">${mlbl[mv][0]}</span>`:""}
      </div>
      <div class="meta">
        <div class="top"><span>[${esc(r.src)}] ${r.t}档 · ${r.w}×${r.h}</span><span>${r.rr?esc(r.rr):""}</span></div>
        <div class="sub" title="${esc(r.sub)} / ${esc(r.n)}">${esc(r.sub)}</div>
        <div class="rate-row">
          <button class="btn ok ${mv==='ok'?'on':''}" onclick="markIdx(${gi},'ok',event)">认同</button>
          <button class="btn hi ${mv==='hi'?'on':''}" onclick="markIdx(${gi},'hi',event)">打高了</button>
          <button class="btn lo ${mv==='lo'?'on':''}" onclick="markIdx(${gi},'lo',event)">打低了</button>
        </div>
      </div>
    </div>`;
  }).join("");
  document.getElementById("pager").innerHTML = pages > 1
    ? `<button class="btn" ${page<=1?'disabled':''} onclick="page--;renderPage();window.scrollTo(0,0)">上一页</button><span>第 ${page} / ${pages} 页</span><button class="btn" ${page>=pages?'disabled':''} onclick="page++;renderPage();window.scrollTo(0,0)">下一页</button>`
    : "";
}
function openM(i){ mIdx = i; renderModal(); document.getElementById("mbg").classList.remove("hide"); }
function closeM(){ mIdx = -1; document.getElementById("mbg").classList.add("hide"); }
function stepM(d){ if(!filtered.length) return; mIdx = (mIdx + d + filtered.length) % filtered.length; renderModal(); }
function renderModal(){
  const r = filtered[mIdx]; if(!r) return;
  const img = document.getElementById("mImg");
  img.onerror = () => { img.onerror = null; img.src = "thumbs/" + r.th; };
  img.src = r.u;
  const mv = FB[r.id];
  document.getElementById("mRight").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center">
      <div style="font:800 28px Consolas,monospace;color:${TCOL[r.t]}">${r.s.toFixed(3)} <span style="font-size:13px;color:var(--muted)">[${r.t}档]</span></div>
      <button class="btn" onclick="closeM()">关闭 (Esc)</button>
    </div>
    <div style="font-size:12px;color:${r.s>=THR?'var(--good)':'var(--muted)'};font-weight:700">${r.s>=THR?`✓ 过线入选 (≥ ${THR.toFixed(2)})`:`× 未过线 (< ${THR.toFixed(2)})`} · ${mIdx+1}/${filtered.length}</div>
    <div class="rate-row">
      <button class="btn ok ${mv==='ok'?'on':''}" onclick="markIdx(${mIdx},'ok')">认同 (A)</button>
      <button class="btn hi ${mv==='hi'?'on':''}" onclick="markIdx(${mIdx},'hi')">打高了 (H)</button>
      <button class="btn lo ${mv==='lo'?'on':''}" onclick="markIdx(${mIdx},'lo')">打低了 (L)</button>
    </div>
    <div class="kv">
      <span>推理通道</span><span>${esc(r.st)} ${r.rr?'('+esc(r.rr)+')':''}</span>
      <span>5主干初分</span><span>${r.sf===null?"—":r.sf.toFixed(3)}${r.st==='full6'&&r.sf!==null?' (Δ '+(r.s-r.sf>=0?'+':'')+(r.s-r.sf).toFixed(3)+')':''}</span>
      <span>累积概率</span><span>≥4:${r.p4??"—"} ≥6:${r.p6??"—"}<br>≥7:${r.p7??"—"} ≥8:${r.p8??"—"}</span>
      <span>来源/目录</span><span>[${esc(r.src)}] ${esc(r.sub)}</span>
      <span>分辨率</span><span>${r.w} × ${r.h} (${r.kb} KB)</span>
      <span>PixAI标签</span><span>${esc(r.tg || "（未升级6主干）")}</span>
      <span>原图路径</span><span style="font:11px Consolas,monospace">${esc(r.op)}</span>
    </div>
    <button class="btn" onclick="copyOrig(${mIdx})">复制原图路径</button>
    <div style="font-size:11px;color:var(--muted);margin-top:auto">注：p_ge7 为域均衡加权概率，筛选请直接以 score 为准。</div>`;
}
function toggleBlur(){ document.body.classList.toggle("blur"); document.getElementById("blurBtn").classList.toggle("on", document.body.classList.contains("blur")); }
let prevFB = null;
function markRestOk(onlyFiltered){
  const list = onlyFiltered ? filtered : ROWS;
  let todo = 0, hi = 0, lo = 0, ok = 0;
  for(const r of list){
    const v = FB[r.id];
    if(v === "hi") hi++;
    else if(v === "lo") lo++;
    else if(v === "ok") ok++;
    else todo++;
  }
  if(!todo){ alert(onlyFiltered ? "当前筛选范围内没有未标记的图片了。" : "全部图片都已标记完成。"); return; }
  const label = onlyFiltered ? `当前筛选的 ${list.length} 张` : `全部 ${list.length} 张`;
  if(!confirm(`将${label}中 ${todo} 张未标记图片标为「认同」？\n（保留现有标记：认同 ${ok} · 打高了 ${hi} · 打低了 ${lo}）`)) return;
  prevFB = {...FB};
  for(const r of list){
    if(FB[r.id] !== "hi" && FB[r.id] !== "lo") FB[r.id] = "ok";
  }
  document.getElementById("undoBulkBtn").style.display = "";
  saveFB();
  renderPage();
  if(mIdx >= 0) renderModal();
}
function undoBulk(){
  if(!prevFB) return;
  FB = prevFB;
  prevFB = null;
  document.getElementById("undoBulkBtn").style.display = "none";
  saveFB();
  renderPage();
  if(mIdx >= 0) renderModal();
}
function clearFeedback(){ if(!confirm("清空所有已标记的认同/偏高/偏低记录？")) return; prevFB = {...FB}; FB={}; document.getElementById("undoBulkBtn").style.display = ""; saveFB(); renderPage(); }
function exportFeedback(){
  const hdr = ["staged_name","source","top_subdir","score","tier","keep_at_thr","stage","route_reason","score_fast5","feedback","orig_path"];
  const cell = value => '"' + String(value??"").replace(/"/g,'""') + '"';
  const lines = [hdr.join(",")].concat(ROWS.map(r=>[r.n,r.src,r.sub,r.s,r.t,r.s>=THR?1:0,r.st,r.rr,r.sf,FB[r.id]||"",r.op].map(cell).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\ufeff"+lines.join("\n")],{type:"text/csv;charset=utf-8"}));
  a.download = `anime_aes_judge_feedback_${Object.keys(FB).length}marked.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 0);
}
document.addEventListener("keydown", e=>{
  if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT") return;
  if(e.key==="b"||e.key==="B") toggleBlur();
  if(mIdx>=0){
    const n = filtered[mIdx]?.id;
    if(e.key==="Escape") closeM();
    else if(e.key==="ArrowLeft") stepM(-1);
    else if(e.key==="ArrowRight") stepM(1);
    else if((e.key==="a"||e.key==="A") && n){ mark(n,"ok"); stepM(1); }
    else if((e.key==="h"||e.key==="H") && n){ mark(n,"hi"); stepM(1); }
    else if((e.key==="l"||e.key==="L") && n){ mark(n,"lo"); stepM(1); }
  }
});
init();
</script>
</body>
</html>
"""


def _optional_number(value, places=2):
    if not value:
        return None
    number = float(value)
    return round(number, places) if math.isfinite(number) else None


def _stable_id(path: Path) -> str:
    return hashlib.blake2b(str(path).encode("utf-8"), digest_size=16).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--thumb-size", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subtitle", type=str, default="默认 auto 二级级联")
    ap.add_argument("--title", default="Anime Aesthetic Judge · 看图评分审核")
    args = ap.parse_args(argv)
    if args.workers < 1 or args.thumb_size < 1:
        ap.error("--workers and --thumb-size must be positive")

    mf_map: dict[str, dict] = {}
    if args.manifest is not None:
        with args.manifest.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("staged_name"):
                    mf_map[r["staged_name"]] = r
                if r.get("path"):
                    mf_map[str(Path(r["path"]).resolve())] = r

    with args.scores.open("r", encoding="utf-8-sig", newline="") as f:
        srows = list(csv.DictReader(f))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tdir = args.out_dir / "thumbs"
    jobs = []
    packed = []
    for r in srows:
        p = Path(r["path"]).resolve()
        row_id = _stable_id(p)
        name = p.name
        th_name = row_id + ".jpg"
        jobs.append((str(p), tdir / th_name, args.thumb_size))
        m = mf_map.get(str(p), mf_map.get(name, {}))
        sc = float(r["score"])
        if not math.isfinite(sc) or not 1.0 <= sc <= 10.0:
            ap.error("Scores must be finite numbers between 1 and 10")
        sf = _optional_number(r.get("score_fast5"), 4)
        tier = next(label for cut, label in ((4, "1-3"), (6, "4-5"), (7, "6"), (8, "7"), (11, "8-10")) if sc < cut)
        packed.append({
            "id": row_id,
            "n": name,
            "th": th_name,
            "u": p.as_uri(),
            "op": m.get("orig_path") or str(p),
            "src": m.get("source", p.parent.name),
            "sub": m.get("top_subdir", p.parent.name),
            "w": int(m.get("width", 0) or 0),
            "h": int(m.get("height", 0) or 0),
            "kb": round(float(m.get("size_kb", 0) or 0), 1),
            "s": round(sc, 4),
            "sf": sf,
            "t": tier,
            "st": r.get("stage") or "fast5",
            "rr": r.get("route_reason", ""),
            "p4": _optional_number(r.get("p_ge4")),
            "p6": _optional_number(r.get("p_ge6")),
            "p7": _optional_number(r.get("p_ge7")),
            "p8": _optional_number(r.get("p_ge8")),
            "tg": r.get("top_pixai_tags", ""),
        })

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        it = iter(jobs)
        pend = deque(pool.submit(make_thumb, j) for j in islice(it, args.workers * 6))
        while pend:
            fut = pend.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pend.append(pool.submit(make_thumb, nxt))
            ok += int(bool(fut.result()))

    payload = {
        "key": _stable_id(args.out_dir.resolve()), "title": args.title,
        "subtitle": args.subtitle, "rows": packed,
    }
    (args.out_dir / "data.js").write_text("window.LIVE_DATA=" + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    (args.out_dir / "index.html").write_text(HTML, encoding="utf-8")
    print(f"Rendered offline gallery ({len(packed)} rows, thumbs ok={ok}/{len(jobs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
