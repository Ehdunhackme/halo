const el = id => document.getElementById(id);
const teamPage = Boolean(el("chart-general"));
const goal = __GOAL__;
const categories = {both:"Both models",old:"Only T2",new:"Only T3′",none:"Neither model"};
for (const task of goal) {
  const row = document.createElement("div");
  const name = document.createElement("span");
  name.textContent = task.name[0].toUpperCase()+task.name.slice(1);
  const cells = document.createElement("div");
  let count = 0;
  for (const [trial, raw] of task.trials) {
    const status = teamPage ? (raw==="both" || raw==="new" ? "new" : "none") : raw;
    const cell = document.createElement("span");
    cell.className = status;
    const outcome = teamPage ? (status==="new" ? "Our model succeeded" : "Our model failed") : categories[status]+" succeeded";
    cell.title = "Trial "+trial+" · "+outcome;
    cell.setAttribute("role","img");
    cell.setAttribute("aria-label",cell.title);
    cells.append(cell);
    count += Number(status==="both" || status==="new");
  }
  const score = document.createElement("b");
  score.textContent = count+"/10";
  score.setAttribute("aria-label",(teamPage ? "Our model" : "T3′")+" completed "+count+" of 10");
  row.append(name,cells,score);
  el("grid").append(row);
}
document.querySelectorAll(".commands pre").forEach(pre=>{
  const btn = document.createElement("button");
  btn.textContent = "Copy";
  btn.setAttribute("aria-label","Copy command for "+(pre.previousElementSibling.matches("h3") ? pre.previousElementSibling.textContent : pre.querySelector("code").textContent.startsWith("set -e") ? "building training rows" : "training"));
  btn.onclick = async()=>{
    const code=pre.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      btn.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      btn.textContent = "Selected";
    }
    setTimeout(()=>btn.textContent = "Copy",2000);
  };
  pre.append(btn);
});

const mapView = el("map-view"), mapArea = el("map-area");
function setMapZoom(zoom, x=0, y=0) {
  mapArea.classList.toggle("zoomed",zoom);
  el("map-scale").textContent = zoom ? "Fit to screen" : "Zoom in";
  mapArea.scrollTo(x*mapArea.scrollWidth-mapArea.clientWidth/2, y*mapArea.scrollHeight-mapArea.clientHeight/2);
}
el("open-map").onclick = event=>{
  if (!mapArea.firstChild) mapArea.append(el("open-map").querySelector("img").cloneNode());
  mapView.showModal();
  const image = el("open-map").querySelector("img").getBoundingClientRect();
  setMapZoom(mapArea.clientWidth<680, (event.clientX-image.x)/image.width, (event.clientY-image.y)/image.height);
};
el("map-scale").onclick = ()=>setMapZoom(!mapArea.classList.contains("zoomed"));
mapArea.onclick = event=>{
  const image = mapArea.firstChild.getBoundingClientRect();
  setMapZoom(!mapArea.classList.contains("zoomed"), (event.clientX-image.x)/image.width, (event.clientY-image.y)/image.height);
};
el("map-close").onclick = ()=>mapView.close();
mapView.onclick = event=>{if (event.target===mapView) mapView.close()};

const generalGroups = Array.from(document.querySelectorAll("#general-scores tbody tr"),(row,i)=>[
  ["IFEval","Tools","GSM8K","MMLU-Pro"][i],
  ...Array.from(row.cells).slice(teamPage ? 1 : 2,-1).map(cell=>parseFloat(cell.textContent))
]);
const suiteView = {
  max:25, groups:__SUITE_GROUPS__,
  note:"120 attempts per suite on seeds 0–5. Dashes mark unavailable Round 1 suite scores. Over nine seeds, T3′ finished one long task in 180 attempts."
};
const views = [
  {
    max:20, groups:__ROUNDS__,
    note:"Nine seeds per round (720 LIBERO and 432 Pro attempts). Fresh Goal covers 100 layouts. No Round 1 score is available."
  },
  {
    max:12, groups:__SEED_GROUPS__,
    note:"Each group covers 240 LIBERO attempts on the same starts for all three rounds."
  },
  {
    max:100, groups:generalGroups,
    note:"Tools measures calculator use. MMLU-Pro covers 500 questions. We used these scores to choose adapter weights."
  }
];
function plot(view,index) {
  const chart = el("chart-"+index);
  const bars = chart.querySelector(".bars");
  const models = Array.from(chart.querySelectorAll(".keys span"));
  bars.replaceChildren();
  bars.classList.toggle("four",view.groups.length===4);
  for (const [name,...counts] of view.groups) {
    const n = counts.length>models.length ? counts.pop() : null;
    const values = counts.map(c=>c===null ? null : n ? 100*c/n : c);
    const gap = values.at(-1)-values.at(-2);
    const item = document.createElement("div");
    item.className = "pair";
    item.setAttribute("role","listitem");
    const label = document.createElement("b");
    label.textContent = name;
    const delta = document.createElement("span");
    delta.className = "delta";
    delta.textContent = (gap>0?"+":"")+gap.toFixed(1)+" pp";
    delta.style.bottom = "calc("+Math.max(...values)/view.max*100+"% + 26px)";
    if (gap<=0) delta.classList.add("neutral");
    item.append(label,delta);
    for (const [i,value] of values.entries()) {
      const count = counts[i], model = models[i].textContent;
      const bar = document.createElement("div");
      bar.className = "bar";
      bar.style.setProperty("--length",value/view.max*100+"%");
      const number = document.createElement("span");
      number.textContent = value===null ? "—" : value.toFixed(1)+"%";
      bar.title = model+" · "+name+" · "+(value===null ? "No result" : (n ? count+"/"+n+" · " : "")+number.textContent);
      number.setAttribute("aria-label",bar.title);
      bar.append(number);
      item.append(bar);
    }
    bars.append(item);
  }
  chart.querySelector("figcaption").textContent = view.note+(models.length===3 ? " Changes are in percentage points from T2 to T3′." : "");
}
if (!teamPage) views.forEach(plot);
if (teamPage) {
  plot({
    max:25,
    groups:[["LIBERO-Goal",0,26,120],["LIBERO, all suites",0,47,480],["LIBERO-Pro",0,22,288],["100 new layouts",0,16,100]],
    note:"LIBERO and LIBERO-Pro use seeds 0–5. LIBERO-Pro changes objects and instructions. We ran the 100 new layouts once, after choosing the model. Changes are in percentage points (pp) over base."
  },"results");
  plot(views[2],"general");
  plot({
    max:25,
    groups:suiteView.groups.map(([name,,,final,n])=>[name,0,final,n]),
    note:"120 attempts per suite on seeds 0–5. Both models used the same starting layouts."
  },"suites");
}
const grouping = document.querySelectorAll(".chart-switch button");
for (const button of grouping) {
  button.onclick = ()=>{
    if (button.getAttribute("aria-pressed")==="true") return;
    grouping.forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
    plot(button.dataset.group==="seeds" ? views[1] : suiteView,1);
  };
}
const film = el("comparison"), screenBox = el("screen"), seek = el("seek");
const viewsButtons = document.querySelectorAll("[data-view][aria-pressed]");
const insets = Array.from(document.querySelectorAll(".inset"));
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const names = [["Round 0 v1","Round 0 v2"],["Round 0 v2","Round 1"]];


// One video carries both runs and both cameras. The upper row is the front view.
function drawInsets() {
  if (film.readyState < 2 || screenBox.dataset.view==="both") return;
  const side = film.videoWidth/2;
  insets.forEach((button,i)=>{
    const ctx = button.querySelector("canvas").getContext("2d");
    ctx.drawImage(film,i*side,screenBox.dataset.view==="front" ? side : 0,side,side,0,0,192,192);
  });
}
function setAngle(view) {
  screenBox.dataset.view = view;
  for (const button of viewsButtons) button.setAttribute("aria-pressed",String(button.dataset.view===view));
  const other = view==="front" ? "Wrist" : "Front";
  for (const button of insets) {
    button.querySelector("span").textContent = other;
    button.setAttribute("aria-label","Switch to "+other.toLowerCase()+" camera");
  }
  drawInsets();
}
viewsButtons.forEach(button=>button.onclick=()=>setAngle(button.dataset.view));
insets.forEach(button=>button.onclick=()=>setAngle(screenBox.dataset.view==="front"?"wrist":"front"));
function clock(seconds) {
  return "0:"+String(Math.floor(seconds)).padStart(2,"0");
}
function update() {
  const duration = film.duration;
  if (!Number.isFinite(duration) || !duration) return;
  seek.max = duration;
  seek.value = film.currentTime;
  seek.style.setProperty("--progress",100*film.currentTime/duration+"%");
  el("position").textContent = clock(film.currentTime)+" / "+clock(duration);
  drawInsets();
}
let ticker;
function tick() {
  update();
  if (!film.paused) ticker = requestAnimationFrame(tick);
}
function sync() {
  cancelAnimationFrame(ticker);
  el("play").setAttribute("aria-label",film.paused?"Play video":"Pause video");
  tick();
}
film.onplay = film.onpause = sync;
film.onloadeddata = film.onseeked = update;
function resume() {
  film.play().catch(sync);
}
function toggle() {
  if (film.paused) resume();
  else film.pause();
}
el("play").onclick = film.onclick = toggle;
seek.oninput = ()=>{film.currentTime = +seek.value;update()};
el("speed").onchange = ()=>{film.playbackRate = +el("speed").value};
el("expand").onclick = async()=>{
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (el("player").requestFullscreen && document.fullscreenEnabled) await el("player").requestFullscreen();
  else if (film.webkitEnterFullscreen) film.webkitEnterFullscreen();
  else el("player").classList.toggle("wide");
};
document.onfullscreenchange=()=>el("expand").setAttribute("aria-label",document.fullscreenElement?"Exit full screen":"Full screen");
// The browser can start the first clip while the rest of the page is still loading.
const initialSources = Array.from(film.querySelectorAll("source"));
if (el("task")) el("task").value = "0";
function startVideo() {
  film.muted = true;
  film.playbackRate = +el("speed").value;
  sync();
  if (film.paused) resume();
}
startVideo();
if (el("task")) el("task").onchange = () => {
  const i = +el("task").value;
  el("leftLabel").textContent = names[i][0];
  el("rightLabel").textContent = names[i][1];
  if (i === 0) film.replaceChildren(...initialSources);
  else film.replaceChildren(el("stove-sources").content.cloneNode(true));
  film.load();
  startVideo();
};

// Keep native disclosure semantics. Measure the current height so a second
// click can reverse an in-progress transition without jumping.
for (const panel of document.querySelectorAll("details")) {
  const summary = panel.querySelector("summary");
  let motion;
  summary.addEventListener("click",event=>{
    if (reduceMotion.matches || !panel.animate) return;
    event.preventDefault();
    const opening = !panel.open || panel.classList.contains("closing");
    const from = panel.getBoundingClientRect().height;
    motion?.cancel();
    panel.classList.toggle("closing",!opening);
    panel.open = true;
    const style = getComputedStyle(panel);
    const closed = summary.getBoundingClientRect().height +
      parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
    const to = opening ? panel.getBoundingClientRect().height : closed;
    motion = panel.animate(
      [{height:from+"px",overflow:"hidden"},{height:to+"px",overflow:"hidden"}],
      {duration:opening ? 340 : 250,easing:"cubic-bezier(.25,.8,.3,1)"}
    );
    motion.finished.then(()=>{
      panel.open = opening;
      panel.classList.remove("closing");
      motion = null;
    },()=>{}); // A second click cancels the previous animation.
  });
}

function revealAnchor() {
  const target = document.getElementById(location.hash.slice(1));
  const panel = target?.closest("details");
  if (panel && !panel.open) {
    panel.open = true;
    target.scrollIntoView();
  }
}
window.addEventListener("hashchange",revealAnchor);
revealAnchor();

if (!reduceMotion.matches && "IntersectionObserver" in window) {
  const reveal = new IntersectionObserver(entries=>{
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("arrive");
      reveal.unobserve(entry.target);
    }
  },{threshold:.18});
  document.querySelectorAll(".bars, #grid").forEach(visual=>reveal.observe(visual));
}
