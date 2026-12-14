// Build a portable static Space with no API calls, model execution or third-party scripts.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve, isAbsolute } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const here = fileURLToPath(new URL(".", import.meta.url));
const read = path => readFileSync(resolve(here,path),"utf8");
const uri = (path, type) => "data:"+type+";base64,"+readFileSync(resolve(here,path)).toString("base64");
const [out,edition] = process.argv.slice(2);
assert(!edition || edition==="--team","Use --team for the organization Space");
assert(out && isAbsolute(out), "Pass the absolute output file path outside the checkout");
const suites = ["goal","spatial","object","10"];
function countsFor(model,seed,pro) {
  const folder = pro ? "libero_pro" : "libero";
  const rows = read("../results/"+model+"/s"+seed+"/"+folder+"/episodes.csv")
    .trim().split(/\r?\n/).slice(1);
  assert.equal(rows.length,pro ? 48 : 80);
  return suites.map(suite=>{
    const group = rows.filter(line=>line.split(",")[1]==="libero_"+suite);
    assert.equal(group.length,pro ? 12 : 20);
    return group.filter(line=>line.split(",").at(-3)==="True").length;
  });
}
const sum = counts=>counts.reduce((a,b)=>a+b,0);
const scores = Array.from({length:9},(_,i)=>countsFor("trained",i,false));
const proScores = scores.map((_,i)=>countsFor("trained",i,true));
const total = (data,n)=>sum(data.slice(0,n).flat());
const bySuite = (data,n,i)=>sum(data.slice(0,n).map(row=>row[i]));
for(let i=0;i<6;i++) {
  assert.equal(sum(countsFor("base",i,false))+sum(countsFor("base",i,true)),0);
}
assert.deepEqual([3,6,9].map(n=>total(scores,n)),[25,47,66]);
assert.deepEqual([3,6,9].map(n=>total(proScores,n)),[9,22,32]);
assert.deepEqual(suites.map((_,i)=>bySuite(scores,6,i)),[26,13,8,0]);
assert.equal(bySuite(scores,9,3),1);
const row = cells=>"<tr>"+cells.map(x=>"<td>"+x+"</td>").join("")+"</tr>";
const seedRows = scores.map((counts,i)=>row([i,...counts,sum(counts),sum(proScores[i])])).join("");
const suiteRows = ["Goal","Spatial","Object","Long"].map((label,i)=>row([
  label,bySuite(scores,6,i)+"/120",bySuite(scores,9,i)+"/180",
  bySuite(proScores,6,i)+"/72",bySuite(proScores,9,i)+"/108"
])).join("") + row(["All", "47/480", "66/720", "22/288", "32/432"]);

// These three CSVs have eight fields, with no commas in the Goal task names.
function goalTrials(model) {
  const lines = read("../results/goal-test/"+model+"/episodes.csv").trim().split(/\r?\n/);
  assert.equal(lines.shift(),"episode,suite,task_id,trial_id,instruction,success,end_reason,rounds");
  const result = new Map();
  for (const line of lines) {
    const fields = line.split(",");
    assert.equal(fields.length,8);
    const [id,suite,task,trial,name,success] = fields;
    assert.equal(suite,"libero_goal");
    assert.match(success,/^(True|False)$/);
    result.set(id,{task,trial:Number(trial),name,win:success==="True"});
  }
  assert.equal(result.size,100);
  return result;
}
const base = goalTrials("base"), old = goalTrials("t2"), trained = goalTrials("trained");
const goal = Array.from({length:10},()=>({name:"",trials:[]}));
const counts = {new:0,old:0,both:0,none:0};
for (const [id,record] of trained) {
  const {task,trial,name,win} = record;
  for (const ref of [base.get(id),old.get(id)]) {
    assert.deepEqual([ref.task,ref.trial,ref.name],[task,trial,name]);
  }
  assert.equal(base.get(id).win,false);
  const status = win ? (old.get(id).win ? "both" : "new") : (old.get(id).win ? "old" : "none");
  counts[status]++;
  const row = goal[Number(task)];
  row.name ||= name;
  assert.equal(row.name,name);
  row.trials.push([trial,status]);
}
assert.deepEqual(counts,{new:12,old:4,both:4,none:80});
const wins = row=>row.trials.filter(([,status])=>["both","new"].includes(status)).length;
for (const row of goal) {
  assert.equal(row.trials.length,10);
  row.trials.sort((a,b)=>a[0]-b[0]);
}
goal.sort((a,b)=>wins(b)-wins(a));
assert.equal(goal[0].name,"put the bowl on the plate");
assert.deepEqual(goal.map(wins),[9,4,2,1,0,0,0,0,0,0]);
// The first takeover model was evaluated on nine seeds, with no fresh Goal run.
const paired = read("../results/paired-ta-vs-t2.txt");
const rounds = ["libero","libero_pro"].map((suite,i)=>{
  const line = paired.split(/\r?\n/).find(row=>row.startsWith(suite+" (all seeds)"));
  const [,a,n,b,m] = line.match(/ta (\d+)\/(\d+) .* t2 (\d+)\/(\d+) /).map(Number);
  assert.deepEqual([n,m],i ? [432,432] : [720,720]);
  return [i ? "LIBERO-Pro" : "LIBERO",a,b,total(i ? proScores : scores,9),n];
});
assert.deepEqual(rounds.map(row=>row.slice(1,4)),[[30,44,66],[15,19,32]]);
rounds.push(["Fresh Goal",null,counts.old+counts.both,counts.new+counts.both,goal.length*10]);
// Round 1 (T-A): LOOP.md at 0f3fff39 reports 25 wins on seeds 0–5,
// 12 on 3–5 and 5 on 6–8. No suite counts were recorded for T-A.
// Round 2: trained/s0..s8/libero/episodes.csv at 974ed4fd.
const seedGroups = [0,3,6].map((start,i)=>[
  "Seeds "+start+"–"+(start+2),[25-12,12,5][i],[10,16,18][i],sum(scores.slice(start,start+3).flat()),240
]);
assert.deepEqual([1,2,3].map(j=>sum(seedGroups.map(r=>r[j]))),rounds[0].slice(1,4));
const suiteGroups = ["Goal","Spatial","Object","Long"].map((name,i)=>[
  name,null,[17,6,3,0][i],bySuite(scores,6,i),120
]);
assert.deepEqual([2,3].map(j=>sum(suiteGroups.map(r=>r[j]))),[26,47]);
const css=read("style.css").replace("__FONT__",uri("dm-sans.woff2","font/woff2"))+
  (edition ? read("team.css") : "");
const js=read("client.js").replace("__GOAL__",JSON.stringify(goal)).replace("__ROUNDS__",JSON.stringify(rounds))
  .replace("__SEED_GROUPS__",JSON.stringify(seedGroups)).replace("__SUITE_GROUPS__",JSON.stringify(suiteGroups));
const imageAt = (turn,cam)=>uri(`../demo/frames/libero_object_t9_r0/r0v2_t0${turn}_${cam}.jpg`,"image/jpeg");
const diagram=edition ? read("team-workflow.svg")
  .replace("__FRONT__",uri("plate-front.jpg","image/jpeg"))
  .replace("__WRIST__",uri("plate-wrist.jpg","image/jpeg"))
  .replace("__NEXT__",uri("plate-end.jpg","image/jpeg"))
  : read("workflow.svg")
  .replace("__FRONT__",imageAt(2,"front"))
  .replace("__WRIST__",imageAt(2,"wrist"))
  .replace("__NEXT__",imageAt(3,"front"));
assert(!/__\w+__/.test(diagram));
const html=read(edition ? "team.html" : "page.html")
  .replace("__STOVE_MP4__",uri("stove.mp4","video/mp4"))
  .replace("__STOVE_WEBM__",uri("stove.webm","video/webm"))
  .replace("__JUICE_MP4__",uri("juice.mp4","video/mp4"))
  .replace("__JUICE_WEBM__",uri("juice.webm","video/webm"))
  .replace("__WORKFLOW__","data:image/svg+xml;base64,"+Buffer.from(diagram).toString("base64"))
  .replaceAll("__LEGEND__","<span>Round 1 (T-A)</span><span>Round 2 (T2)</span><span>Round 3 (T3′)</span>")
  .replace("__SEEDS__",seedRows)
  .replace("__SUITES__",suiteRows)
  .replace("/*STYLES*/",()=>css)
  .replace("/*CLIENT*/",()=>js)
  .replace("__LICENSE__",uri("OFL.txt","text/plain"));
assert(!/__\w+__/.test(html));
writeFileSync(out,html);
console.log("Built",out,Buffer.byteLength(html),"bytes.");
