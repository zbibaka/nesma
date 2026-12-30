// Shared by the call page (yaqin_call.html) and the number challenge (yaqin_number.html).
const $=id=>document.getElementById(id), el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}, pct=v=>Math.round(v*100)+"%", wait=ms=>new Promise(r=>setTimeout(r,ms));
const SVG=(t,a,x)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e};
const HOW={slow80:"Much slower",slow90:"Slower",fast110:"Faster"};
let awake=false,asleep=false,stopTalk=null;

// ---- is Yaqin awake ---- (each page has its own ready(), for its button)
async function status(){
  try{const s=await(await fetch("/api/status")).json(),v=Object.values(s);awake=v.every(x=>x=="ready");
    asleep=!awake&&v.some(x=>x=="asleep"||x.startsWith("error"));
    $("awake").className=awake?"ready":asleep?"":"busy";$("awake").textContent=awake?"Yaqin is awake":v.some(x=>x.startsWith("error"))?"Yaqin could not start: "+v.find(x=>x.startsWith("error")):asleep?"Yaqin is asleep, to save money":"Yaqin is waking up, 2 or 3 minutes...";
    }catch(e){awake=asleep=false;$("awake").textContent="The program is not running"}
  ready();
  setTimeout(status,awake?8000:2500)}
async function wakeUp(button){await fetch("/api/wake",{method:"POST"});asleep=false;ready();$("awake").textContent="Yaqin is waking up...";button.disabled=true}

// ---- the microphone ----
function draw(levels){const c=$("wave"),g=c.getContext("2d");c.width=c.clientWidth*devicePixelRatio;c.height=c.clientHeight*devicePixelRatio;g.fillStyle=getComputedStyle(document.body).getPropertyValue("--blue");const w=c.width/90;levels.slice(-90).forEach((d,i)=>{const h=Math.max(2,Math.min(1,(d+65)/50)*c.height);g.fillRect(i*w,(c.height-h)/2,w*.6,h)})}
async function capture(stream,alive,live,quiet=1.5,longest=20){  // -> the sound. Stops by itself after `quiet` seconds of silence; live(sound so far) is called while you speak
  const ctx=new AudioContext(),an=ctx.createAnalyser(),src=ctx.createMediaStreamSource(stream),buf=new Float32Array(1024),chunks=[],levels=[],rec=new MediaRecorder(stream);
  an.fftSize=1024;src.connect(an);rec.ondataavailable=e=>e.data.size&&chunks.push(e.data);
  let busy=false,sent=0,speech=0;const t0=performance.now();rec.start(250);
  await new Promise(ok=>{const tick=setInterval(()=>{
    an.getFloatTimeDomainData(buf);levels.push(10*Math.log10(buf.reduce((s,x)=>s+x*x,0)/buf.length+1e-9));draw(levels);
    const floor=[...levels].sort((a,b)=>a-b)[Math.floor(levels.length/10)],loud=levels.map(d=>d>floor+12&&d>-55),lastLoud=loud.lastIndexOf(true),s=(performance.now()-t0)/1000;
    speech=loud.filter(Boolean).length;
    if(speech>5&&!busy&&performance.now()-sent>900&&s>1&&lastLoud>levels.length-6){busy=true;sent=performance.now();live(new Blob(chunks)).catch(()=>{}).finally(()=>busy=false)}
    if(!alive()||s>longest||(speech>5&&(levels.length-lastLoud)*s/levels.length>quiet)||(speech<=5&&s>9))stopTalk()},50);
    stopTalk=()=>{clearInterval(tick);ok()}});
  stopTalk=null;await new Promise(ok=>{rec.onstop=ok;rec.stop()});ctx.close();return new Blob(chunks)}

// ---- the server sends one line for each step ----
async function steps(url,sound,alive,on){  // -> the last step, or null if the game was left
  const r=await fetch(url,{method:"POST",body:sound});if(!r.ok)throw new Error((await r.json()).error);
  const read=r.body.pipeThrough(new TextDecoderStream()).getReader();let rest="",last=null;
  for(;;){const{value,done}=await read.read();if(done)break;rest+=value;const lines=rest.split("\n");rest=lines.pop();
    for(const s of lines.map(l=>JSON.parse(l))){if(!alive())return null;if(s.step=="error")throw new Error(s.error);on(s);last=s}}
  if(!last||last.step!="decided")throw new Error("the answer was cut");
  return last}
function split(name,note,[right,ask,wrong],labels=["understood","asked again","wrong"]){const all=right+ask+wrong,d=el("div","test"),s=el("div","split"),l=el("div","legend");
  for(const[c,v,t]of[["r",right,labels[0]],["a",ask,labels[1]],["w",wrong,labels[2]]]){if(v){const i=el("i",c);i.style.flex=v;i.title=`${v} ${t}`;s.append(i)}const k=el("span");k.append(el("i",c),`${v} ${t}`);l.append(k)}
  d.append(el("b","",name+" "),el("span","soft",`${all.toLocaleString("en")} ${note}`),s,l);return d}
