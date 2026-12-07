(() => {
  if (!document.querySelector('#history-chart')) return;
  const $ = id => document.getElementById(id);
  let paused = false, hours = 24, points = [], busy = false, generation = 0;
  const clock = timestamp => new Date(timestamp).toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
  const number = value => Number(value).toFixed(1);
  function draw() {
    if (!points.length) return;
    const values = points.map(p => p.aqi), low = Math.floor((Math.min(...values)-8)/10)*10, high = Math.ceil((Math.max(...values)+8)/10)*10;
    const start = Date.parse(points[0].timestamp), end = Date.parse(points.at(-1).timestamp);
    const x = p => 40 + (Date.parse(p.timestamp)-start)/(end-start || 1)*950;
    const y = v => 205-(v-low)/(high-low)*185;
    let markup = '<defs><linearGradient id="fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#a3c88a" stop-opacity=".3"/><stop offset="100%" stop-color="#a3c88a" stop-opacity=".02"/></linearGradient></defs>';
    for(let i=0;i<5;i++) {
      const value=low+(high-low)*i/4, position=y(value);
      markup += `<line x1="40" x2="990" y1="${position}" y2="${position}" stroke="#e8eeea" stroke-dasharray="4 5"/><text x="0" y="${position+4}" fill="#7d8e85" font-size="12">${Math.round(value)}</text>`;
    }
    const path = points.map((p,i)=>`${i?'L':'M'}${x(p).toFixed(2)},${y(p.aqi).toFixed(2)}`).join(' ');
    markup += `<path d="${path} L990,205 L40,205 Z" fill="url(#fill)"/><path d="${path}" fill="none" stroke="#7ba365" stroke-width="2.5" stroke-linejoin="round" vector-effect="non-scaling-stroke"/><circle cx="990" cy="${y(points.at(-1).aqi)}" r="4" fill="#6b9357"/>`;
    $('history-chart').innerHTML=markup;
    $('chart-times').replaceChildren(...[0,30,60,90,points.length-1].map(i=>{const s=document.createElement('span');s.textContent=clock(points[Math.min(i, points.length-1)].timestamp);return s;}));
    $('chart-summary').textContent=`Past ${hours} ${hours===1?'hour':'hours'} · Average ${number(values.reduce((a,b)=>a+b,0)/values.length)} · Low ${number(Math.min(...values))} · High ${number(Math.max(...values))} · All values simulated`;
  }
  async function json(url) {
    const response=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(8000)});
    if(!response.ok) throw Error('Unable to load readings');
    return response.json();
  }
  async function history() {
    const version=++generation;
    $('chart-summary').textContent='Loading history…';
    try {
      const data=await json(`/history?hours=${hours}`);
      if(version!==generation) return;
      points=data; draw();
    } catch(error) {if(version===generation) $('chart-summary').textContent='History unavailable. Select a time range to retry.';}
  }
  async function refresh() {
    if(paused || busy) return;
    busy=true;
    try {
      const reading=await json('/current');
      if(paused) return;
      ['temperature','humidity','pressure','gas_ppm','aqi'].forEach(key=>$(key).textContent=number(reading[key]));
      $('category').textContent=reading.category;
      $('category').className=`badge ${reading.aqi<=50?'good':'moderate'}`;
      $('scale-marker').style.left=`${Math.min(99,reading.aqi/3)}%`;
      $('updated').textContent=`Updated ${clock(reading.timestamp)}`;
      $('connection').textContent='Demo station connected'; $('status-dot').style.background='#719b4a';
      if(points.length){
        const cutoff=Date.parse(reading.timestamp)-hours*3600000;
        points=points.filter(p=>Date.parse(p.timestamp)>=cutoff);
        points.push(reading);
        // Bound in-memory history while retaining the full selected time span.
        if(points.length>240) points=points.filter((_,i)=>i%2===0 || i===points.length-1);
        draw();
      }
    } catch(error) {
      $('connection').textContent='Connection interrupted · retrying'; $('status-dot').style.background='#be8061';
    } finally {busy=false;}
  }
  document.querySelectorAll('[data-hours]').forEach(button=>button.addEventListener('click',()=>{
    hours=Number(button.dataset.hours);
    document.querySelectorAll('[data-hours]').forEach(b=>{b.classList.toggle('selected',b===button);b.setAttribute('aria-pressed',String(b===button));});
    history();
  }));
  $('pause').addEventListener('click',()=>{
    paused=!paused; $('pause').textContent=paused?'Resume updates':'Pause updates';
    $('connection').textContent=paused?'Demo updates paused':'Reconnecting to demo station';
    $('status-dot').style.background=paused?'#9a9f96':'#719b4a';
    if(!paused){history();refresh();}
  });
  $('export').addEventListener('click',()=>{
    if(!points.length){$('chart-summary').textContent='Wait for history to load before exporting.';return;}
    const keys=['timestamp','aqi','temperature','humidity','pressure','gas_ppm','mode'];
    const csv=[keys.join(','),...points.map(p=>keys.map(k=>p[k]).join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));
    const link=document.createElement('a');link.href=url;link.download=`atmos-demo-${hours}h.csv`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  history().then(refresh); setInterval(refresh,5000);
})();
