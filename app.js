'use strict';
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const press = (buttons, i) => buttons.forEach((b, n) => b.setAttribute('aria-pressed', n === i));
const labels = $$('[data-zh]');
labels.forEach(el => { el.dataset.en = el.textContent });
let zh = false;
const lang = (en, cn) => zh ? cn : en;
const names = ['overview','evidence','method','results','citation'];
const header = $('#header');
function navigate() {
  header.classList.toggle('solid', scrollY > 24);
  const last = names.filter(id => document.getElementById(id).getBoundingClientRect().top < 180).pop();
  const id = window.innerHeight + scrollY >= document.documentElement.scrollHeight - 6 ? 'citation' : last;
  $$('nav a').forEach(a => a.classList.toggle('active', a.hash === '#' + id));
}
window.addEventListener('scroll', navigate, {passive:true});
function menu(toggle) {
  header.classList.toggle('open', toggle);
  $('#menu').setAttribute('aria-expanded', toggle);
}
$('#menu').onclick = () => menu(!header.classList.contains('open'));
$$('header a').forEach(a => a.addEventListener('click', () => menu(false)));
document.addEventListener('keydown', event => { if (event.key === 'Escape') menu(false) });
navigate();

// These display layers demonstrate CFA sampling. The underlying photo is a rendered image.
const studies=JSON.parse($('#studies').textContent);
const finder=$('.finder'), modes=$$('.sensor button'), cuts=$$('.cut'), plates=$('.planes');
const inverse=Array.from({length:256},(_,i)=>i/255).map(v=>(v<=.04045?v/12.92:((v+.055)/1.055)**2.4).toFixed(7)).join(' ');
$$('#camera-linear feComponentTransfer > *').forEach(el=>el.setAttribute('tableValues',inverse));
$('#explain').onclick=()=>$('#sensor-info').showModal();
let size=1, stage=0, splits=[.30,.62];
function sampleSensor(){
  if(!photo.naturalWidth)return;
  // Use one R, G or B sample per site, shown in grayscale with display encoding
  // for readability. The grid is enlarged and aligned with the same RGB view.
  const canvas=$('#mosaic'), ctx=canvas.getContext('2d',{alpha:false});
  ctx.globalCompositeOperation='source-over';
  ctx.imageSmoothingQuality='high';
  ctx.filter='url(#camera-linear)';
  ctx.drawImage(photo,0,0,canvas.width,canvas.height);
  ctx.filter='none';
  const cfa=document.createElement('canvas');
  cfa.width=cfa.height=2*size;
  const c=cfa.getContext('2d');
  ['#f00','#0f0','#0f0','#00f'].forEach((col,i)=>{
    c.fillStyle=col;
    c.fillRect((i%2)*size,Math.floor(i/2)*size,size,size);
  });
  ctx.globalCompositeOperation='multiply';
  ctx.fillStyle=ctx.createPattern(cfa,'repeat');
  ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.globalCompositeOperation='source-over';
}
$('#cfa').onclick=()=>{
  size=3-size;
  $('#cfa').setAttribute('aria-pressed',size===2);
  $('#cfa span').textContent=size===2?'Quad Bayer':'RGGB';
  sampleSensor();
  if(stage>1)chooseStage(0);
};
function placeCuts(){
  const r=finder.getBoundingClientRect(), box=plates.getBoundingClientRect();
  const slope=.225*r.width/r.height;
  finder.style.setProperty('--tilt',Math.atan(slope)+'rad');
  const middle=r.top+r.height/2, left=r.left-box.left;
  const clip=(fraction)=>{
    const topX=left+fraction*r.width+(middle-box.top)*slope, bottomX=topX-box.height*slope;
    return 'polygon(0 0,'+topX+'px 0,'+bottomX+'px 100%,0 100%)';
  };
  $('#mosaic').style.clipPath=stage===0?clip(splits[0]):'none';
  $('#linear').style.clipPath=stage===0?clip(splits[1]):'none';
  cuts.forEach((c,i)=>{
    c.style.left=100*splits[i]+'%';
    c.setAttribute('aria-valuemin',i?Math.round((splits[0]+.18)*100):5);
    c.setAttribute('aria-valuemax',i?95:Math.round((splits[1]-.18)*100));
    c.setAttribute('aria-valuenow',Math.round(splits[i]*100));
  });
  const edges=[0,...splits.map(t=>t+.225*(.5-.32)),1];
  $$('.stages b').forEach((el,i)=>{
    el.style.left=50*(edges[i]+edges[i+1])+'%';
    el.hidden=(edges[i+1]-edges[i])*r.width<([53,97,61][i]*(r.width<380 ? .82 : 1));
  });
}
function chooseStage(i){
  stage=i; press(modes,i);
  finder.dataset.mode=String(i);
  $('#cuts').hidden=!!i;
  $('#linear').hidden=!(i===0||i===2);
  $('#mosaic').hidden=i>1;
  placeCuts();
}
modes.forEach((button,i)=>button.onclick=()=>{
  if(i===0)splits=[.30,.62];
  chooseStage(i);
});
function setCut(i,v){
  const lower=i ? splits[0]+.18 : .05, upper=i ? .95 : splits[1]-.18;
  splits[i]=Math.max(lower,Math.min(upper,v));
  placeCuts();
}
cuts.forEach((cut,i)=>{
  let origin;
  cut.onpointerdown=e=>{
    if(e.button!==0)return;
    e.preventDefault();cut.setPointerCapture(e.pointerId);
    origin={x:e.clientX,start:splits[i],w:finder.clientWidth};
    cut.classList.add('held');
  };
  cut.onpointermove=e=>{
    if(cut.hasPointerCapture(e.pointerId))setCut(i,origin.start+(e.clientX-origin.x)/origin.w);
  };
  cut.onlostpointercapture=()=>cut.classList.remove('held');
  cut.onkeydown=e=>{
    const value={ArrowLeft:splits[i]-.02,ArrowRight:splits[i]+.02,Home:0,End:1}[e.key];
    if(typeof value==='number'){e.preventDefault();setCut(i,value)}
  };
});
const resizeView=new ResizeObserver(placeCuts);
resizeView.observe(finder);resizeView.observe(plates);
window.addEventListener('resize',placeCuts);
// A touch drag can suppress the browser's synthesized click on a subsequent
// tap. Handle short, single-finger taps on the viewfinder controls directly.
for (const button of $$('.finder button')){
  let start;
  button.addEventListener('touchstart',event=>{
    start=event.touches.length===1 ? event.touches[0] : null;
  },{passive:true});
  button.addEventListener('touchend',event=>{
    const end=event.changedTouches[0];
    if(!start||event.touches.length||!event.cancelable||!end||start.identifier!==end.identifier)return;
    if(Math.hypot(end.clientX-start.clientX,end.clientY-start.clientY)>10)return;
    event.preventDefault();
    start=null;
    button.click();
  },{passive:false});
}
function updateFrame(i){
  const bins=studies.hist[i],max=Math.max(...bins);
  $('#frame-id').textContent='0'+(i+1)+' / 05';
  $('#hist').setAttribute('d','M0,40 '+bins.map((v,n)=>'L'+n+','+(40-39*v/max).toFixed(2)).join(' ')+' L128,40Z');
  finder.dataset.slide=String(i);
}
updateFrame(0);
chooseStage(0);

// Original photographs, full-resolution viewer and navigation.
const thumbs = $$('#thumbs button'), photo = $('#photo'), viewer = $('#viewer');
let slide = 0, fullImage = false;
let original = false;
function restoreFrame(){
  if(!viewer.contains(plates))return;
  $('.stage').prepend(plates);
  $('.hero-wrap').append(finder);
  $('.view-area').classList.remove('inspecting');
  placeCuts();
}
viewer.addEventListener('close',restoreFrame);
function showPhoto(number, animate=true) {
  slide = (number + thumbs.length) % thumbs.length;
  const source = thumbs[slide].querySelector('img');
  $('#linear').src = photo.src = source.src;
  updateFrame(slide);
  if (animate) {
    photo.classList.remove('change');
    void photo.offsetWidth;
    photo.classList.add('change');
  }
  press(thumbs, slide);
  if (viewer.open && fullImage) fillViewer(true);
}
photo.addEventListener('load', sampleSensor);
if(photo.complete && photo.naturalWidth)sampleSensor();
thumbs.forEach((button, i) => button.onclick = () => showPhoto(i));
$$('.next,.prev').forEach(b => b.onclick = () => showPhoto(slide + (b.classList.contains('prev') ? -1 : 1)));
function fillViewer(isPhoto, figure='architecture') {
  fullImage = isPhoto;
  const img = isPhoto ? thumbs[slide].querySelector('img') : $('#'+figure+' img');
  const area = $('.view-area');
  area.classList.remove('zoomed');
  const full = img.cloneNode();
  full.loading = 'eager';
  full.onclick = e => {
    const rect = full.getBoundingClientRect();
    const x = (e.clientX-rect.left)/rect.width, y = (e.clientY-rect.top)/rect.height;
    if (area.classList.toggle('zoomed')) {
      area.scrollLeft = full.width*x-area.clientWidth/2;
      area.scrollTop = full.height*y-area.clientHeight/2;
    }
  };
  if(isPhoto && !original){
    area.classList.add('inspecting');
    if(!area.contains(plates))area.replaceChildren(plates,finder);
    requestAnimationFrame(placeCuts);
  }else{
    restoreFrame();
    area.replaceChildren(full);
  }
  $('#view-nav').hidden = !isPhoto;
  $('#counter').textContent = '0'+(slide+1)+' / 0'+thumbs.length;
  $('#view-title').textContent = isPhoto ? lang(img.alt, img.dataset.cn)+(original?'  ·  sRGB':lang('  ·  Imaging demo','  ·  成像示意')) : figure==='structure' ? lang('Fig. 4 · Regional reconstruction and decoder features','图 4 · 区域重建与解码器表征') : lang('SegDem architecture','SegDem 网络结构');
  $('#original').textContent=original ? lang('Split view','返回预览') : lang('Original sRGB','查看 sRGB 原图');
}
$('.open-photo').onclick = () => { original=false; fillViewer(true); viewer.showModal();placeCuts() };
$('#original').onclick = () => { original=!original; fillViewer(true) };
$('#structure').onclick = () => { fillViewer(false,'structure'); viewer.showModal() };
$('#architecture').onclick = () => { fillViewer(false); viewer.showModal() };
viewer.addEventListener('keydown', e => {
  if (!e.defaultPrevented && fullImage && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
    e.preventDefault();showPhoto(slide + (e.key==='ArrowRight' ? 1 : -1));
  }
});
$$('dialog').forEach(dialog => {
  dialog.querySelector('.close').onclick = () => dialog.close();
  dialog.onclick = e => {
    if(e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  };
});
$('#abstract').onclick = () => {
  $('#info-title').textContent = lang('Abstract', '英文摘要');
  $('#info').showModal();
};

// Original slide strips have a 54-pixel header above six 256 x 256 panels.
let example = 0;
function ablation(index) {
  example=index;
  press($$('#cases button'),index);
  const src = index ? 'assets/curve.png' : 'assets/lake.png';
  const captions = [lang('No pretraining','无预训练'),'SegDem',lang('Error without pretraining','无预训练误差'),lang('SegDem error','SegDem 误差')];
  $('#study-pics').replaceChildren(...[2,3,4,5].map((cell,i) => {
    const box = document.createElement('figure');
    const img = new Image(); img.src = src; img.alt=captions[i]; img.style.setProperty('--cell',cell);
    box.append(img);
    if(i<2) { const cap = document.createElement('figcaption'); cap.textContent=captions[i]; box.append(cap) }
    return box;
  }));
}
$$('#cases button').forEach((b,i) => b.onclick = () => ablation(i));
const details = [
 ['glass','Glass façade','玻璃幕墙','LSDIR','assets/glass-jd3net.png','assets/glass-segdem.png'],
 ['mesh','Window mesh','窗纱',lang('Real RAW','实拍 RAW'),'assets/mesh-jd3net.png','assets/mesh-segdem.png'],
 ['tree','Tree canopy','树冠','MIT-Hard','assets/tree-jd3net.png','assets/tree-segdem.png']
];
function comparisons() {
  const positions = $$('.compare input').map(v=>v.value);
  $('#comparisons').replaceChildren(...details.map(([id,en,cn,set,left,right],i)=>{
    const fig=document.createElement('figure');fig.className='example';
    fig.innerHTML='<div class="compare '+id+'"><img loading="lazy" src="'+right+'" alt="SegDem"><div class="before"><img loading="lazy" src="'+left+'" alt="Jd3Net"></div>'+
      '<span class="side left">Jd3Net</span><span class="side right">SegDem</span>'+
      '<div class="handle"><svg viewBox="0 0 24 24"><path d="m9 8-4 4 4 4m6-8 4 4-4 4"/></svg></div><input type="range" min="0" max="100" value="'+(positions[i]||50)+'"></div>'+
      '<figcaption><strong>'+lang(en,cn)+'</strong><span>'+(id==='mesh'?lang('Real RAW','实拍 RAW'):set)+'</span></figcaption>';
    const comp=fig.querySelector('.compare'), input=comp.querySelector('input');
    input.setAttribute('aria-label',lang('Compare Jd3Net and SegDem, '+en,'拖动比较 Jd3Net 和 SegDem，'+cn));
    input.oninput=()=>{
      comp.style.setProperty('--at',input.value+'%');
      comp.querySelector('.left').hidden=+input.value<18;
      comp.querySelector('.right').hidden=+input.value>82;
    };
    input.oninput();
    return fig;
  }));
}

// The last ten values of each paper row are the five metrics for each CFA.
const data=JSON.parse($('#bench-data').textContent);
let benchmark='LSDIR', quad=0;
// Benchmark and control rows are drawn from the revised manuscript.
let abm=0,extra=0;
function contrast() {
  const [both,only]=studies.control;
  const offset=[1,3,5][abm], unit=abm===2?'':' dB';
  $('#contrast').innerHTML=['Single Bayer','Quad Bayer'].map((name,i)=>{
    const a=only[offset+5*i], b=both[offset+5*i], delta=Number(b)-Number(a);
    const gain=(delta>0?'+':'−')+Math.abs(delta).toFixed(4);
    return '<article><span class="source">'+name+'</span><div><strong>'+gain+'<small>'+unit+'</small></strong><span>'+a+' <em>→</em> '+b+'</span></div></article>';
  }).join('');
}
function extras(){
  const {control:c,transfer:t,proxy:p}=studies;
  const title=[lang('Stage 1','第一阶段'),lang('Backbone','骨干网络'),lang('RAW input','RAW 输入')][extra];
  const names=[
    [lang('No pretraining','无预训练'),lang('Instance only','仅实例监督'),lang('DINOv2 only','仅 DINOv2'),lang('Both','两者结合')],
    ['EDMUNet','Restormer','MambaIR'],
    [lang('No proxy','无粗略重建'),lang('Bilinear proxy','双线性插值'),lang('No RAW correction','无 RAW 校正'),lang('Full model','完整模型')]
  ][extra];
  const rows=[[t[1],c[4],c[1],c[0]], [t[2],t[5],t[8]], [p[1],p[2],p[3],p[0]]][extra];
  const labels=['Single Bayer','Quad Bayer'].map(n=>'<th colspan="2">'+n+'</th>').join('');
  const metric=extra===1?'ΔPSNR':'PSNR';
  $('#other-table').innerHTML='<thead><tr><th rowspan="2">'+title+'</th>'+labels+'</tr><tr>'+
    ('<th>Linear '+metric+'</th><th>sRGB '+metric+'</th>').repeat(2)+'</tr></thead><tbody>'+
    rows.map((r,i)=>'<tr><th>'+names[i]+'</th>'+[1,3,6,8].map(j=>'<td>'+(extra===1?'+':'')+r[j]+'</td>').join('')+'</tr>').join('')+'</tbody>';
  $('#other-note').textContent=[
   lang('Tables 4 and 6 · LSDIR PSNR in dB, EDMUNet. All four runs use the same Stage 2. Instance supervision alone changes Single Bayer linear PSNR very little. Using both signals gives the highest PSNR on each layout.',
        '表 4、6 · EDMUNet 在 LSDIR 上的 PSNR（dB）。四组采用相同的第二阶段。单用实例监督时，Single Bayer 的线性 PSNR 与无预训练接近。两种监督结合在两种阵列上都取得最高 PSNR。'),
   lang('Table 4 · Whole-image PSNR gain in dB over no pretraining on LSDIR. Each pair shares the same ten-epoch reconstruction schedule. The pretrained models also use five epochs on COCO.',
        '表 4 · 在 LSDIR 上相对无预训练的全图 PSNR 增益（dB）。各组重建训练均为 10 轮，预训练模型额外使用 5 轮 COCO。'),
   lang('Table 5 and Appendix H · EDMUNet on LSDIR, PSNR in dB. Removing RAW correction costs 4.1498 dB in Quad Bayer linear RGB. With a bilinear proxy, Restormer and MambaIR reach 45.2146 and 45.3013 dB on Single Bayer in linear RGB.',
        '表 5 与附录 H · EDMUNet 在 LSDIR 上的 PSNR（dB）。去掉 RAW 校正后，Quad Bayer 的线性 PSNR 下降 4.1498 dB。使用双线性插值时，Restormer 与 MambaIR 在 Single Bayer 上的线性 PSNR 分别为 45.2146 和 45.3013 dB。')
  ][extra];
}
for(const key of ['abmetric','extra']){
 const buttons=$$('#'+key+' button');
 buttons.forEach((b,i)=>b.onclick=()=>{
    press(buttons,i);
    if(key==='abmetric'){abm=i;contrast()}else{extra=i;extras()}
 });
}
function table() {
  const real=benchmark==='Real RAW', timed=benchmark==='LSDIR';
  const rows=data[benchmark].map(row=>[row[0],...row.slice(1+quad*5,6+quad*5)]);
  const best=[1,2,3,4,5].map(i=>((i===5||real&&i===1) ? Math.min : Math.max)(...rows.map(r=>Number(r[i]))));
  const method='<th rowspan="2">'+lang('Method','方法')+'</th>';
  const cost=timed?'<th rowspan="2">'+lang('Params (M)','参数量 (M)')+'</th><th rowspan="2">'+lang('Time (ms)','耗时 (ms)')+'</th>':'';
  const metrics=real?['NIQE ↓','MUSIQ ↑','MANIQA ↑','TOPIQ ↑','AFINE-NR ↓']:['PSNR ↑','SSIM ↑','PSNR ↑','SSIM ↑','LPIPS ↓'];
  const group=real?'<th colspan="5">'+(quad?'MIPI 2022 · Quad Bayer':'ZRR-Huawei · RGGB')+'</th>':'<th colspan="2">Linear RGB</th><th colspan="3">sRGB</th>';
  $('#metrics thead').innerHTML='<tr>'+method+cost+group+'</tr><tr>'+metrics.map(x=>'<th>'+x+'</th>').join('')+'</tr>';
  $('#metrics caption').textContent=benchmark+' · '+(quad?'Quad':'Single')+' Bayer';
  $('#metrics tbody').replaceChildren(...rows.map(([method,...values])=>{
    const tr=document.createElement('tr');
    if(method.startsWith('SegDem')) tr.className='ours';
    const label=document.createElement('th');label.scope='row';label.textContent=method;tr.append(label);
    if(timed)studies.timing[method].forEach(v=>{const td=document.createElement('td');td.textContent=v;td.className='cost';tr.append(td)});
    values.forEach((value,i)=>{
      const td=document.createElement('td');td.textContent=value;
      if(+value===best[i])td.className='best';
      tr.append(td);
    });
    return tr;
  }));
  $('#bench-label').textContent={
    'LSDIR':lang('Table 1 · Synthetic RAW from the held-out LSDIR split. Each reconstruction is evaluated in linear RGB and after the same sRGB rendering.',
                  '表 1 · LSDIR 测试集的合成 RAW，分别报告线性 RGB 与统一渲染后的 sRGB 指标。'),
    'MIT-Hard':lang('Table 3 · Fine, repeating patterns make this a stress test for moiré and false color. SegDem(R) leads all five metrics on both arrays.',
                    '表 3 · 在容易产生摩尔纹和伪色的细密重复纹理上，SegDem(R) 在两种阵列的五项指标中均取得最佳结果。'),
    'SANet':lang('Appendix B · For this external test, clean linear RGB references from SANet pixel-shift captures are re-mosaiced without added noise. These pairs are held out from training and model selection.',
                 '附录 B · 对 SANet 像素位移实拍得到的干净线性 RGB 参考图重新采样，不添加噪声。该外部配对测试集不参与训练和选模。'),
    'Real RAW':quad?lang('Table 2 · 70 native Quad Bayer frames from MIPI 2022, 1800 × 1200. No-reference quality metrics on rendered sRGB.',
                        '表 2 · MIPI 2022 的 70 帧原生 Quad Bayer，1800 × 1200。使用渲染后的 sRGB 计算无参考质量指标。'):
                      lang('Table 2 · 1,204 native RGGB frames from ZRR-Huawei, 448 × 448. No-reference quality metrics on rendered sRGB.',
                        '表 2 · ZRR-Huawei 的 1,204 帧原生 RGGB，448 × 448。使用渲染后的 sRGB 计算无参考质量指标。')
  }[benchmark];
  $('#bench-note').textContent=lang('Best reconstruction scores are highlighted. ','高亮表示该列最优重建结果。')+
    (real?'':lang('PSNR is measured in dB. ','PSNR 单位为 dB。'))+
    lang('E, R and M denote EDMUNet, Restormer and MambaIR.','E、R、M 分别表示 EDMUNet、Restormer 和 MambaIR。');
  $('#speed').hidden=!timed;
}


for(const key of ['dataset','layout']){
 const buttons=$$('#'+key+' button');
 buttons.forEach((b,i)=>b.onclick=()=>{
   press(buttons,i);
   if(key==='dataset')benchmark=b.textContent;else quad=i;
   table();
 });
}
table();
let timer;
$('#copy').onclick=async()=>{
  const node=$('#bib'), label=$('#copy span');
  let success=false;
  try { await navigator.clipboard.writeText(node.textContent);success=true }
  catch {
    const selection=window.getSelection();
    selection.selectAllChildren(node);
    try{success=document.execCommand('copy')} catch {}
    if(success)selection.removeAllRanges();
  }
  label.textContent=success?lang('Copied','已复制'):lang('Press Ctrl+C','按 Ctrl+C 复制');
  $('#copied').textContent=label.textContent;
  clearTimeout(timer);
  timer=setTimeout(()=>{label.textContent=lang('Copy BibTeX','复制 BibTeX')},2400);
};
function translate(){
  document.documentElement.lang=zh?'zh-CN':'en';
  labels.forEach(el=>el.textContent=zh?el.dataset.zh:el.dataset.en);
  $('#lang').setAttribute('aria-label',lang('切换至中文','Switch to English'));
  ablation(example);
  comparisons();
  table(); contrast(); extras();
}
$('#lang').onclick=()=>{zh=!zh;translate();menu(false)};
translate();
