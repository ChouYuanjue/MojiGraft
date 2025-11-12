'use strict';
const $=id=>document.getElementById(id), keys=Object.keys;
let zh=navigator.language.startsWith('zh'), page=0;
const t=(a,b)=>zh?b:a, name=o=>zh?o.zh:o.en;
const defaults={host:'cat',material:'cosmos',face:'grin',hat:'none',strength:100,size:100,lift:0,version:1};
const fields=['host','material','face','hat'];
const groups=k=>book[k+'s'];
const options=k=>[...(k==='host'?[]:['none']),...keys(groups(k))];
function valid(r){return r && keys(r).length===8 && fields.every(k=>options(k).includes(r[k])) && r.version===1 && [['size',75,120],['strength',0,100],['lift',-12,12]].every(([k,a,b])=>Number.isInteger(r[k])&&r[k]>=a&&r[k]<=b)}
let current={...defaults};
function openRecipe(r){if(!valid(r))throw Error('Recipe'); current={...r}; page=0;render();scrollTo(0,0)}
function svg(r){
 if(!valid(r))throw Error('Recipe');
 const h=book.hosts[r.host],f=book.faces[r.face],m=book.materials[r.material],a=book.hats[r.hat];
 const img=(src,x=0,y=0,w=256)=>`<image x="${x}" y="${y}" width="${w}" height="${w}" href="${src}"/>`;
 const [tx,ty]=h.top, hw=['hat','grad'].includes(r.hat)?97:82, hy=ty-hw*.84;
 const dy=a?Math.min(76,Math.max(32,Math.round(4-hy))):32;
 let out=`<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 320 320"><metadata>${JSON.stringify(r)}</metadata><!-- ${book.license} --><g transform="translate(32 ${dy})">`+img(f?h.blank:h.base);
 if(m&&r.strength)out+=`<defs><mask id="shape" maskUnits="userSpaceOnUse" x="0" y="0" width="256" height="256">${img(f?h.swapmask:h.mask)}</mask></defs><g id="material" opacity="${r.strength/100}" mask="url(#shape)">${m.svg}${img(h.shade)}${img(f?h.rim:h.detail)}</g>`;
 if(f){let [x,y,w]=h.anchor;w*=r.size/100*(r.face==='cool'?1.05:1.24);out+=img(f.face,x-w/2,y-r.lift-w*(r.face==='cool'?.44:.5),w)}
 if(a)out+=img(a.icon,tx-hw/2,hy,hw);
 return out+'</g></svg>';
}
const urls=[];
function source(r){const x=URL.createObjectURL(new Blob([svg(r)],{type:'image/svg+xml'}));urls.push(x);return x}
const pic=r=>`<img alt="${r.host} ${r.material} ${r.face} ${r.hat}" src="${source(r)}">`;
function download(blob,ext){let a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='mojigraft-'+current.host+'.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)}
async function raster(r,size=1024){let im=new Image();im.src=source(r);await im.decode();let c=document.createElement('canvas');c.width=c.height=size;c.getContext('2d').drawImage(im,0,0,size,size);return c}
async function save(ext){
 if(ext==='svg')download(new Blob([svg(current)],{type:'image/svg+xml'}),ext);
 else if(ext==='json')download(new Blob([JSON.stringify(current,null,2)],{type:'application/json'}),ext);
 else (await raster(current)).toBlob(b=>download(b,'png'));
}
const rand=a=>a[Math.floor(Math.random()*a.length)];
function shuffle(){current={...defaults,host:rand(options('host')),material:rand(keys(book.materials)),face:rand(keys(book.faces)),hat:Math.random()<.6?'none':rand(keys(book.hats))};render()}
function change(k,v){current[k]=v;render()}
function group(k,i){let data=groups(k);return `<label><b>${[t('Body','主体'),t('Surface','材质'),t('Expression','表情'),t('Accessory','配饰')][i]}</b><span>${current[k]==='none'?t('Original','原样'):name(data[current[k]])}</span></label><div class="opts">`+options(k).map(v=>{const o=data[v],title=o?name(o):t('Original','原样');return `<button aria-label="${title}" title="${title}" class="${v===current[k]?'on':''}" onclick="change('${k}','${v}')">${o?`<img src="${o.icon||o.base}" alt="">`:'∅'}</button>`}).join('')+'</div>'}
function range(k,a,b,label){return `<label>${label}<input type="range" min="${a}" max="${b}" value="${current[k]}" oninput="current.${k}=+this.value;this.nextSibling.textContent=this.value;$('preview').src=source(current)"><output>${current[k]}</output></label>`}
function tiles(list){return list.map(r=>`<button onclick='openRecipe(${JSON.stringify(r)})'>${pic(r)}</button>`).join('')}
const recipes=book.gallery;
function editor(){return `<div class="bar sub"><h2>${t('Compose a sticker','制作贴纸')}</h2><div><button onclick="$('file').click()">${t('Open recipe','导入配方')}</button> <button onclick="openRecipe(defaults)">${t('Reset','重置')}</button></div></div><div class="editor" id="editor"><div><div class="preview"><span class="tag">${t('Live','实时预览')} / 01</span><button onclick="shuffle()">↻ ${t('Shuffle','随机')}</button><img id="preview" alt="Sticker" src="${source(current)}"></div><div class="tray">${fields.map(k=>groups(k)[current[k]]).filter(Boolean).map(o=>`<img alt="${name(o)}" src="${o.base||o.icon}">`).join('<b>+</b>')}</div><div class="rail"><button class="dark" onclick="save('png')">↓ PNG</button><button onclick="save('svg')">↓ SVG</button><button onclick="save('json')">↓ ${t('Recipe','配方')}</button><button onclick="share()">${t('Copy link','复制链接')}</button></div><div id="status"></div></div><div>${fields.map(group).join('')}${range('strength',0,100,t('Surface mix','材质强度'))}${current.face!=='none'?range('size',75,120,t('Face scale','五官大小'))+range('lift',-12,12,t('Lift','垂直偏移')):''}</div></div><div class="sectionline bar"><h2>${t('From the atlas','精选作品')}</h2><button onclick="go(1)">${t('View all','更多')} →</button></div><div class="grid" id="featured">${tiles(recipes.slice(0,8))}</div>`}
function atlas(){return `<small>02 / Atlas</small><h1>${t('One edit away','从作品开始')}</h1><p>${t('Open any of these 48 compositions to edit its layers.','选择任意一张作品，即可载入对应配方，逐层修改。')}</p><div class="grid">${tiles(recipes)}</div>`}
function inside(){return `<article><small>03 / Method</small><h1>${t('What should survive an edit?','换掉材质，还能认出它吗？')}</h1><p>${t('A cat can wear a night sky without losing its ears. We separate the outline, the light falling across the surface, and the features that make a face readable. Each layer answers a different part of the request.','一只猫披上星空，耳朵仍该是原来的样子。我们把轮廓、表面明暗和五官分开处理，让每次编辑只影响指定的图层。')}</p><div class="plate">${['base','mask','shade','detail'].map((k,i)=>`<div style="${i===1?'background:#e4ddfc':''}"><img src="${book.hosts.cat[k]}" alt="${k}"><small>${[t('Input','主体'),t('Mask','轮廓'),t('Relief','明暗'),t('Features','五官')][i]}</small></div>`).join('')}</div><h2>${t('Hold the shape. Vary the surface.','固定外形，改变表面。')}</h2><div class="plate">${['cosmos','candy','mint','spectrum'].map(material=>pic({...defaults,material})).join('')}</div><p>${t('The pattern is drawn in vector paths. A silhouette clips it, a luminance pass restores shading, and a feature layer restores details such as whiskers. The face can then be replaced using the body’s anchor.','矢量图案先按主体轮廓裁切，再叠加从原图提取的明暗和胡须等细节。表情根据每个主体的锚点定位，可以独立替换。')}</p><h2>${t('Hold the surface. Vary the face.','固定材质，改变表情。')}</h2><div class="plate">${['wink','please','grin','cool'].map(face=>pic({...defaults,host:'ghost',material:'spectrum',face})).join('')}</div><p>${t('A JSON recipe names each layer and records the three sliders. Open it here or pass it to the Python renderer. SVG exports retain vector patterns and embed the raster artwork.','JSON 配方记录每层选项和三个滑块的值。网页和 Python 都能读取。SVG 保留矢量纹理，并内嵌位图素材。')}</p><button class="dark" onclick="go(0)">${t('Try it','试试看')} →</button></article>`}
function go(i){page=i;render();scrollTo(0,0)}
function render(){
 urls.splice(0).forEach(x=>URL.revokeObjectURL(x));document.documentElement.lang=zh?'zh-CN':'en';$('lang').textContent=zh?'EN':'中文';
 $('nav').innerHTML=[t('Studio','工作台'),t('Atlas','图鉴'),t('Method','原理')].map((s,i)=>`<button class="${i===page?'on':''}" onclick="go(${i})">${s}</button>`).join('');
 $('app').innerHTML='<section>'+[editor,atlas,inside][page]()+'</section>';
 $('foot').textContent=t('Rendered on this device','在本机完成渲染');
}
async function share(){const url=location.href.split('#')[0]+'#'+encodeURIComponent(JSON.stringify(current));try{await navigator.clipboard.writeText(url);$('status').textContent=location.protocol==='file:'?t('Copied · local file link','已复制本机文件链接'):t('Link copied','已复制链接')}catch{prompt(t('Copy link','复制链接'),url)}}
$('file').onchange=async e=>{try{openRecipe(JSON.parse(await e.target.files[0].text()))}catch{alert(t('Invalid recipe','配方无效'))}e.target.value=''};
$('lang').onclick=()=>{zh=!zh;render()};$('license').textContent=book.license;
function loadHash(){try{const r=JSON.parse(decodeURIComponent(location.hash.slice(1)));if(valid(r))return openRecipe(r)}catch{}render()}
window.onhashchange=loadHash;loadHash();
