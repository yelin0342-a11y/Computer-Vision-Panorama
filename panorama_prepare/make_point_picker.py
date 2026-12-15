"""Generate a standalone HTML click tool; no algorithm-selected points are shown."""
import argparse, base64, json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',default='/content/final_data');p.add_argument('--out',default='/content/checkpoints_tool.html');a=p.parse_args()
root=Path(a.data); pairs=[]
for directory,prefix in [(root/'set1',''),(root/'intervals'/'60','E7ref_')]:
    files=sorted(directory.glob('frame_*.jpg'))
    if len(files)<2:raise ValueError(f'Need frames in {directory}')
    for i in range(len(files)-1):
        def uri(f):return 'data:image/jpeg;base64,'+base64.b64encode(f.read_bytes()).decode()
        pairs.append({'key':f'{prefix}{i}-{i+1}','left':uri(files[i]),'right':uri(files[i+1])})
html='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Manual checkpoints</title><style>
body{font:16px system-ui;background:#f5f6fa;color:#222;margin:24px} .row{display:flex;gap:12px} .panel{width:49%;position:relative;align-self:flex-start} img{width:100%;display:block} canvas{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair} button{padding:10px;margin:4px} #status{font-weight:bold} .hint{max-width:950px}</style>
<h2>수동 대응점 지정 (E3 / E7)</h2><p class="hint">왼쪽 사진에서 점 하나를 클릭하고 오른쪽 사진에서 동일한 물리 위치를 클릭하세요. 창문 모서리, 난간 연결부 등 겹치는 영역 전체에 분산된 서로 다른 점 5쌍이 필요합니다. 반복 계단 무늬는 실제 같은 계단인지 확인하세요. 확대하려면 브라우저 확대 기능을 사용하세요. E7ref는 60프레임 간격의 독립 수동 참조입니다.</p>
<div id="status"></div><div class="row"><div class="panel"><img id="a"><canvas id="ca"></canvas></div><div class="panel"><img id="b"><canvas id="cb"></canvas></div></div>
<button id="prev">이전 쌍</button><button id="undo">한 점 취소</button><button id="clear">현재 쌍 초기화</button><button id="next">다음 쌍</button><button id="save">checkpoints.json 저장</button><p id="msg"></p>
<script>const pairs=__PAIRS__; let index=0, data={},pending=null;
const $=id=>document.getElementById(id); const key=()=>pairs[index].key; const pts=()=>data[key()]??(data[key()]=[]);
function draw(){for(const [i,c] of ['ca','cb'].entries()){let canvas=$(c),im=$(i?'b':'a');if(!im.naturalWidth)continue;canvas.width=im.naturalWidth;canvas.height=im.naturalHeight;let ctx=canvas.getContext('2d');let mark=(x,y,n)=>{ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.strokeStyle='#ff3333';ctx.lineWidth=3;ctx.stroke();ctx.font='20px sans-serif';ctx.fillStyle='#ff3333';ctx.fillText(n,x+9,y-5)};pts().forEach((r,j)=>mark(r[i*2],r[i*2+1],j+1));if(!i&&pending)mark(...pending,pts().length+1);} $('status').textContent=`${index+1}/${pairs.length} | ${key()} | ${pts().length}/5쌍 | ${pending?'오른쪽 클릭':'왼쪽 클릭'}`;}
function show(){pending=null;$('a').src=pairs[index].left;$('b').src=pairs[index].right;draw();}
$('a').onload=draw;$('b').onload=draw;
for(const [i,c] of ['ca','cb'].entries())$(c).onclick=e=>{if(pts().length>=5)return;let r=e.target.getBoundingClientRect();let x=Math.round((e.clientX-r.left)*e.target.width/r.width),y=Math.round((e.clientY-r.top)*e.target.height/r.height);x=Math.max(0,Math.min(e.target.width-1,x));y=Math.max(0,Math.min(e.target.height-1,y));if(i===0){pending=[x,y]}else if(pending){pts().push([...pending,x,y]);pending=null;} draw();};
$('undo').onclick=()=>{if(pending)pending=null;else pts().pop();draw()};$('clear').onclick=()=>{data[key()]=[];pending=null;draw()};$('prev').onclick=()=>{if(index>0){index--;show()}};$('next').onclick=()=>{if(pts().length!==5){$('msg').textContent='먼저 5쌍을 지정하세요.';return}if(index<pairs.length-1){index++;show()}else $('msg').textContent='마지막 쌍입니다. 저장하세요.'};
$('save').onclick=()=>{let missing=pairs.filter(p=>(data[p.key]||[]).length!==5);if(missing.length){$('msg').textContent='아직 미완료: '+missing.map(p=>p.key).join(', ');return}let link=document.createElement('a');let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));link.href=url;link.download='checkpoints.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};show();</script></html>'''
Path(a.out).write_text(html.replace('__PAIRS__',json.dumps(pairs)),encoding='utf-8');print(f'{len(pairs)} pairs -> {a.out}')
