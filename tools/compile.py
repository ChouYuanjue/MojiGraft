"""Compile Fluent artwork into independent lighting, silhouette and feature passes."""
import base64, io, json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from fetch import REV

# Source, localized label, anchor (x,y), expression width, protected ellipses, headwear anchor
HOSTS = {
 'cat':('cat_face','猫',128,155,122,[(96,148,10,15),(160,148,10,15),(128,169,13,11),(128,199,43,27),(36,188,23,34),(220,188,23,34)],(128,87)),
 'bear':('bear','熊',128,159,133,[(96,132,10,16),(160,132,10,16),(128,182,44,38)],(128,59)),
 'pig':('pig_face','小猪',128,150,126,[(92,130,9,14),(164,130,9,14),(128,174,41,31)],(128,55)),
 'hamster':('hamster','仓鼠',128,171,117,[(96,156,9,15),(160,156,9,15),(128,198,27,24)],(128,91)),
 'mouse':('mouse_face','小鼠',128,166,99,[(96,179,9,15),(160,179,9,15),(128,212,19,15),(76,222,31,18),(180,222,31,18)],(128,105)),
 'rabbit':('rabbit_face','兔子',128,161,108,[(104,148,9,15),(152,148,9,15),(128,186,36,27),(54,186,36,23),(202,186,36,23)],(128,92)),
 'ghost':('ghost','幽灵',128,104,112,[(100,68,16,16),(156,68,16,16),(128,117,48,40)],(128,35)),
 'alien':('alien','外星人',128,140,151,[(77,131,46,47),(179,131,46,47),(128,201,27,14)],(128,32)),
 'octopus':('octopus','章鱼',128,107,119,[(51,108,16,16),(205,108,16,16)],(128,46)),
 'jelly':('jellyfish','水母',128,88,93,[],(128,34)),
 'apple':('red_apple','苹果',128,157,130,[(94,45,52,24)],(149,70)),
 'peach':('peach','桃子',128,140,123,[(125,31,90,25)],(128,57)),
 'lemon':('lemon','柠檬',144,140,121,[(65,38,55,26)],(141,51)),
}
MATERIALS={
 'cosmos':('milky_way','星河'), 'melon':('watermelon','西瓜'), 'bee':('honeybee','蜜蜂'), 'cap':('mushroom','蘑菇'),
 'mint':('snowflake','冰晶'), 'candy':('candy','糖果'), 'berry':('strawberry','草莓'), 'tiger':('tiger','虎纹'),
 'bloom':('cherry_blossom','樱花'), 'spectrum':('rainbow','彩虹'), 'cookie':('cookie','曲奇'), 'kiwi':('kiwi_fruit','奇异果')}
FACES={'smile':('smiling_face_with_smiling_eyes','微笑'),'wink':('winking_face','眨眼'),'tongue':('face_with_tongue','吐舌'),'grin':('grinning_face','大笑'),'cool':('smiling_face_with_sunglasses','墨镜'),'please':('pleading_face','恳求')}
HATS={'crown':('crown','皇冠'),'bow':('ribbon','蝴蝶结'),'hat':('top_hat','礼帽'),'flower':('cherry_blossom','樱花'),'grad':('graduation_cap','学士帽'),'fly':('butterfly','蝴蝶')}


def read(n): return np.array(Image.open('raw/'+n+'.png').convert('RGBA'))
def byte(x): return np.clip(x,0,255).astype('uint8')
def png(x):
    buf=io.BytesIO(); Image.fromarray(x).save(buf,format='PNG',optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
def blur(a,sigma):return cv2.GaussianBlur(a,(0,0),sigma)

def passes(n,regions):
    im=read(n); rgb=im[:,:,:3].copy(); a=im[:,:,3]
    y,x=np.mgrid[:256,:256]
    mask=np.zeros_like(a)
    for u,v,w,h in regions:
        mask[((x-u)/w)**2+((y-v)/h)**2<1]=255
    # Isolate high-frequency details; inpaint them out of the low-frequency light pass.
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    cut=mask.copy()
    if n in ('cat_face','mouse_face','rabbit_face'):
        cut[(x<75)|(x>181)]=0
    if n in ('red_apple','lemon','peach'): cut[:]=0
    if n=='octopus':
        # Remove both protruding eyes on expression swaps.
        cv2.circle(cut,(51,108),17,255,-1);cv2.circle(cut,(205,108),17,255,-1)
    clean=cv2.inpaint(rgb,cut,6,cv2.INPAINT_TELEA)
    if n=='alien':clean=cv2.inpaint(rgb,cut,6,cv2.INPAINT_NS)
    if n not in ('octopus','red_apple','lemon','peach'):
        wide=cv2.dilate(cut,np.ones((9,9),'uint8'))
        # Normalized Gaussian interpolation avoids sampling transparent pixels.
        valid=((wide==0)&(a>230)).astype(float)
        g=blur(valid,22)
        interp=blur(rgb*valid[:,:,None],22)/(g[:,:,None]+1e-7)
        clean=byte(interp)
    cm=blur(cv2.dilate(cut,np.ones((7,7),"uint8")),3.5)/255
    clean=byte(clean*cm[:,:,None]+rgb*(1-cm[:,:,None]))
    light=cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY).astype(float)
    light=blur(light*(a/255),2)/(blur(a.astype(float)/255,2)+1e-6)
    inside=light[a>200]; base=np.percentile(inside,58)
    lit=np.clip((light-base)/max(52,np.std(inside)*2.6),-1,1)
    # Simulate a broad softbox and darken the silhouette edge in thick regions.
    distance=cv2.distanceTransform((a>120).astype('uint8'),cv2.DIST_L2,5)
    rimlight=np.clip(1-distance/23,0,1)**2
    glow=np.exp(-((x-173)**2/4200+(y-67)**2/2800))
    lit=np.clip(lit*.72+.54*glow-.32*rimlight+.09,-1,1)
    shade=byte(np.abs(lit)*np.where(lit>0,130,128))
    shade[a==0]=0
    keep=blur(mask,1.6)
    if n in ('red_apple','lemon','peach'):keep=blur(((rgb[:,:,1].astype(float)>rgb[:,:,0]*.94)&(y<73)&(mask>0)).astype('uint8')*255,1.)
    if n in ('cat_face','bear','pig_face','hamster','mouse_face','rabbit_face','ghost','alien'):
        diff=np.abs(rgb.astype(float)-clean).max(2)
        keep=byte(keep*np.where(cut>0,np.clip((diff-4)/22,0,1),1))
    if n not in ('red_apple','peach','lemon'):
        r,g,b=rgb.astype(float).transpose(2,0,1)
        if n=='cat_face': fg=(g<112)|(r<157)|(b>110)
        elif n=='ghost':fg=(g<145)
        elif n=='rabbit_face':fg=(g<148)|((g<175)&((x<80)|(x>176))&(y>160))
        elif n=='mouse_face':fg=(g<154)|((g<180)&(r>195)&(y>195))
        elif n=='hamster':fg=(g<101)
        elif n=='alien':fg=(r-g>-21)
        elif n=='bear':fg=(g>130)|(r<115)|((r>155)&(y>160))
        elif n=='pig_face':fg=(g<89)|((r>249)&(g>150))
        else:fg=(r<133)
        simple=byte(fg*(mask>0)*255)
        if n in ('bear','pig_face'):
            cv2.ellipse(simple,(128,181 if n=='bear' else 174),(40,34) if n=='bear' else (37,27),0,0,360,255,-1)
        keep=blur(simple,.7)
    rim=keep.copy();rim[cv2.dilate(cut,np.ones((5,5),"uint8"))>0]=0
    blank_a=a.copy()
    if n=='octopus':
        rim[:]=0
        body=(np.abs(x-128)<(77-((y-104)/11)**2))
        blank_a[(y>84)&(y<132)&~body]=0
        for v in range(89,127):
            for u in range(31,70):
                if cut[v,u]:clean[v,u]=rgb[v,72]
                if cut[v,256-u]:clean[v,256-u]=rgb[v,184]
    if n in ('cat_face','mouse_face','rabbit_face'):
        border=((x<79)|(x>177))&(y>151)
        edge=np.minimum(x,255-x)
        line_a,line_b={
            'cat_face':(156+.45*edge,222-.45*edge),
            'mouse_face':(212,260-.46*edge),
            'rabbit_face':(172,210-.27*edge)}[n]
        width=4 if n!='cat_face' else 5
        whisker=border & (a>25) & ((abs(y-line_a)<width)|(abs(y-line_b)<width))
        if n=='cat_face':whisker &= rgb[:,:,1]<137
        elif n=='mouse_face':whisker &= rgb[:,:,1]<158
        else:whisker &= rgb[:,:,1]<180
        whisker &= ((x<64)|(x>192)) if n=='cat_face' else ((x<81)|(x>175))
        if n=='mouse_face':whisker &= y>201
        rim[border]=byte(whisker[border]*255)
        keep[border]=rim[border]
    return dict(base=png(im),blank=png(np.dstack((clean,blank_a))),mask=png(np.dstack((np.full_like(a,255),a))),swapmask=png(np.dstack((np.full_like(a,255),blank_a))),
                shade=png(np.dstack((np.where(lit>0,255,0).astype('uint8'),shade))),
                detail=png(np.dstack((rgb,np.minimum(a,keep)))),rim=png(np.dstack((rgb,np.minimum(a,rim)))))


def expression(name):
    im=read(name);r,g,b,a=im.astype(float).transpose(2,0,1)
    y,x=np.mgrid[:256,:256]
    fg=(r<175)|(b>125)|((g<92)&(b>70))
    fg &= (y<210)&(a>120)
    if name=='face_with_tongue': fg|=((x-128)**2/39**2+(y-197)**2/33**2<1)
    if name=='smiling_face_with_sunglasses':fg=(b>r*.72)&(a>80)&(y<188)
    _,labels,stats,_=cv2.connectedComponentsWithStats(fg.astype('uint8'))
    valid=[i for i,s in enumerate(stats) if i and s[4]>180 and s[1]>28]
    mask=byte(np.isin(labels,valid)*255)
    paths,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask,paths,-1,255,-1)
    im[:,:,3]=np.minimum(im[:,:,3],blur(mask,.65))
    return png(im)


def compile_book():
    book={'revision':REV,'hosts':{},'materials':{},'faces':{},'hats':{}}
    for k,(n,z,x,y,w,regions,top) in HOSTS.items():
        book['hosts'][k]=dict(en=k.title(),zh=z,anchor=[x,y,w],top=top,source=n,**passes(n,regions))
    for group,items in [('materials',MATERIALS),('faces',FACES),('hats',HATS)]:
        for k,(n,z) in items.items():
            node=dict(en=k.title(),zh=z,source=n,icon=png(read(n)))
            if group=='faces':node['face']=expression(n)
            book[group][k]=node
    from textile import fabric
    for key,node in book['materials'].items():node['svg']=fabric(key)
    book['license']=Path('assets/LICENSE-Fluent.txt').read_text('utf8').strip()
    Path('mojigraft/book.json').write_text(json.dumps(book,ensure_ascii=False,separators=(',',':')),'utf8')

if __name__=='__main__':compile_book()
