"""Render README plates from live recipes. Run: python -m tools.plates (Windows fonts)."""
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from resvg_py import svg_to_bytes
from io import BytesIO
from pathlib import Path
import base64
from mojigraft import Recipe,library
from build import gallery

out=Path('assets');book=library();recipes=gallery()
ink='#1d1737';purple='#7045d5';mute='#655f7c'

def font(face,n):return ImageFont.truetype('C:/Windows/Fonts/'+face+'.ttf',n)
def txt(x,y,s,n,face='arial',color=ink,anchor='lm'):
    d.text((x,y),s,font=font(face,n),fill=color,anchor=anchor)
def stroke(x,y,x1,y1,color='#cec9df',width=2):d.line((x,y,x1,y1),fill=color,width=width)
def image(url):return Image.open(BytesIO(base64.b64decode(url.split(',')[1]))).convert('RGBA')
def render(r):return Image.open(BytesIO(svg_to_bytes(svg_string=r.svg(),width=660,height=660,skip_system_fonts=True))).convert('RGBA')
def paste(im,x,y,w,shadow=False):
    im=im.crop(im.getbbox());im.thumbnail((w,w),Image.Resampling.LANCZOS)
    px=x-im.width//2;py=y-im.height//2
    if shadow:
        alpha=Image.new('L',(im.width+128,im.height+128));alpha.paste(im.getchannel('A'),(64,64));alpha=alpha.filter(ImageFilter.GaussianBlur(19)).point(lambda p:p*.19)
        canvas.paste('#4e2579',(px-64,py-44,px+im.width+64,py+im.height+84),alpha)
    canvas.paste(im,(px,py),im)
def star(x,y,r,color):
    d.polygon([(x,y-r),(x+r*.26,y-r*.26),(x+r,y),(x+r*.26,y+r*.26),(x,y+r),(x-r*.26,y+r*.26),(x-r,y),(x-r*.26,y-r*.26)],fill=color)

def plate(h,bg):
    global canvas,d
    canvas=Image.new('RGB',(1920,h),bg);d=ImageDraw.Draw(canvas)

def save(name):canvas.save(out/(name+'.png'),optimize=True)

plate(918,'#f5f2ff')
for y in range(918):
    t=y/918;stroke(0,y,1920,y,tuple(round(u+(v-u)*t) for u,v in zip((251,249,255),(232,226,255))),1)
txt(83,141,'Moji',156,'georgiab');w=font('georgiab',156).getlength('Moji');txt(83+w-2,141,'Graft',156,'georgiaz',purple)
star(932,66,28,purple);star(968,105,14,'#f47a50')
txt(1832,111,'Compositional Emoji Synthesis',49,'georgia',ink,'rm');txt(1832,181,'SHAPE    /    SURFACE    /    EXPRESSION',28,'consola',purple,'rm')
stroke(85,274,1835,274)
for j,i in enumerate([1,2,26,7,13]):
    x=251+j*355;r=recipes[i];paste(render(r),x,508,309,True)
    layers=[image(book[g+'s'][k]['base' if g=='host' else 'icon']) for g,k in [('host',r.host),('material',r.material),('face',r.face),('hat',r.hat)] if k!='none']
    n=len(layers);step=86 if n==4 else 102
    d.rounded_rectangle((x-162,732,x+162,840),54,'#ffffff')
    for k,a in enumerate(layers):
        xx=int(x+step*(k-(n-1)/2));paste(a,xx,786,57 if n==4 else 66)
        if k:txt(xx-step//2,786,'+',26,'arial',mute,'mm')
save('mojigraft')
plate(960,'#faf9f6')
for i,(title,sub,rs) in enumerate([
    ('Surface','Fixed body & face',[Recipe('ghost',m,'grin') for m in ('none','cosmos','melon','candy','mint','tiger')]),
    ('Expression','Fixed body & surface',[Recipe('rabbit','spectrum',f) for f in ('smile','wink','grin','tongue','please','cool')]),
    ('Body','Fixed surface & face',[Recipe(h,'berry','grin') for h in ('apple','bear','jelly','alien','hamster','peach')])]):
    y=i*320+160
    if i:stroke(52,y-160,1868,y-160,'#dfdcd9')
    txt(62,y-71,'0'+str(i+1)+'   /',26,'consolab',purple);txt(62,y-5,title,49,'georgia');txt(62,y+62,sub,26,'arial',mute)
    for j,r in enumerate(rs):paste(render(r),478+j*256,y,193)
save('controls')
plate(552,'#1b1730')
for j,(caption,im) in enumerate([('Body',image(book['hosts']['ghost']['base'])),('Silhouette',image(book['hosts']['ghost']['mask'])),('Material',render(Recipe('ghost','cosmos','grin',strength=100))),('Expression',image(book['faces']['wink']['face'])),('Composition',render(Recipe('ghost','cosmos','wink')))]):
    x=218+j*371
    if j==2:
        import dataclasses
        node=book['hosts']['ghost'];old=node['detail'];node['detail']=node['rim'];im=render(Recipe('ghost','cosmos'));node['detail']=old
    if j==3:d.ellipse((x-132,105,x+132,369),'#bab0f0')
    paste(im,x,237,260)
    if j:txt(x-185,237,'→' if j!=3 else '+',52,'arial','#c2a8ff','mm')
    txt(x,451,caption,37,'georgia','#f8f5ff','mm')
save('layers')
plate(1450,'#f8f7fb')
for i,r in enumerate(recipes):paste(render(r),155+i%8*230,152+i//8*230,184)
save('atlas')
