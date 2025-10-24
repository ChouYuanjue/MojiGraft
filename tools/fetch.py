from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
REV='1ffb34c752ecf5d402f04cfb4b392c77f57c54bc'
def get(n):
    name=n.lower().replace(' ','_')
    dst=Path('raw')/(name+'.png')
    if dst.exists():return
    url=f'https://raw.githubusercontent.com/microsoft/fluentui-emoji/{REV}/assets/{n.replace(" ","%20")}/3D/{name}_3d.png'
    if subprocess.run(['curl','--max-time','18','--retry','1','-fsL',url,'-o',str(dst)]).returncode:print('Skipped',n)
if __name__=='__main__':
    from compile import HOSTS, MATERIALS, FACES, HATS
    NAMES={row[0].replace('_',' ').capitalize() for group in (HOSTS,MATERIALS,FACES,HATS) for row in group.values()}
    Path('raw').mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:list(pool.map(get,NAMES))
