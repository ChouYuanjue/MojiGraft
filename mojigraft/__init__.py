"""MojiGraft: replayable, layered emoji compositions."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def library():
    return json.loads(Path(__file__).with_name('book.json').read_text('utf8'))


@dataclass(frozen=True)
class Recipe:
    host: str
    material: str = 'none'
    face: str = 'none'
    hat: str = 'none'
    strength: int = 100
    size: int = 100
    lift: int = 0
    version: int = 1

    def __post_init__(self):
        for group, value in [('hosts', self.host), ('materials', self.material), ('faces', self.face), ('hats', self.hat)]:
            if value not in library()[group] and not (value == 'none' and group != 'hosts'):
                raise ValueError(f'Unknown {group}: {value}')
        for value, low, high in ((self.version,1,1),(self.strength,0,100),(self.size,75,120),(self.lift,-12,12)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'Expected an integer in [{low}, {high}]')

    def json(self):
        return json.dumps(asdict(self), indent=2)

    def svg(self):
        book = library()
        host = book['hosts'][self.host]
        face = book['faces'].get(self.face)
        hat = book['hats'].get(self.hat)
        material = book['materials'].get(self.material)
        layers = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 320 320">',
                  '<metadata>'+self.json()+'</metadata>', '<!-- '+book['license']+' -->']

        def image(src, x=0, y=0, w=256):
            return f'<image x="{x}" y="{y}" width="{w}" height="{w}" href="{src}"/>'

        top_x, top_y = host['top']
        hw = 97 if self.hat in ('hat','grad') else 82
        hy = top_y - hw * .84
        dy = 32 if not hat else min(76,max(32, round(4-hy)))
        layers.append(f'<g transform="translate(32 {dy})">')
        layers.append(image(host['blank' if face else 'base']))
        if material and self.strength:
            layers.extend(['<defs><mask id="shape" maskUnits="userSpaceOnUse" x="0" y="0" width="256" height="256">',
                           image(host['swapmask' if face else 'mask']), '</mask></defs>',
                           f'<g id="material" opacity="{self.strength/100}" mask="url(#shape)">',
                           material['svg'],image(host['shade']),image(host['rim' if face else 'detail']),'</g>'])
        if face:
            x,y,w = host['anchor']
            w *= self.size / 100 * (1.05 if self.face=='cool' else 1.24)
            layers.append(image(face['face'],x-w/2,y-self.lift-w*(.44 if self.face=='cool' else .5),w))
        if hat:
            layers.append(image(hat['icon'],top_x-hw/2,hy,hw))
        layers.append('</g></svg>')
        return ''.join(layers)

    def save(self, path):
        path=Path(path)
        if path.suffix.lower()=='.png':
            from resvg_py import svg_to_bytes
            path.write_bytes(svg_to_bytes(svg_string=self.svg(), skip_system_fonts=True))
        elif path.suffix.lower() in ('.json','.svg'):
            path.write_text(self.json() if path.suffix.lower()=='.json' else self.svg(),encoding='utf8')
        else:
            raise ValueError('Use .svg, .png or .json')
