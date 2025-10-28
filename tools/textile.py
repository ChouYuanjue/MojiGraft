"""Small vector material library. Coordinates refer to the 256-unit host square."""
from random import Random

PALETTES = {
 'cosmos':'40d4fb 4953d8 58238e 160e52', 'melon':'ff9b90 ff496e ff395e e00b52',
 'bee':'fff892 ffc036 ff872e', 'cap':'ff9470 ff4855 d91248', 'mint':'b6fffd 55ddef 3479ea',
 'candy':'ff98db ff5479 b248dd', 'berry':'ff8069 f9264c c10958', 'tiger':'ffc847 ff8126 f34c22',
 'bloom':'fff0cd ffa0c2 b8489f', 'spectrum':'ff6f89 ffb15e fff999 65e6ac 4fb9fa 9672ff f080f8',
 'cookie':'ffdc8f d68842 a34c30', 'kiwi':'fbff87 86dc33 20a56a'}


def fabric(key):
    rng=Random(key)
    colors=PALETTES[key].split()
    stops=''.join(f'<stop offset="{i/(len(colors)-1):.4f}" stop-color="#{v}"/>' for i,v in enumerate(colors))
    layers=[f'<defs><linearGradient id="dye" x1="75%" y1="0%" x2="28%" y2="100%">{stops}</linearGradient></defs>',
            '<rect width="256" height="256" fill="url(#dye)"/>']
    def path(d,c):layers.append(f'<path fill="#{c}" d="{d}"/>')
    def dot(x,y,r,c):layers.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#{c}"/>')
    if key=='cosmos':
        path('M0 183 Q96 130 256 24 V0 Q113 89 0 91Z','563bd3')
        path('M0 195 Q126 176 256 52 Q111 140 0 162Z','9067f4')
        for _ in range(95):dot(rng.randrange(256),rng.randrange(256),rng.choice([.7,1,1.4,2]),rng.choice(['a7f7ff','ffffff','f2bfff']))
        for x,y in [(48,103),(163,64),(196,184),(89,202),(126,35),(214,114),(73,149)]:
            path(f'M{x} {y-11}q1 10 10 11q-9 1-10 11q-1-10-10-11q9-1 10-11','fff4b4')
    if key in ('melon','berry'):
        for y in range(33,226,37):
            for x in range(17+(y//37)%2*21,256,44):
                layers.append(f'<g transform="translate({x} {y}) rotate({rng.randrange(-30,31)})">')
                path('M0 -7 C-16 11 16 11 0 -7','531543' if key=='melon' else 'fff3a8');layers.append('</g>')
        if key=='melon':
            for y,c in [(164,'fff3bf'),(176,'78de63'),(193,'03946e')]:path(f'M0 {y}Q120 {y+63} 256 {y-17}V256H0Z',c)
        else:
            for x in range(20,260,42):path(f'M{x-40} 0L{x} 65L{x+30} 0Z','49b865')
    if key=='bee':
        for y in (9,84,171,238):path(f'M0 {y}Q120 {y+24} 256 {y-16}v33Q127 {y+68} 0 {y+35}Z','512148')
    if key=='cap':
        for y in range(27,270,65):
            for x in range(17+(y//65)%2*38,280,76):dot(x,y,rng.randrange(15,24),'fff4d6')
    if key=='candy':
        for x in range(-240,300,59):path(f'M{x} 0h26l189 256h-26Z','fff1d6')
    if key=='tiger':
        for x in [58,109,157,203]:path(f'M{x-19} 0l24 93L{x+19} 0Z','512338')
        for y in [90,141,196]:
            path(f'M0 {y}l84 23L0 {y+32}Z','512338');path(f'M256 {y}l-84 23L256 {y+32}Z','512338')
    if key in ('mint','bloom','cookie'):
        for y in range(29,258,53):
            for x in range(9+(y//53)%2*32,257,65):
                if key=='cookie':dot(x,y,rng.randrange(7,15),'62293a');dot(x+27,y+23,4,'ffe19a');continue
                for i in range(6):
                    layers.append(f'<g transform="translate({x} {y}) rotate({i*60})">')
                    if key=='bloom':dot(0,9,7,'fff1fb')
                    else:path('M-1.5 0v12l-5-4v3l5 5v4h3v-4l5-5V8l-5 4V0Z','dcffff')
                    layers.append('</g>')
                dot(x,y,4,'ffd347' if key=='bloom' else 'ffffff')
    if key=='kiwi':
        dot(128,132,56,'ebffb3')
        for i in range(24):layers.append(f'<ellipse transform="rotate({15*i} 128 132)" cx="128" cy="48" rx="4" ry="10" fill="#41363b"/>')
    return ''.join(layers)
