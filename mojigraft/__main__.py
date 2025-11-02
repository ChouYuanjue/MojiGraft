import argparse
import json
from pathlib import Path
from . import Recipe, library


def main():
    parser = argparse.ArgumentParser(description='Compose an emoji or replay a Studio recipe.')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('-o', '--out', type=Path, default=Path('sticker.png'))
    for key in ('host', 'material', 'face', 'hat', 'strength', 'size', 'lift'):
        parser.add_argument('--'+key, type=int if key in ('strength','size','lift') else str)
    args = parser.parse_args()
    if args.list:
        for group in ['hosts','materials','faces','hats']:
            print(group+':', ', '.join(library()[group]))
        return
    data = json.loads(args.recipe.read_text('utf8')) if args.recipe else {'host':'cat'}
    data.update({k:v for k,v in vars(args).items() if k in Recipe.__annotations__ and v is not None})
    try:
        Recipe(**data).save(args.out)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__': main()
