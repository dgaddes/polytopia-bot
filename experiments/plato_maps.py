"""Raw Plato (sampled actions, no search) vs a reference on each map type, both seats per map.

    .venv/bin/python experiments/plato_maps.py --maps 40 --out runs/maps/plato-vs-hero-14.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--candidate', default=str(ROOT / 'weights/plato/final.npz'))
    p.add_argument('--opponent', default=str(ROOT / 'weights/hero-1v1/final.npz'))
    p.add_argument('--types', default='classic,drylands,lakes,pangea,continents,archipelago,waterworld')
    p.add_argument('--maps', type=int, default=40, help='maps per type; each is played from both seats')
    p.add_argument('--size', type=int, default=14)
    p.add_argument('--seed-base', type=int, default=7_000_000)
    p.add_argument('--processes', type=int, default=7)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    from polytopia_bot.rl import cpu_arena
    out, results = Path(args.out), {}
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, kind in enumerate(args.types.split(',')):
        seeds = range(args.seed_base + i * 100_000, args.seed_base + i * 100_000 + args.maps)
        s = cpu_arena.match(args.candidate, args.opponent, seeds, processes=args.processes, games=4,
                            deterministic=False, maps=kind, size=args.size)
        results[kind] = s
        keep = {k: s[k] for k in s if not isinstance(s[k], (list, dict))}
        print(kind, json.dumps(keep), flush=True)
        out.write_text(json.dumps(dict(args=vars(args), results=results), indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
