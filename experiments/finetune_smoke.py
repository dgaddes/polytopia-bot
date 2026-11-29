"""Local CPU smoke test of a Plato fine-tune on mixed maps and board sizes (no GPU, no cloud).

For each board size: Plato self-plays a few games on a map mix (engine-rs, both views recorded), the privileged critic
values every decision, and a few Adam steps of the V3 learner objective (gpu_resident loss_v3: one encoder pass for
the PPO surrogate + entropy and the critic's MSE) run on those rows. Checks, per size:

  * replay: the learner's log-probabilities of the taken actions equal the sampler's before any update (ratio 1), so
    sampling and training agree on the padded / clamped encoder;
  * every loss, gradient and updated parameter is finite, and the update moves the policy a little (approx KL > 0,
    small) and lowers the loss on its own batch.

Returns are one-step TD targets (reward, else the next decision's critic value, negated on a seat change): enough to
exercise the update, not a training recipe.

    PYTHONPATH=src .venv/bin/python experiments/finetune_smoke.py --sizes 11,14,18 --mix proposed-v1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', default=str(ROOT / 'weights/plato/final.npz'))
    p.add_argument('--critic', default=str(ROOT / 'weights/plato/final-critic.npz'))
    p.add_argument('--sizes', default='11,14,18')
    p.add_argument('--mix', default='proposed-v1')
    p.add_argument('--games', type=int, default=8)
    p.add_argument('--ticks', type=int, default=96, help='decisions per game recorded')
    p.add_argument('--steps', type=int, default=4, help='Adam steps on the batch')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=str(ROOT / 'runs/finetune-smoke.json'))
    args = p.parse_args()

    import jax
    import jax.numpy as jnp
    from polytopia_bot.maps.state import stack
    from polytopia_bot.maps.stream import MapSource
    from polytopia_bot.rl import network, ppo, transformer_v3
    from polytopia_bot.rl.distributed import _critic_template, checkpoint_template, network_spec, omniscient_features
    from polytopia_bot.rl.runner import load_checkpoint
    from polytopia_bot.rl.rust_engine import RustGames

    params = load_checkpoint(args.policy, checkpoint_template(args.policy))
    critic = load_checkpoint(args.critic, _critic_template(**network_spec(args.policy)))
    report = []
    for size in map(int, args.sizes.split(',')):
        t0 = time.time()
        G = args.games
        source = MapSource(args.mix, size)
        engine = RustGames(size, G, map_batch=True, both_views=True)
        seeds = iter(range(8_100_000 + 1000 * size, 8_200_000))
        lanes = [next(seeds) for _ in range(G)]
        kinds = {s: source.layout(s) for s in lanes}
        layouts = lambda ss: stack([(s, kinds.setdefault(s, source.layout(s))[1]) for s in ss])
        states, prep = engine.reset(layouts(lanes))
        to_features = engine._features
        sample = jax.jit(jax.vmap(lambda x, m, k: network.sample(params, x, m, k, size=size)[:3]))
        value = jax.jit(jax.vmap(lambda f: transformer_v3.value(params, critic, f)))
        key = jax.random.key(args.seed + size)
        rows = []
        for t in range(args.ticks):
            key, k = jax.random.split(key)
            # The engine reuses its output buffers on the next tick and JAX may read numpy inputs lazily: take host
            # copies of this tick's rows before stepping.
            copy = lambda tree: jax.tree.map(lambda a: np.array(a, copy=True), tree)
            full = copy(jax.vmap(omniscient_features)(prep.features, to_features(np.array(prep.opp_view, copy=True))))
            choice, path, logp = copy(sample(prep.features, prep.masks, jax.random.split(k, G)))
            player = np.array(states.current_player, copy=True)
            next_lanes = [next(seeds) for _ in range(G)]
            tick, status = engine.tick(states, choice, layouts(next_lanes))
            if np.any(np.asarray(status) != 0):
                raise RuntimeError(f'illegal action at size {size}')
            done = np.asarray(tick.done)
            reward = np.asarray(tick.rewards)[np.arange(G), player - 1] * done
            rows.append(dict(full=full, choice=choice, path=path, logp=logp, player=player, done=done, reward=reward))
            states, prep = tick.states, tick.prepared
        stackf = lambda key: jax.tree.map(lambda *x: jnp.stack(x), *[r[key] for r in rows])   # [T, G, ...]
        full, choice, path, logp = (stackf(k) for k in ('full', 'choice', 'path', 'logp'))
        player = np.stack([r['player'] for r in rows]); done = np.stack([r['done'] for r in rows])
        reward = np.stack([r['reward'] for r in rows])
        flat = lambda tree: jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), tree)
        v = np.asarray(value(flat(full))).reshape(args.ticks, G)
        nxt = np.concatenate((v[1:], np.zeros((1, G))))
        same = np.concatenate((player[1:] == player[:-1], np.ones((1, G), bool)))
        returns = np.where(done, reward, np.where(same, nxt, -nxt))[:-1]   # last tick has no next value
        T = args.ticks - 1
        cut = lambda tree: flat(jax.tree.map(lambda a: a[:T], tree))
        batch = dict(full_features=cut(full), choice=cut(choice), masks=cut(path), logp=cut(logp).astype(jnp.float32),
                     returns=jnp.asarray(returns.reshape(-1), jnp.float32))
        batch['advantage'] = ppo.normalize_advantages(batch['returns'] - jnp.asarray(v[:T].reshape(-1)))

        # The batch is an argument, as in the trainer's train_step: XLA CPU (jax 0.11.2) miscompiles a 3x3 conv +
        # layer norm when a large batch is baked into the program as a constant and the weights are arguments.
        def loss(trainable, batch):
            pol, cri = trainable
            lp, val, ent = jax.vmap(transformer_v3.evaluate, in_axes=(None, None, 0, 0, 0))(
                pol, cri, batch['full_features'], batch['choice'], batch['masks'])
            total, m = ppo.policy_objective(lp, ent, batch, entropy_coef=.01)
            critic_loss = .5 * jnp.mean((val - batch['returns']) ** 2)
            return total + .5 * critic_loss, dict(m, value_loss=critic_loss, replay_gap=jnp.abs(lp - batch['logp']).max())

        grad = jax.jit(jax.value_and_grad(loss, has_aux=True))
        trainable, opt = (params, critic), ppo.adam_init((params, critic))
        history = []
        for step in range(args.steps + 1):
            (total, m), g = grad(trainable, batch)
            finite = all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(g))
            history.append(dict(step=step, loss=float(total), grads_finite=finite,
                                **{k: float(m[k]) for k in ('approx_kl', 'clip_fraction', 'value_loss', 'replay_gap')}))
            if step < args.steps:
                trainable, opt, _ = ppo.adam_step(trainable, g, opt, learning_rate=args.lr)
        types = sorted({kinds[s][0] for s in kinds})
        ok = (history[0]['replay_gap'] < 1e-3 and all(h['grads_finite'] for h in history)
              and all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(trainable))
              and history[-1]['loss'] < history[0]['loss'] and 0 < history[-1]['approx_kl'] < .05)
        entry = dict(size=size, ok=ok, rows=int(batch['returns'].shape[0]), map_types=types,
                     games_finished=int(done.sum()), seconds=round(time.time() - t0, 1), history=history)
        report.append(entry)
        print(json.dumps({k: entry[k] for k in ('size', 'ok', 'rows', 'games_finished', 'seconds')}),
              'first', json.dumps(history[0]), 'last', json.dumps(history[-1]), flush=True)
    Path(args.out).write_text(json.dumps(dict(args=vars(args), sizes=report), indent=1) + '\n')
    print('RESULT', 'ok' if all(e['ok'] for e in report) else 'FAIL')


if __name__ == '__main__':
    main()
