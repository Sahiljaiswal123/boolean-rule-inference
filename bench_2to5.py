"""Compare six inference methods on genes with 2-5 regulators, held out by publication.

    python3 bench_2to5.py     about a minute; Linux or macOS
"""
import collections, itertools, math, random
from multiprocessing import get_context
from infer_rules import MODELS, load, low

MONO = {0: [0, 1]}  # every monotone function of k inputs, as a truth-table integer
for k in range(1, 6):
    MONO[k] = [a | (b << 2 ** (k - 1)) for a in MONO[k - 1] for b in MONO[k - 1] if a & ~b == 0]

def is_ncf(t, k):
    if len(set(t)) == 1: return False
    if k == 1: return True
    for b in range(k):
        for v in (0, 1 << b):
            if len({t[x] for x in range(2 ** k) if x & (1 << b) == v}) == 1:
                return is_ncf([t[x] for x in range(2 ** k) if x & (1 << b) != v], k - 1)
    return False

def candidates(a, i):
    """Rules on a activators then i inhibitors: functions, NCF flags, classes, halves, smoothing."""
    k = a + i; n = 2 ** k; h = n // 2
    fs = [f for f in MONO[k] if all(((f >> (1 << b)) ^ f) & low(k, b) for b in range(k))]
    ncf = [is_ncf([f >> x & 1 for x in range(n)], k) for f in fs]
    index = {f: j for j, f in enumerate(MONO[k - 1])}
    halves = [(index[f & ((1 << h) - 1)], index[f >> h]) for f in fs]
    perms = [p + tuple(a + q for q in r) for p in itertools.permutations(range(a)) for r in itertools.permutations(range(i))]
    maps = [[1 << sum(1 << p[b] for b in range(k) if x >> b & 1) for x in range(n)] for p in perms]
    cls = {}  # function -> (class id, class size)
    for f in fs:
        if f in cls: continue
        on = [x for x in range(n) if f >> x & 1]; orbit = {sum(m[x] for x in on) for m in maps}
        for g in orbit: cls[g] = (min(orbit), len(orbit))
    return fs, ncf, cls, halves, [2 * (.8 * c / sum(ncf) + .2 / len(fs)) for c in ncf]

def read_genes():
    """(publication, activators, inhibitors, truth table) with activators moved first."""
    out = []
    for r in load(MODELS):
        k = len(r['signs'])
        if k > 5: continue
        order = sorted(reversed(range(k)), key=lambda b: r['signs'][b] < 0); f = 0
        for x in range(2 ** k):
            f |= (r['table'] >> sum(1 << b for j, b in enumerate(order) if x >> j & 1) & 1) << x
        out.append((r['pub'], r['signs'].count(1), r['signs'].count(-1), f))
    return out

def logistic(obs, k):
    rows = [(n, y, [2 * (x >> b & 1) - 1 for b in range(k)] + [1]) for (x, y), n in collections.Counter(obs).items()]
    w = [0.0] * (k + 1)
    for _ in range(100):
        g = [-.1 * v for v in w]; g[k] = 0
        for n, y, X in rows:
            e = n * (y - 1 / (1 + math.exp(-sum(u * v for u, v in zip(w, X)))))
            for b in range(k + 1): g[b] += e * X[b]
        w = [u + .3 * v for u, v in zip(w, g)]
    return sum((w[k] + sum(w[b] * (2 * (x >> b & 1) - 1) for b in range(k)) > 0) << x for x in range(2 ** k))

def run(config):
    noise, m = config; random.seed(int(noise * 100) * 100 + m); res = collections.defaultdict(lambda: [0, 0.0])
    for pub, a, i, f in GENES:
        k = a + i; n = 2 ** k; h = n // 2; fs, ncf, cls, halves, base = CAND[a, i]; obs = []
        for _ in range(m):
            x = random.randrange(n); obs.append((x, int((f >> x & 1) ^ (random.random() < noise))))
        w = [0] * n
        for x, y in obs: w[x] += 1 if y else -1
        lo = [sum(w[x] for x in range(h) if g >> x & 1) for g in MONO[k - 1]]
        hi = [sum(w[x + h] for x in range(h) if g >> x & 1) for g in MONO[k - 1]]
        fit = [lo[p] + hi[q] for p, q in halves]
        def pick(score):
            top = max(score); return fs[random.choice([j for j, v in enumerate(score) if v > top - 1e-9])]
        guess = {'sign-constrained, uniform': pick(fit), 'NCF only, uniform': pick([s if c else -1e9 for s, c in zip(fit, ncf)])}
        own = OWN[pub][a, i]; prior = {c: (COUNT[a, i][c] - own[c]) / size for c, size in set(cls.values())}
        guess['Bayesian, learned prior'] = pick([math.log(19) * s + math.log(prior[cls[g][0]] + b) for s, g, b in zip(fit, fs, base)])
        guess['any activator AND no inhibitor'] = sum(1 << x for x in range(n) if (a == 0 or x & ((1 << a) - 1)) and x >> a == (1 << i) - 1)
        guess['best-fit table, no prior'] = sum((v > 0 or (v == 0 and random.random() < .5)) << x for x, v in enumerate(w))
        if m: guess['logistic regression per gene'] = logistic(obs, k)
        for name, g in guess.items(): res[name][0] += g == f; res[name][1] += 1 - (g ^ f).bit_count() / n
    return f'\nnoise {noise}, {m} states: exact % / table %\n' + '\n'.join(
        f'  {name:32s}{100 * x / len(GENES):6.1f}{100 * y / len(GENES):7.1f}' for name, (x, y) in res.items())

if __name__ == '__main__':
    GENES = read_genes(); CAND = {(a, k - a): candidates(a, k - a) for k in range(2, 6) for a in range(k + 1)}
    COUNT = collections.defaultdict(collections.Counter)
    OWN = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for pub, a, i, f in GENES:
        c = CAND[a, i][2][f][0]; COUNT[a, i][c] += 1; OWN[pub][a, i][c] += 1
    print(len(GENES), 'rules from', len({g[0] for g in GENES}), 'publications')
    with get_context('fork').Pool(3) as pool:
        for s in pool.imap(run, [(0.0, m) for m in (0, 2, 4, 8, 16)] + [(0.05, m) for m in (2, 4, 8, 16)]): print(s, flush=True)
