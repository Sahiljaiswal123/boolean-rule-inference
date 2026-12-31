"""Bayesian inference of Boolean rules for genes with any number of signed regulators.

Candidates are AND/OR trees that use each regulator once. A stochastic search scores
them by prior (learned from published models) x likelihood of observed states.

    from infer_rules import load, fit, infer
    prior = fit(load(MODELS))
    infer({'A': 1, 'B': 1, 'C': -1}, [({'A': 1, 'B': 0, 'C': 0}, 1)], prior)

    python3 infer_rules.py test     self-check
    python3 infer_rules.py bench    benchmark on 6+ regulator rules, held out by publication
"""
import collections, functools, glob, math, os, pickle, random, re, struct, sys

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'DesignPrinciplesGeneNetworks', 'update_rules_122_models_Kadelka_SciAdv')
AND, OR = 0, 1

# --- Trees: a leaf is a regulator index; a node is (op, frozenset(children)), ops alternating.

def join(op, items):
    s = set()
    for c in items:
        if isinstance(c, tuple) and c[0] == op: s |= c[1]
        else: s.add(c)
    return next(iter(s)) if len(s) == 1 else (op, frozenset(s))

@functools.lru_cache(50000)
def leaves(t):
    return [t] if isinstance(t, int) else [x for c in t[1] for x in leaves(c)]

@functools.lru_cache(50000)
def nodes(t):
    return [] if isinstance(t, int) else [t] + [n for c in t[1] for n in nodes(c)]

def remove(t, x):
    return t if isinstance(t, int) else join(t[0], [remove(c, x) for c in t[1] if c != x])

def replace(t, old, new):
    if t == old: return new
    return t if isinstance(t, int) else join(t[0], [replace(c, old, new) for c in t[1]])

def insert(t, x, rng):
    if isinstance(t, int): return join(rng.randrange(2), [t, x])
    n = rng.choice(nodes(t)); op, ch = n
    size = rng.randrange(len(ch) + 1)
    if size == 0: new = (op, ch | {x})
    elif size == len(ch): new = join(1 - op, [n, x])
    else:
        sub = rng.sample(list(ch), size)
        new = join(op, [c for c in ch if c not in sub] + [join(1 - op, [x, join(op, sub)])])
    return replace(t, n, new)

def swap(t, x, y):
    if isinstance(t, int): return y if t == x else x if t == y else t
    return t[0], frozenset(swap(c, x, y) for c in t[1])

def evaluate(t, cols):
    """cols[v] is an integer whose bit j is the sign-normalized value of regulator v in state j."""
    if isinstance(t, int): return cols[t]
    vals = [evaluate(c, cols) for c in t[1]]
    return functools.reduce(int.__or__ if t[0] else int.__and__, vals)

def text(t, names, signs, top=True):
    if isinstance(t, int): return names[t] if signs[t] > 0 else 'NOT ' + names[t]
    s = (' OR ' if t[0] else ' AND ').join(sorted(text(c, names, signs, False) for c in t[1]))
    return s if top else '(' + s + ')'

def simple_rule(signs):
    """Any activator AND no inhibitor."""
    act = [v for v, s in enumerate(signs) if s > 0]
    inh = [v for v, s in enumerate(signs) if s < 0]
    return join(AND, ([join(OR, act)] if act else []) + inh)

# --- Prior: counts of how published rules are built, node by node.

def features(t, signs):
    """Yield (context, outcome, number of outcomes) for every choice made in building the tree."""
    if isinstance(t, int): return
    yield ('root', len(set(signs))==2, max(signs)), t[0], 2
    for i, (op, ch) in enumerate(nodes(t)):
        size = len(leaves((op, ch))); blocks = sum(isinstance(c, tuple) for c in ch)
        if size > 2: yield ('blocks', i == 0, op, min(size, 6)), min(blocks, 3), 4
        if blocks:
            for c in ch:
                for v in leaves(c): yield ('direct', i == 0, op, signs[v]), isinstance(c, int), 2

def fit(rules):
    count = collections.Counter()
    for r in rules:
        if r['tree'] is not None and len(r['signs']) >= 4:
            for ctx, out, _ in features(r['tree'], r['signs']):
                count[ctx, out] += 1; count[ctx] += 1
    return count

def log_prior(t, signs, count):
    lp = sum(math.log((count[ctx, out] + 1) / (count[ctx] + n)) for ctx, out, n in features(t, signs))
    for _, ch in nodes(t):  # regulators outside direct leaves choose uniformly among unordered blocks
        blocks = [c for c in ch if isinstance(c, tuple)]
        if len(blocks) > 1:
            lp += math.lgamma(len(blocks) + 1) - sum(len(leaves(c)) for c in blocks) * math.log(len(blocks))
    return lp

# --- Search

def search(signs, cols, y, count, error=0.05, steps=3000, chains=4, seed=0):
    """Return {tree: log prior + log likelihood} for every tree visited. count=None: flat prior."""
    rng = random.Random(seed); k = len(signs); penalty = math.log((1 - error) / error); seen = {}
    def score(t):
        if t not in seen:
            seen[t] = ((log_prior(t, signs, count) if count is not None else 0)
                       - penalty * (evaluate(t, cols) ^ y).bit_count())
        return seen[t]
    for chain in range(chains):
        t = simple_rule(signs)
        if chain % 2:
            t = 0
            for v in range(1, k): t = insert(t, v, rng)
        s = score(t)
        for _ in range(steps if k > 1 else 0):
            x, z = rng.sample(range(k), 2)
            new = swap(t, x, z) if rng.random() < 0.2 else insert(remove(t, x), x, rng)
            sn = score(new)
            if sn >= s or rng.random() < math.exp(sn - s): t, s = new, sn
    return seen

def infer(regulators, states, count, top=5, **kw):
    """regulators: {name: +1 or -1}. states: [({name: 0/1}, target 0/1)].
    Returns [(rule text, probability)]. Probabilities are relative to the rules the search visited."""
    if not regulators or any(s not in (1, -1) for s in regulators.values()):
        raise ValueError('every regulator needs sign +1 or -1')
    names, signs = list(regulators), list(regulators.values())
    if any(v not in (0, 1) for x, out in states for v in [out] + [x[n] for n in names]):
        raise ValueError('states must be 0 or 1')
    cols = [sum((x[n] ^ (s < 0)) << j for j, (x, _) in enumerate(states)) for n, s in zip(names, signs)]
    seen = search(signs, cols, sum(out << j for j, (_, out) in enumerate(states)), count, **kw)
    best = max(seen.values()); total = sum(math.exp(s - best) for s in seen.values())
    ranked = sorted(seen, key=lambda t: seen[t], reverse=True)[:top]
    return [(text(t, names, signs), math.exp(seen[t] - best) / total) for t in ranked]

# --- Published models: truth tables are integers whose bit x is the output for input row x.

class _Array:
    def __setstate__(self, state):
        raw = state[4]
        if isinstance(raw, list): self.v = raw
        else:
            f = {'i8': 'q', 'i4': 'i', 'i2': 'h', 'i1': 'b', 'u1': 'B', 'b1': '?', 'f8': 'd', 'u8': 'Q'}[state[2].code]
            self.v = list(struct.unpack('<%d%s' % (len(raw) // struct.calcsize(f), f), raw))

class _Dtype:
    def __init__(self, code, *_): self.code = code
    def __setstate__(self, _): pass

class _Unpickler(pickle.Unpickler):  # only numpy arrays allowed: a plain pickle.load can run code
    def find_class(self, module, name):
        return {'_reconstruct': lambda *_: _Array(), 'ndarray': _Array, 'dtype': _Dtype}[name]

def _list(x): return x.v if isinstance(x, _Array) else x

@functools.lru_cache(None)
def low(k, b):
    """Rows in which regulator b is 0."""
    m = (1 << (1 << b)) - 1
    for j in range(b + 1, k): m |= m << (1 << j)
    return m

def flip(f, k, b):
    return ((f & low(k, b)) << (1 << b)) | ((f >> (1 << b)) & low(k, b))

def dual(f, k):
    for b in range(k): f = flip(f, k, b)
    return ((1 << (1 << k)) - 1) ^ f

def to_tree(f, k, names):
    """Tree of a monotone function, or None if it needs a regulator more than once."""
    if k == 1: return names[0]
    for op, g in ((OR, f), (AND, dual(f, k))):
        above = 0
        for b in range(k): above |= (g & low(k, b)) << (1 << b)
        groups = []; minimal = g & ~above  # prime implicants; regulators sharing one stay together
        while minimal:
            bit = minimal & -minimal; minimal ^= bit; m = bit.bit_length() - 1
            for c in [c for c in groups if c & m]: groups.remove(c); m |= c
            groups.append(m)
        if len(groups) > 1:
            kids = []
            for c in groups:
                bs = [b for b in range(k) if c >> b & 1]; h = 0
                for y in range(1 << len(bs)):
                    h |= (g >> sum(1 << b for j, b in enumerate(bs) if y >> j & 1) & 1) << y
                kid = to_tree(h if op else dual(h, len(bs)), len(bs), [names[b] for b in bs])
                if kid is None: return None
                kids.append(kid)
            return join(op, kids)
    return None

def load(folder):
    """Rules with 2+ regulators where every regulator matters and has one sign."""
    paths = sorted(glob.glob(os.path.join(folder, '*.pickle'))); out = []
    if not paths: raise FileNotFoundError('no .pickle models in ' + folder)
    for p in paths:
        with open(p, 'rb') as fh: tables, inputs = map(_list, _Unpickler(fh).load()[:2])
        for t, r in zip(tables, inputs):
            t, k = _list(t), len(_list(r))
            if k < 2 or len(t) != 1 << k: continue
            f = int(''.join('1' if v else '0' for v in reversed(t)), 2); signs = []
            for b in range(k):
                hi, lo = (f >> (1 << b)) & low(k, b), f & low(k, b)
                signs.append(bool(hi & ~lo) - bool(lo & ~hi) if not (hi & ~lo and lo & ~hi) else 0)
            if 0 in signs: continue
            for b, s in enumerate(signs):
                if s < 0: f = flip(f, k, b)
            out.append({'pub': re.findall(r'\d{7,8}', os.path.basename(p))[0], 'signs': signs,
                        'table': f, 'tree': to_tree(f, k, list(range(k)))})
    return out

def table(t, k):
    full = (1 << (1 << k)) - 1
    return evaluate(t, [full ^ low(k, b) for b in range(k)])

# --- Benchmark and self-check

def _bench_one(job):
    i, m, noise = job; r = RULES[i]; signs, k = r['signs'], len(r['signs']); rng = random.Random(i * 1000 + m)
    rows = [rng.randrange(1 << k) for _ in range(m)]
    cols = [sum((x >> b & 1) << j for j, x in enumerate(rows)) for b in range(k)]
    y = sum(((r['table'] >> x & 1) ^ (rng.random() < noise)) << j for j, x in enumerate(rows))
    res = {}; missed = False
    for name, count in (('learned prior', PRIORS[r['pub']]), ('flat prior', None)):
        if count is None and not m: continue  # nothing to rank by
        seen = search(signs, cols, y, count, seed=i); best = max(seen.values())
        guess = rng.choice([t for t, s in seen.items() if s > best - 1e-9])
        res[name] = table(guess, k)
        if count is not None and r['tree'] is not None:
            truth = log_prior(r['tree'], signs, count) - math.log(19) * (evaluate(r['tree'], cols) ^ y).bit_count()
            missed = truth > best + 1e-9
    res['any activator AND no inhibitor'] = table(simple_rule(signs), k)
    return k, m, noise, missed, {n: (g == r['table'], 1 - (g ^ r['table']).bit_count() / (1 << k)) for n, g in res.items()}

def bench(configs, workers=3):
    global RULES, PRIORS
    from multiprocessing import get_context
    RULES = load(MODELS); test = [i for i, r in enumerate(RULES) if len(r['signs']) >= 6]
    PRIORS = {p: fit([r for r in RULES if r['pub'] != p]) for p in {RULES[i]['pub'] for i in test}}
    print(len(test), 'rules with 6+ regulators,', sum(RULES[i]['tree'] is not None for i in test), 'expressible as a tree')
    with get_context('fork').Pool(workers) as pool:
        for m, noise in configs:
            out = pool.map(_bench_one, [(i, m, noise) for i in test], chunksize=4)
            print(f'\n{m} states, noise {noise}: exact % / table %   (search missed a better true rule: {sum(o[3] for o in out)})')
            for lo, hi in ((6, 19), (6, 6), (7, 7), (8, 8), (9, 10), (11, 19)):
                sel = [o[4] for o in out if lo <= o[0] <= hi]
                print(f'  {lo}-{hi} (n={len(sel)})  ' + '   '.join(
                    f'{n}: {100*sum(o[n][0] for o in sel)/len(sel):.1f}/{100*sum(o[n][1] for o in sel)/len(sel):.1f}' for n in sel[0]), flush=True)

def test():
    # A flat search must reach every tree: 8, 52 and 472 are the known counts for 3, 4 and 5 leaves.
    for k, n in ((3, 8), (4, 52), (5, 472)):
        seen = search([1] * k, [0] * k, 0, None, steps=8000)
        assert len(seen) == n == len({table(t, k) for t in seen}), (k, len(seen))
        assert all(to_tree(table(t, k), k, list(range(k))) == t for t in seen)
    regs = dict(A=1, B=1, C=1, D=1, E=1, F=-1, G=-1, H=-1); rng = random.Random(0); states = []
    for _ in range(200):
        x = {n: rng.randrange(2) for n in regs}
        states.append((x, int((x['A'] or x['B'] and x['C']) and (x['D'] or x['E'] or not x['F']) and not (x['G'] and x['H']))))
    rule, p = infer(regs, states, fit([]))[0]
    assert rule == '((B AND C) OR A) AND (D OR E OR NOT F) AND (NOT G OR NOT H)' and p > 0.9, (rule, p)
    assert infer({'A': -1}, [], fit([])) == [('NOT A', 1.0)]
    print('ok')

if __name__ == '__main__':
    if sys.argv[1:] == ['test']: test()
    elif sys.argv[1:] == ['bench']: bench([(0, 0.0), (4, 0.05), (16, 0.05), (64, 0.05)])
    else: sys.exit(__doc__)
