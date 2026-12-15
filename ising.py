from bisect import bisect_right
from itertools import accumulate
from math import exp, sqrt
from random import Random
from statistics import mean, median, stdev
from time import perf_counter


def neighbors(L):                                 #Site order is row by row. Neighbor order is right, down, left, up.
    return [(r*L + (c+1)%L, ((r+1)%L)*L + c,
             r*L + (c-1)%L, ((r-1)%L)*L + c)
            for r in range(L) for c in range(L)]


def exact(T, gamma, target):                       #Enumerate the 4x4 lattice, counting each bond once (right and down).
    nb = neighbors(4)
    Z = energy_sum = mag_sum = 0.0
    for bits in range(1 << 16):
        spins = [1 if bits & (1 << i) else -1 for i in range(16)]
        E = -sum(s * (spins[right] + spins[down])
                 for s, (right, down, _, _) in zip(spins, nb))
        M = sum(spins)
        weight = exp(-E/T - gamma*(M-target)**2)
        Z += weight
        energy_sum += weight*E
        mag_sum += weight*abs(M)
    return energy_sum/(16*Z), mag_sum/(16*Z)


class SumTree:                                       #Leaves hold site weights. Each parent holds the sum below it."""
    def __init__(self, weights):
        self.base = 1 << (len(weights)-1).bit_length()
        self.nodes = [0.0] * (2*self.base)
        self.nodes[self.base:self.base+len(weights)] = weights
        for k in range(self.base-1, 0, -1):
            self.nodes[k] = self.nodes[2*k] + self.nodes[2*k+1]

    def set(self, site, weight):
        k = self.base + site
        self.nodes[k] = weight
        while k > 1:
            k //= 2
            self.nodes[k] = self.nodes[2*k] + self.nodes[2*k+1]

    def pick(self, position):
        k = 1
        while k < self.base:
            left = 2*k
            if position < self.nodes[left] or self.nodes[left+1] == 0:
                k = left
            else:
                position -= self.nodes[left]
                k = left+1
        return k-self.base


def run(L, T, gamma, target, method, seed, burn, steps):  #Return pre-flip sums (w, w*e, w*|m|, e) and timed CPU seconds."""
    rng = Random(seed)
    N = L*L
    nb = neighbors(L)
    spins = rng.choices((-1, 1), k=N)
    M = sum(spins)
    E = -sum(s*(spins[right]+spins[down])
             for s, (right, down, _, _) in zip(spins, nb))

    def delta_energy(i):
        a, b, c, d = nb[i]
        return 2*spins[i]*(spins[a]+spins[b]+spins[c]+spins[d])

    lookup = {dE: exp(-dE/(2*T)) for dE in (-8, -4, 0, 4, 8)}
    local = [lookup[delta_energy(i)] for i in range(N)]
    if method == "tree":
        trees = {sign: SumTree([w if s == sign else 0.0 for s, w in zip(spins, local)])
                 for sign in (-1, 1)}

    w_sum = we = wm = raw_e = 0.0
    for step in range(-burn, steps):
        if step == 0:
            start = perf_counter()
        w = 1.0
        if method == "metropolis":
            i = rng.randrange(N)
        else:
            # G(s) follows from M_new = M - 2*s.
            gp = exp(2*gamma*(M-target-1))
            gm = exp(2*gamma*(target-M-1))
            if method == "rebuild":
                prefix = list(accumulate(q*(gp if s == 1 else gm)
                                         for s, q in zip(spins, local)))
                Q = prefix[-1]
                i = min(bisect_right(prefix, rng.random()*Q), N-1)
            elif method == "tree":
                up = gp*trees[1].nodes[1]
                down = gm*trees[-1].nodes[1]
                Q = up + down
                r = rng.random()*Q
                if r < up or down == 0:
                    i = trees[1].pick(r/gp)
                else:
                    i = trees[-1].pick((r-up)/gm)
            else:
                raise ValueError(f"Unknown method: {method}")
            w = 1/Q

        if step >= 0:
            w_sum += w
            we += w*E/N
            wm += w*abs(M)/N
            raw_e += E/N

        dE = delta_energy(i)
        old = spins[i]
        new_M = M - 2*old
        if method == "metropolis":
            dS = dE/T + gamma*((new_M-target)**2 - (M-target)**2)
            if dS > 0 and rng.random() >= exp(-dS):
                continue
        E += dE
        M = new_M
        spins[i] = -old
        if method == "metropolis":
            continue
        if method == "tree":
            trees[old].set(i, 0.0)  # The flipped spin changed sign class.
        for site in (i, *nb[i]):
            local[site] = lookup[delta_energy(site)]
            if method == "tree":
                trees[spins[site]].set(site, local[site])
    return (w_sum, we, wm, raw_e), perf_counter()-start


def estimate(runs, column):                                #Pooled weighted mean and delete-one-replica jackknife standard error."""
    weight = sum(row[0] for row in runs)
    total = sum(row[column] for row in runs)
    leave_one = [(total-row[column])/(weight-row[0]) for row in runs]
    count = len(runs)
    return total/weight, stdev(leave_one)*(count-1)/sqrt(count)


def equilibrium_check():
    print("1. Equilibrium on 4x4 at T=2 (estimate +/- one standard error)")
    print("gamma  M0   method              E/N                |M|/N       unweighted E/N")
    steps = 40000
    for gamma, target in [(0.0, 0), (0.035, 4)]:
        e, m = exact(2, gamma, target)
        print(f"{gamma:.3f}  {target:2}   exact       {e:9.5f}           {m:8.5f}             -")
        for method_id, method in enumerate(("metropolis", "tree")):
            runs = [run(4, 2, gamma, target, method, 1500+100*method_id+r,
                        burn=4000, steps=steps)[0] for r in range(8)]
            e, de = estimate(runs, 1)
            m, dm = estimate(runs, 2)
            raw = mean(row[3]/steps for row in runs)
            print(f"{gamma:.3f}  {target:2}   {method:10} {e:8.5f} +/- {de:.5f}"
                  f"   {m:.5f} +/- {dm:.5f}   {raw:9.5f}")


def timing_check():
    print("\n2. Global-term timing at T=2.5, gamma=0.5/N, M0=0")
    print("  L     spins    rebuild us/flip    tree us/flip   speed-up")
    for L in (8, 32, 64):
        times = []
        for method in ("rebuild", "tree"):
            seconds = [run(L, 2.5, 0.5/(L*L), 0, method, 7100+r,
                           burn=100, steps=20000)[1] for r in range(3)]
            times.append(median(seconds)*1e6/20000)
        rebuild, tree = times
        print(f"{L:3}   {L*L:6}         {rebuild:9.2f}      {tree:9.2f}     {rebuild/tree:5.2f}x")


if __name__ == "__main__":
    equilibrium_check()
    timing_check()
