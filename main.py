import os
import sys

BITS = tuple(1 << i for i in range(40))


def cover_count(adj, mask, limit):
    # Greedy partition of mask into cliques.  An independent set meets
    # each clique at most once, so the number of cliques is an upper
    # bound on the independence number.  Stops early past limit.
    cnt = 0
    while mask:
        cnt += 1
        if cnt > limit:
            return cnt
        b = mask & -mask
        v = b.bit_length() - 1
        mask ^= b
        cand = adj[v] & mask
        while cand:
            b = cand & -cand
            v = b.bit_length() - 1
            mask ^= b
            cand &= adj[v]
    return cnt


def alpha(adj, mask0):
    # Exact maximum independent set size of the induced subgraph on
    # mask0, by branch and bound over bitmasks.
    #
    # Reductions, applied whenever found while scanning:
    #   degree <= 1: the vertex is in some maximum independent set;
    #     take it and drop it with its neighbour.
    #   degree == 2, neighbours adjacent: same, take the vertex.
    #   degree == 2, neighbours a, b non-adjacent: folding.  Replace
    #     {a, v, b} by one vertex (reusing v's index) adjacent to
    #     (N(a) | N(b)) \ {a, v, b}; the independence number drops
    #     by exactly one.
    # Otherwise prune by the clique-cover bound against the best
    # independent set found so far (seeded by a greedy one), and
    # branch on a maximum-degree vertex: take it (drop its closed
    # neighbourhood) or leave it (drop it alone).
    chosen = 0
    best = 0
    m = mask0
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        if not adj[v] & chosen:
            chosen |= b
            best += 1
    best = [best]

    def dfs(adj, mask, taken):
        while mask:
            best_v = -1
            best_d = -1
            best_nb = 0
            m = mask
            action = None
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                nb = adj[v] & mask
                d = nb.bit_count()
                if d <= 1:
                    action = (0, v, nb)
                    break
                if d == 2:
                    action = (1, v, nb)
                    break
                if d > best_d:
                    best_d = d
                    best_v = v
                    best_nb = nb
                m ^= lsb
            if action is not None:
                kind, v, nb = action
                if kind == 0:
                    taken += 1
                    mask &= ~((1 << v) | nb)
                    continue
                a_lsb = nb & -nb
                a = a_lsb.bit_length() - 1
                b = (nb ^ a_lsb).bit_length() - 1
                if (adj[a] >> b) & 1:
                    taken += 1
                    mask &= ~((1 << v) | nb)
                    continue
                adj2 = adj[:]
                wnb = ((adj[a] | adj[b]) & mask) & ~(
                    (1 << a) | (1 << b) | (1 << v)
                )
                adj2[v] = wnb
                mm = wnb
                while mm:
                    lsb = mm & -mm
                    adj2[lsb.bit_length() - 1] |= 1 << v
                    mm ^= lsb
                dfs(adj2, mask & ~((1 << a) | (1 << b)), taken + 1)
                return
            if taken + cover_count(adj, mask, best[0] - taken) <= best[0]:
                return
            bv = 1 << best_v
            dfs(adj, mask & ~(bv | best_nb), taken + 1)
            dfs(adj, mask & ~bv, taken)
            return
        if taken > best[0]:
            best[0] = taken

    dfs(adj, mask0, 0)
    return best[0]


def solve_graph(adj, n):
    # Independence number, summed over connected components.
    mask = (1 << n) - 1
    total = 0
    while mask:
        lsb = mask & -mask
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            fr = frontier
            while fr:
                b = fr & -fr
                nxt |= adj[b.bit_length() - 1]
                fr ^= b
            frontier = nxt & mask & ~comp
            comp |= frontier
        total += alpha(adj, comp)
        mask &= ~comp
    return n - total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    i = 1
    out = []
    bits = BITS
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        out.append(str(solve_graph(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                data = f.read()
            result = solve(data)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
                f.write(result)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


main()
