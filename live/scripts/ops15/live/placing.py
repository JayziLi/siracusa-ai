"""摆位：下一步拖谁、拖到哪、朝哪。只用标准库；不截图、不发触控、不等内存。

  plan()     从现在的站位到方案，最少要拖哪几次
  settle()   拖一次、读一次内存、按内存重新算下一步，直到内存里全部到位
  landing()  从备战区上场的人直接放哪一格，后面拖得最少

客户端规则：把人拖到另一个干员身上，两人互换格子，被换的人朝向不变；他必须能站到对方原来的格子上。
（12-19 录像：拿起近战干员时，第 9 行站着人的格子也亮绿，近战站不了的高台不亮。）"""
from collections import Counter, namedtuple
from itertools import permutations, product

Step = namedtuple("Step", "uid row col dir kind")                           # kind: move / swap / turn
Result = namedtuple("Result", "done want left drags why swap")              # swap: 这次之后还能不能用互换


def plan(now, want, *, can, swap=True, blocked=(), fixed=()):
    """最少的拖动，[Step]。已经到位返回 []，没有办法返回 None。

    now, want  {uid: (row, col, dir)}，人相同
    can        {uid: 他能站的格子}
    blocked    不能用来让位的格子
    fixed      不会动的占格（召唤物）"""
    now, steps, fixed = dict(now), [], set(fixed)
    if any(want[u][:2] in fixed for u in want if now[u] != want[u]):
        return None
    while True:
        wrong = [u for u in want if now[u] != want[u]]
        if not wrong:
            return steps
        at = {v[:2]: u for u, v in now.items()}
        # 目标格空着，或者只差朝向：一次到位，不依赖别人
        uid = next((u for u in wrong if at.get(want[u][:2], u) == u), None)
        to = want[uid] if uid is not None else _open_ring(now, want, wrong, at, can) if swap else None
        if uid is None:
            uid, to = to or _step_aside(want, wrong, can, set(at) | fixed | set(blocked)) or (None, None)
            if uid is None:
                return None
        src, other = now[uid], at.get(to[:2])
        if other not in (None, uid):
            now[other] = (*src[:2], now[other][2])
        now[uid] = to
        steps.append(Step(uid, *to, "turn" if other == uid else "swap" if other is not None else "move"))


def _open_ring(now, want, wrong, at, can):
    """剩下的人互相占着目标格，成环。k 个人的环拖 k-1 次：最后一个人不用拖，别人互换时会把他带到位。
    从占着他目标格的人开始拖，所以一路被换下来的人都会先落在这一格，他们得站得了；他的朝向最好本来就对。"""
    best = None
    for last in wrong:
        hole, ring = want[last][:2], [at[want[last][:2]]]
        while ring[-1] != last:
            ring.append(at[want[ring[-1]][:2]])
        if all(hole in can[u] for u in ring[1:]):
            cost = now[last][2] != want[last][2], len(ring)
            if best is None or cost < best[0]:
                best = cost, ring[0]
    return best and (best[1], want[best[1]])


def _step_aside(want, wrong, can, taken):
    """不能互换时，环里一个人先让到空格：离他的目标最近、别人也不要的那一格。"""
    taken = taken | {v[:2] for v in want.values()}
    options = [(abs(c[0] - want[u][0]) + abs(c[1] - want[u][1]), c, i) for i, u in enumerate(wrong) for c in can[u] if c not in taken]
    if not options:
        return None
    _, cell, i = min(options)
    return wrong[i], (*cell, want[wrong[i]][2])


def deal(now, want, kits, **rules):
    """kits 相等的人可以互换目标，选拖动最少的分法。返回新的 want；一样多时保持原样。"""
    groups = []
    for u in want:
        g = next((g for g in groups if kits and kits.get(u) is not None and kits.get(g[0]) == kits[u]), None)
        g.append(u) if g else groups.append([u])
    groups = [g for g in groups if len(g) > 1 and any(now[u] != want[u] for u in g)]
    best = None
    for pick in product(*(permutations(g) for g in groups)):
        x = {**want, **{u: want[v] for g, p in zip(groups, pick) for u, v in zip(g, p)}}
        steps = plan(now, x, **rules)
        if steps is not None and (best is None or len(steps) < best[0]):
            best = len(steps), x
    return best[1] if best else dict(want)


def settle(hands, want, *, can, fixed=(), kits=None, swap=True, pause=lambda: None):
    """hands.board() -> {uid: (row, col, dir)}，刚从内存读到的
    hands.put(uid, row, col, dir) -> 'ok' / 'miss' / 'gone'，只发一次拖放；成没成以 board() 为准
    pause()：有一次拖放没看到结果时，等迟到的内存回执。之后才会重拖，或者才承认全部到位。"""
    want, blocked, missed, drags, doubt = dict(want), set(), Counter(), 0, False
    limit = 4 * len(want) + 12

    def end(why, now=None):
        left = [u for u in want if not now or now.get(u) != want[u]] if why else []
        return Result(not why, want, left, drags, why, swap)

    while True:
        if doubt:
            pause()
            doubt = False
        now = hands.board()
        if set(now) != set(want):
            return end(f"场上的人和方案不同：缺 {sorted(set(want) - set(now))}，多 {sorted(set(now) - set(want))}", now)
        rules = dict(can=can, swap=swap, blocked=blocked, fixed=fixed)
        want = deal(now, want, kits, **rules)
        steps = plan(now, want, **rules)
        if not steps:
            return end("" if steps == [] else "没有能让位的空格，或者目标格被召唤物占着", now)
        if drags >= limit:
            return end(f"拖了 {drags} 次仍未到位", now)
        uid, *to, kind = steps[0]
        to, key = tuple(to), (uid, *steps[0][1:3])
        said = hands.put(uid, *to)
        drags += 1
        if said == "ok" and hands.board().get(uid) == to:
            missed[key] = 0
            continue
        doubt = True
        missed[key] += 1
        if missed[key] >= 3 and kind == "swap":             # 一次没做成可能只是没抓住；三次都不成，才算客户端不收互换
            swap, missed[key] = False, 0
        elif missed[key] >= 3:
            if to[:2] == want[uid][:2]:
                return end(f"{uid} 连续 3 次没能放到 {to}", now)
            blocked.add(to[:2])                         # 让位用的空格不收，换一格


def landing(uid, now, want, *, can, fixed=()):
    """上场的人放哪一格。want 是把他算进去的方案（预计的就行）。目标格空着就直接放；站着别人，就放到那个人要去的格子，
    之后互换一次两人都到位；再有人就继续往下找。找不到返回 None，由调用的人随便选一个空格。"""
    at, cell, seen = {v[:2]: u for u, v in now.items()}, want.get(uid), set()
    while cell and cell[:2] in at:
        x = at[cell[:2]]
        if x in seen or x not in want:
            return None
        seen.add(x)
        cell = want[x]
    return (*cell[:2], want[uid][2]) if cell and cell[:2] in can[uid] and cell[:2] not in set(fixed) else None
