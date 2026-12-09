"""Multi-ball interaction table.

A ball is a deterministic transition system: a 64-bit state and a step
function.  A table hosts several balls; an action names an actor and a
target, so the same interface covers

    human -> ball        actor = "human"
    ball  -> ball        actor = another ball's name
    ball  -> itself      actor = target

Every step takes a snapshot of all states, applies the action to the
target, ticks every ball against the snapshot (a synchronous update),
and stores the observation.  Deterministic: the same initial states and
the same action list give the same history.

    python3 -m lit_operator.interact
"""

from dataclasses import dataclass

MASK = (1 << 64) - 1


@dataclass(frozen=True)
class Action:
    actor: str
    target: str
    kind: str
    value: int = 0


class Ball:
    def __init__(self, name, state, step, observe=None):
        self.name = name
        self.state = int(state) & MASK
        self.step = step
        self.observe = observe or (lambda s: {"state": s})

    def __repr__(self):
        return "Ball(%s, %d)" % (self.name, self.state)


class Table:
    def __init__(self, balls):
        self.balls = {b.name: b for b in balls}
        if len(self.balls) != len(balls):
            raise ValueError("duplicate ball name")
        self.log = []

    def snapshot(self):
        return {n: b.state for n, b in self.balls.items()}

    def observe(self):
        return {n: b.observe(b.state) for n, b in self.balls.items()}

    def step(self, action):
        if action.target not in self.balls:
            raise KeyError("no such target: %s" % action.target)
        if action.actor != "human" and action.actor not in self.balls:
            raise KeyError("no such actor: %s" % action.actor)
        world = self.snapshot()
        nxt = {}
        for name, ball in self.balls.items():
            incoming = action if name == action.target else None
            nxt[name] = ball.step(ball.state, incoming, world) & MASK
        for name, value in nxt.items():
            self.balls[name].state = value
        obs = self.observe()
        self.log.append((action, obs))
        return obs

    def run(self, actions):
        return [self.step(a) for a in actions]


def _firm(rival):
    """A price-setting firm: obey a set_price action, otherwise undercut."""
    def step(state, incoming, world):
        if incoming is not None and incoming.kind == "set_price":
            return incoming.value
        return max(0, world[rival] - 1)
    return step


if __name__ == "__main__":
    a = Ball("A", 50, _firm("B"))
    b = Ball("B", 50, _firm("A"))
    table = Table([a, b])

    print("start", table.snapshot())
    table.step(Action("human", "A", "set_price", 60))
    print("human sets A = 60", table.snapshot())
    for i in range(5):
        table.step(Action("A", "B", "tick", 0))
        print("round", i + 1, table.snapshot())
