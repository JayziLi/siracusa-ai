"""What the critic may know and the policy may not (D39, D40).

A game's hidden core is drawn before its first decision, and the engine can rehearse the core fight at the end of a prep. Neither is
shown to the policy. In training both tell what a position is worth, so they come on top of the net's own value, in one line per round
of the game, fitted by least squares:

    value' = a[own core] + b x value + c x (what the last rehearsal before this round showed)

A decision's line is fitted on the rounds of training before and on this one's games, but not on its own game and those of its fold.
So nothing in it depends on the action that is being judged: the policy gradient keeps its direction and only loses noise."""
import numpy as np

CORES = ('boss_8', 'boss_9', 'boss_10', 'boss_14', 'boss_15', 'boss_16')
WIDTH = len(CORES)+1+5+3


def five(x):
    """(share of the core's life taken, beaten, part of the countdown left then, share after 30 and 60 seconds)"""
    share, won, sec, *early = x
    early = [share if e is None else e for e in (*early, None, None)[:2]]
    return [share, float(won), max(0., 1-sec/240) if won else 0., *early]


class Stack:
    """`known`: 'core' or 'core+rehearsal'. `keep`: what a round of training leaves of the sums before it; the net's values drift, so not for long."""
    def __init__(self, known, keep=.8, ridge=1e-3, folds=4):
        if known not in ('core', 'core+rehearsal', 'core+risk'):
            raise ValueError(known)
        self.known, self.keep, self.ridge, self.folds = known, keep, ridge, folds
        self.A, self.B, self.n = np.zeros((16, WIDTH, WIDTH)), np.zeros((16, WIDTH)), np.zeros(16)

    def rows(self, b, value):
        """The numbers of every decision."""
        m, at = len(CORES), len(CORES)+1
        X = np.zeros((b.n, WIDTH))
        X[np.arange(b.n), np.array([CORES.index(g['core']) for g in b.z])[b.game]] = 1
        X[:, m] = value
        if self.known == 'core+rehearsal':
            T = np.zeros((len(b.z), 17, 8))
            for i, g in enumerate(b.z):
                for r, by in g['reh'].items():      # later rounds overwrite what an earlier rehearsal said
                    own = five(by[g['core']]) if g['core'] in by else [0.]*5
                    mean = np.mean([five(x)[:3] for x in by.values()], 0).tolist() if len(by) > 1 else [0.]*3
                    T[i, int(r)+1:] = own+mean
            X[:, at:] = T[b.game, b.rnd]
        if self.known == 'core+risk':       # D89: risk.py's forecasts, made before it learned from these games
            X[:, at:at+2] = b.risk
        return X

    def values(self, b, value, y, X=None):
        """The critic's values with what is known. `y`: what was still to come at every decision."""
        X = self.rows(b, value) if X is None else X
        out, hold = np.array(value, float), self.ridge*np.eye(WIDTH)
        for r in np.unique(b.rnd):
            m = np.flatnonzero(b.rnd == r)
            folds = [m[b.game[m] % self.folds == k] for k in range(self.folds)]
            own = [(X[i].T@X[i], X[i].T@y[i], len(i)) for i in folds]
            A, B, n = (s[r]+sum(o[j] for o in own) for j, s in enumerate((self.A, self.B, self.n)))
            for i, (a, q, k) in zip(folds, own):
                if len(i) and n > k:
                    out[i] = X[i]@np.linalg.solve((A-a)/(n-k)+hold, (B-q)/(n-k)+hold[len(CORES)])       # in doubt the value as it is
        return out

    def learn(self, b, value, y, X=None):
        """Takes in a round of games after its values were used. `y`: what was still to come at every decision."""
        X = self.rows(b, value) if X is None else X
        for s in (self.A, self.B, self.n):
            s *= self.keep
        for r in np.unique(b.rnd):
            m = b.rnd == r
            self.A[r] += X[m].T@X[m]
            self.B[r] += X[m].T@y[m]
            self.n[r] += m.sum()

    def state(self):
        import torch
        return dict(known=self.known, A=torch.from_numpy(self.A.copy()), B=torch.from_numpy(self.B.copy()), n=torch.from_numpy(self.n.copy()))

    def load(self, s):
        if s and s['known'] == self.known and tuple(s['A'].shape) == self.A.shape:
            self.A, self.B, self.n = (s[k].numpy().copy() for k in ('A', 'B', 'n'))
