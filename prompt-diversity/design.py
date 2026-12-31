"""Identical evidence for all arms. No outcomes returned to fitting code."""
from dataclasses import dataclass
import numpy as np
SEEDS = tuple(range(8101,8133))
LEVELS = (1,2,4,8,16)
DAYS, N = 30, 16

def templates(seed, size):
    block, start = divmod(seed-SEEDS[0],16)
    bank = np.random.default_rng(9050+block).permutation(16)
    return np.roll(bank, -start)[:size]

def grid(seed, size):
    ids = np.tile(templates(seed,size),16//size)
    return (16*ids[:,None]+np.arange(16)).ravel()

@dataclass
class Schedule:
    truth: np.ndarray
    initial: np.ndarray
    duration: np.ndarray
    start: np.ndarray
    reports: np.ndarray
    due: np.ndarray
    form: np.ndarray

def schedule(seed):
    g=np.random.default_rng(seed)
    initial=g.permutation(np.tile(np.arange(4),4))
    alt=(initial+g.integers(1,4,N))%4
    duration=g.permutation([0]*4+[99]*4+[2,3,5,9]*2)
    start=np.where(duration==99,g.integers(6,13,N),g.integers(6,18,N))
    day=np.arange(1,31)[:,None]
    moved=(day>=start)&(day<start+duration)
    truth=np.where(moved,alt,initial)
    reports=np.where(moved^(g.random((30,N))<.1),alt,initial)
    due=day+g.choice([1,3],size=(30,N))
    form=(day-1+g.integers(10,size=(1,N)))%10
    return Schedule(truth,initial,duration,start,reports,due,form)

def latest(initial, reports, due):
    source=np.arange(1,31)[:,None]
    last=np.stack([np.where(due<=day,source,0).max(0) for day in range(1,31)])
    assert np.all(last < source)
    return np.vstack((initial,reports))[last,np.arange(N)]

def targets(seed):
    w=schedule(seed)
    return latest(w.initial,w.reports,w.due)
