"""Global indexing of directed communication channels."""
from __future__ import annotations

import numpy as np

__all__ = ["ChannelIndex"]


class ChannelIndex:
    """Maps a directed channel ``(i, j)`` (message from sender j to receiver i)
    to a global coordinate of the gate vector ``g in R^{|E|}``.

    Channels are ordered by receiver first, which makes ``G`` block diagonal
    with contiguous blocks.
    """

    def __init__(self, adjacency: np.ndarray):
        adjacency = np.asarray(adjacency, dtype=bool)
        assert adjacency.ndim == 2 and adjacency.shape[0] == adjacency.shape[1]
        self.n_agents = adjacency.shape[0]
        assert not adjacency.diagonal().any(), "no self-channels"
        self.adjacency = adjacency
        pairs = [(i, j) for i in range(self.n_agents)
                 for j in range(self.n_agents) if adjacency[i, j]]
        self.pairs = pairs
        self.n_channels = len(pairs)
        self._idx = {p: e for e, p in enumerate(pairs)}
        self.recv = np.array([i for i, _ in pairs], dtype=int)
        self.send = np.array([j for _, j in pairs], dtype=int)
        self.blocks = [np.where(self.recv == i)[0] for i in range(self.n_agents)]
        # column of this channel in the (N, n_slots, d_h) psi tensor
        self.col = self.send.copy()
        self.n_slots = self.n_agents

    def __len__(self) -> int:
        return self.n_channels

    def index(self, i: int, j: int) -> int:
        return self._idx[(i, j)]

    def in_edges(self, i: int) -> np.ndarray:
        """Global indices of all channels *into* agent i (a 'recv' action)."""
        return self.blocks[i]

    def out_edges(self, j: int) -> np.ndarray:
        """Global indices of all channels *out of* agent j (a 'send' action)."""
        return np.where(self.send == j)[0]

    def senders_of_block(self, i: int) -> np.ndarray:
        return self.send[self.blocks[i]]

    def dense_mask(self) -> np.ndarray:
        """(N, N) boolean, True where a channel exists."""
        return self.adjacency.copy()
