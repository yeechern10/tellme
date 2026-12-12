"""Short refs that stand in for database ids in LLM inputs (hard constraint: LLMs never see UUIDs).

A RefMap belongs to one pipeline run (articles `A_n`, events `E_n`) or one prompt (keywords `K_n`), not to the
shared domain objects, so concurrent runs or events cannot overwrite each other's refs.
"""

from logging import Logger
from typing import Generic, Hashable, Iterable, Optional, TypeVar

K = TypeVar("K", bound=Hashable)


class RefMap(Generic[K]):
    def __init__(self, prefix: str):
        self.prefix = prefix
        self._id_by_ref: dict[str, K] = {}
        self._ref_by_id: dict[K, str] = {}

    def add(self, id_: K, ref: Optional[str] = None) -> str:
        """Give `id_` a ref (the next `<prefix>_<n>` unless one is supplied) and return it. Idempotent."""
        if id_ in self._ref_by_id:
            return self._ref_by_id[id_]
        ref = ref or f"{self.prefix}_{len(self._id_by_ref) + 1}"
        if ref in self._id_by_ref:
            raise ValueError(f"ref {ref!r} is already in use")
        self._id_by_ref[ref] = id_
        self._ref_by_id[id_] = ref
        return ref

    def ref(self, id_: K) -> str:
        return self._ref_by_id[id_]

    def id(self, ref: str) -> Optional[K]:
        return self._id_by_ref.get(ref)

    def ids(self, refs: Iterable[str], logger: Optional[Logger] = None, kind: str = "") -> list[K]:
        """Map refs from an LLM answer back to ids, logging and dropping refs the model invented."""
        known = []
        for ref in refs:
            id_ = self._id_by_ref.get(ref)
            if id_ is None:
                if logger:
                    logger.warning(f"LLM returned unknown {kind or self.prefix} ref {ref!r}; ignoring it.")
            else:
                known.append(id_)
        return known

    def __contains__(self, id_: object) -> bool:
        return id_ in self._ref_by_id

    def __len__(self) -> int:
        return len(self._id_by_ref)
