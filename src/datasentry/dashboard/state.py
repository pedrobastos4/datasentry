"""Lógica de estado da interface que dá para testar sem rodar o Streamlit."""

from __future__ import annotations

from collections.abc import Iterable


def batch_from_query(
    raw: str | None, already_applied: str | None, valid_ids: Iterable[int]
) -> int | None:
    """Lote pedido em ?lote=<id>, se ainda não foi aplicado e existir.

    `already_applied` evita reaplicar o parâmetro a cada rerun: senão o
    parâmetro antigo da URL desfaria a escolha feita no seletor.
    """
    if raw is None or raw == already_applied or not raw.isdigit():
        return None
    batch_id = int(raw)
    return batch_id if batch_id in set(valid_ids) else None
