from fastapi import APIRouter, Query, Request
from psycopg.rows import dict_row

from ...db.retrieve import list_keyword_tree
from ...schemas import KeywordNode, build_keyword_nodes

router = APIRouter()


@router.get("/keywords", response_model=list[KeywordNode])
def list_keywords(
    request: Request,
    used: bool = Query(False, description="Only keywords with at least one stored event (counting the ones below)"),
) -> list[KeywordNode]:
    """The IPTC keyword tree, root first then depth-first, with event counts for the events filter."""
    with request.app.state.db.connection() as conn:
        nodes = build_keyword_nodes(list_keyword_tree(conn.cursor(row_factory=dict_row)))
    return [n for n in nodes if n.event_count] if used else nodes
