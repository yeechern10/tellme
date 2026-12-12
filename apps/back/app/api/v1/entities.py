"""Read endpoints for the locations and companies events are tagged with (filters for GET /v1/events)."""

from typing import Optional

from fastapi import APIRouter, Query, Request
from psycopg.rows import dict_row

from ...db.retrieve import list_companies, list_locations
from ...schemas import CompanyNode, LocationNode

router = APIRouter()


@router.get("/locations", response_model=list[LocationNode])
def get_locations(
    request: Request,
    used: bool = Query(False, description="Only locations with at least one stored event (a country counts its "
                                          "subdivisions' events)"),
) -> list[LocationNode]:
    """Countries (ISO 3166-1) by name, each followed by its subdivisions (ISO 3166-2), with event counts."""
    with request.app.state.db.connection() as conn:
        return [LocationNode(**row) for row in list_locations(conn.cursor(row_factory=dict_row), used=used)]


@router.get("/companies", response_model=list[CompanyNode])
def get_companies(
    request: Request,
    query: Optional[str] = Query(None, description="Part of a company's name or alias"),
    used: bool = Query(False, description="Only companies with at least one stored event"),
    limit: int = Query(100, ge=1, le=1000),
) -> list[CompanyNode]:
    """Companies, most stored events first, with event counts."""
    with request.app.state.db.connection() as conn:
        rows = list_companies(conn.cursor(row_factory=dict_row), query=query, used=used, limit=limit)
    return [CompanyNode(**row) for row in rows]
