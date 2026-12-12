import math

from datafusion import SessionContext, udf
from geodatafusion import register_all
from geodatafusion.geo import Buffer


def _ctx() -> SessionContext:
    ctx = SessionContext()
    register_all(ctx)
    return ctx


def test_st_buffer_point_area():
    sql = "SELECT ST_Area(ST_Buffer(ST_GeomFromText('POINT(0 0)'), 10.0)) AS area"
    area = _ctx().sql(sql).to_arrow_table().column("area")[0].as_py()
    assert 310.0 <= area <= math.pi * 100


def test_st_buffer_negative_polygon_and_null_distance():
    sql = """
        SELECT
            ST_Area(ST_Buffer(ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))'), -2.0)) AS shrunk,
            ST_Buffer(ST_GeomFromText('POINT(0 0)'), NULL) IS NULL AS null_distance
    """
    table = _ctx().sql(sql).to_arrow_table()
    assert abs(table.column("shrunk")[0].as_py() - 36.0) < 1e-6
    assert table.column("null_distance")[0].as_py() is True


def test_buffer_class_registers_udf():
    ctx = _ctx()
    ctx.register_udf(udf(Buffer(coord_type="interleaved")))
    sql = "SELECT ST_Area(ST_Buffer(ST_GeomFromText('POINT(0 0)'), 1.0)) AS area"
    area = ctx.sql(sql).to_arrow_table().column("area")[0].as_py()
    assert 3.0 <= area <= math.pi


def test_st_buffer_ignores_empty_members():
    sql = """
        SELECT ST_Area(ST_Buffer(ST_GeomFromText(
            'GEOMETRYCOLLECTION(POLYGON EMPTY, POINT(0 0))'
        ), 1.0)) AS area
    """
    area = _ctx().sql(sql).to_arrow_table().column("area")[0].as_py()
    assert 3.0 <= area <= math.pi
