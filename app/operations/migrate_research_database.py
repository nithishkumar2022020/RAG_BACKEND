import argparse
import logging
import os
import sys
from collections.abc import Iterator

from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql.schema import Table

from app.core.config import get_settings
from app.operations.owner_mapping import load_owner_mapping, map_owner
from app.research.store import Base

logger = logging.getLogger("research-database-migration")


def _row_batches(engine: Engine, table: Table, batch_size: int) -> Iterator[list[dict]]:
    with engine.connect() as connection:
        result = connection.execute(select(table))
        while rows := result.mappings().fetchmany(batch_size):
            yield [dict(row) for row in rows]


def _copy_batch(engine: Engine, table: Table, rows: list[dict]) -> int:
    if engine.dialect.name == "postgresql":
        statement = postgresql_insert(table).values(rows).on_conflict_do_nothing()
    elif engine.dialect.name == "sqlite":
        statement = sqlite_insert(table).values(rows).on_conflict_do_nothing()
    else:
        raise ValueError("Research migration destination must be PostgreSQL or SQLite")
    with engine.begin() as connection:
        result = connection.execute(statement)
        return result.rowcount or 0


def migrate(
    source: Engine,
    target: Engine,
    batch_size: int,
    execute: bool,
    owner_mapping: dict[str, str] | None = None,
    require_owner_mapping: bool = False,
) -> dict[str, int]:
    if target.dialect.name != "postgresql":
        raise ValueError("Research migration destination must be Azure Database for PostgreSQL")
    table_counts = {}
    for table in Base.metadata.sorted_tables:
        source_count = source.scalar(select(func.count()).select_from(table))
        copied_count = 0
        if execute:
            for rows in _row_batches(source, table, batch_size):
                if "owner_sub" in table.columns:
                    for row in rows:
                        row["owner_sub"] = map_owner(
                            row["owner_sub"],
                            owner_mapping or {},
                            require_owner_mapping,
                        )
                copied_count += _copy_batch(target, table, rows)
        table_counts[table.name] = copied_count if execute else source_count
        logger.info(
            "Research table %s: source_rows=%s %s_rows=%s",
            table.name,
            source_count,
            "inserted" if execute else "planned",
            copied_count if execute else source_count,
        )
    return table_counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Copy research SQL rows to PostgreSQL idempotently. Run Alembic migrations "
            "on the destination first; this command never drops source or destination data."
        )
    )
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Copy rows; without this flag, only count source rows.",
    )
    parser.add_argument(
        "--owner-mapping",
        help="CSV with source_sub,target_sub columns for Cognito-to-Entra owner IDs.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 5000:
        parser.error("--batch-size must be between 1 and 5000")
    source_url = os.environ.get("SOURCE_RESEARCH_DATABASE_URL", "")
    target_url = os.environ.get("TARGET_RESEARCH_DATABASE_URL", "")
    if not source_url or not target_url:
        parser.error(
            "Set SOURCE_RESEARCH_DATABASE_URL and TARGET_RESEARCH_DATABASE_URL "
            "through a secure environment/secret store"
        )
    if source_url == target_url:
        parser.error("Source and target research database URLs must differ")
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    source = create_engine(source_url, pool_pre_ping=True)
    target = create_engine(target_url, pool_pre_ping=True)
    try:
        owner_mapping = load_owner_mapping(args.owner_mapping)
        migrate(
            source,
            target,
            args.batch_size,
            args.execute,
            owner_mapping=owner_mapping,
            require_owner_mapping=settings.identity_provider == "entra_id",
        )
    except (OSError, ValueError, SQLAlchemyError) as error:
        logger.error("Research database migration failed: %s", error)
        return 1
    finally:
        source.dispose()
        target.dispose()
    logger.info(
        "Research database %s completed",
        "copy" if args.execute else "dry run",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
