import logging
import os
import sys

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy.engine import make_url

from app.core.config import get_settings

logger = logging.getLogger("postgres-bootstrap")


def bootstrap() -> None:
    admin_url = os.environ.get("POSTGRES_ADMIN_URL", "")
    app_url = os.environ.get("RESEARCH_DATABASE_URL", "")
    migration_url = os.environ.get("MIGRATION_DATABASE_URL", "")
    if not admin_url or not app_url or not migration_url:
        raise ValueError(
            "POSTGRES_ADMIN_URL, MIGRATION_DATABASE_URL, and RESEARCH_DATABASE_URL are required"
        )

    admin = make_url(admin_url)
    application = make_url(app_url)
    migrator = make_url(migration_url)
    urls = (admin, application, migrator)
    if (
        any(url.get_backend_name() != "postgresql" for url in urls)
        or len({(url.host, url.port, url.database) for url in urls}) != 1
        or any(not url.username or not url.password for url in urls)
        or len({url.username for url in urls}) != 3
        or not application.database
    ):
        raise ValueError("Admin, migration, and application URLs must be distinct PostgreSQL roles for one database")

    with (
        psycopg.connect(admin_url, autocommit=True) as connection,
        connection.cursor() as cursor,
    ):
        for role in (application, migrator):
            cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role.username,))
            statement = (
                sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}")
                if cursor.fetchone()
                else sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}")
            ).format(sql.Identifier(role.username), sql.Literal(role.password))
            cursor.execute(statement)
            cursor.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                    sql.Identifier(role.database),
                    sql.Identifier(role.username),
                )
            )

        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cursor.execute(
            sql.SQL("GRANT USAGE, CREATE ON SCHEMA public TO {}").format(
                sql.Identifier(migrator.username)
            )
        )
        cursor.execute(
            sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(
                sql.Identifier(application.username)
            )
        )
        cursor.execute(
            sql.SQL(
                "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}"
            ).format(sql.Identifier(application.username))
        )
        cursor.execute(
            sql.SQL(
                "GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public TO {}"
            ).format(sql.Identifier(application.username))
        )
        cursor.execute(
            sql.SQL(
                "ALTER DEFAULT PRIVILEGES FOR ROLE {} IN SCHEMA public "
                "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {}"
            ).format(
                sql.Identifier(migrator.username),
                sql.Identifier(application.username),
            )
        )
        cursor.execute(
            sql.SQL(
                "ALTER DEFAULT PRIVILEGES FOR ROLE {} IN SCHEMA public "
                "GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO {}"
            ).format(
                sql.Identifier(migrator.username),
                sql.Identifier(application.username),
            )
        )

    os.environ["RESEARCH_DATABASE_URL"] = migration_url
    get_settings.cache_clear()
    command.upgrade(Config("alembic.ini"), "head")
    logger.info("Research database role is ready and Alembic migrations are applied")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    try:
        bootstrap()
    except (OSError, ValueError, psycopg.Error) as error:
        logger.error("PostgreSQL bootstrap failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
