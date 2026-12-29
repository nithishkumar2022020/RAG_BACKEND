from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import get_settings
from app.research.store import Base, EmbeddingVector, UTCDateTime

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()
config.set_main_option(
    "sqlalchemy.url",
    settings.research_database_url.replace("%", "%%"),
)
target_metadata = Base.metadata

_DIALECT_SPECIFIC_INDEXES = frozenset(
    {
        "ix_research_evidence_embedding_hnsw",
        "ix_research_evidence_fts_gin",
    }
)


def include_object(
    _object: object,
    name: str | None,
    type_: str,
    _reflected: bool,
    _compare_to: object,
) -> bool:
    return not (type_ == "index" and name in _DIALECT_SPECIFIC_INDEXES)


def render_item(type_: str, obj: object, autogen_context: object) -> str | bool:
    if type_ == "type" and isinstance(obj, UTCDateTime):
        autogen_context.imports.add("from app.research.store import UTCDateTime")
        return f"UTCDateTime(timezone={obj.impl.timezone!r})"
    if type_ == "type" and isinstance(obj, EmbeddingVector):
        autogen_context.imports.add("from app.research.store import EmbeddingVector")
        return f"EmbeddingVector(dimension={obj.dimension!r})"
    return False


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        render_as_batch=True,
        render_item=render_item,
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            render_as_batch=connection.dialect.name == "sqlite",
            render_item=render_item,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()
    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
