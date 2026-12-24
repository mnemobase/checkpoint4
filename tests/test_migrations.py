from argparse import Namespace

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from app.database import Base


def test_upgrade_preserves_service_data_and_matches_orm(tmp_path):
    url = f"sqlite:///{tmp_path / 'upgrade.db'}"
    config = Config("alembic.ini")
    config.cmd_opts = Namespace(x=[f"url={url}"])
    command.upgrade(config, "0001")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO users (id, username, password_hash, role, created_at) VALUES (1, 'user', 'hash', 'user', CURRENT_TIMESTAMP)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO documents (id, filename, sha256, status, uploaded_by, created_at, updated_at) VALUES (1, 'paper.pdf', 'abc', 'ready', 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO queries (id, user_id, question, mode, k, answer, refused, sources, latency_ms, tokens_in, tokens_out, created_at) VALUES (1, 1, 'question', 'dense', 8, 'answer', false, '[]', 100, 1, 1, CURRENT_TIMESTAMP)"
            )
        )
    command.upgrade(config, "head")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT answer FROM queries")).scalar_one() == "answer"
        assert conn.execute(text("SELECT filename FROM documents")).scalar_one() == "paper.pdf"
        assert conn.execute(text("SELECT username FROM users")).scalar_one() == "user"
        assert "experiments" not in inspect(conn).get_table_names()
        assert "experiment_metrics" not in inspect(conn).get_table_names()
        assert "mode" not in {column["name"] for column in inspect(conn).get_columns("queries")}
        assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []
    command.downgrade(config, "0001")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT mode FROM queries")).scalar_one() == "hybrid_rerank"
    command.upgrade(config, "head")
    engine.dispose()
