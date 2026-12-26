import sqlite3

from database.connection import get_connection


SCHEMA_STATEMENTS = (

    """
    CREATE TABLE IF NOT EXISTS datasets (

        dataset_id TEXT PRIMARY KEY,

        dataset_source TEXT NOT NULL,

        split_name TEXT NOT NULL,

        total_records INTEGER NOT NULL
            CHECK(total_records >= 0),

        feature_count INTEGER NOT NULL
            CHECK(feature_count >= 0),

        feature_names_json TEXT NOT NULL,

        created_at TEXT NOT NULL
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS analysis_runs (

        run_id TEXT PRIMARY KEY,

        dataset_id TEXT NOT NULL,

        status TEXT NOT NULL
            CHECK(status IN (
                'running',
                'completed',
                'failed'
            )),

        sample_size INTEGER NOT NULL
            CHECK(sample_size > 0),

        random_state INTEGER NOT NULL
            CHECK(random_state >= 0),

        records_processed INTEGER NOT NULL DEFAULT 0,

        statistical_normal INTEGER NOT NULL DEFAULT 0,

        statistical_anomaly INTEGER NOT NULL DEFAULT 0,

        isolation_forest_normal INTEGER NOT NULL DEFAULT 0,

        isolation_forest_anomaly INTEGER NOT NULL DEFAULT 0,

        incidents_created INTEGER NOT NULL DEFAULT 0,

        created_at TEXT NOT NULL,

        completed_at TEXT,

        error_message TEXT,

        FOREIGN KEY(dataset_id)
            REFERENCES datasets(dataset_id)
            ON DELETE RESTRICT
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS anomaly_results (

        result_id INTEGER PRIMARY KEY AUTOINCREMENT,

        run_id TEXT NOT NULL,

        block_id TEXT NOT NULL,

        prediction TEXT NOT NULL
            CHECK(prediction IN ('Normal', 'Anomaly')),

        statistical_prediction TEXT NOT NULL
            CHECK(statistical_prediction IN ('Normal', 'Anomaly')),

        statistical_rule_count INTEGER NOT NULL
            CHECK(statistical_rule_count >= 0),

        isolation_forest_prediction TEXT NOT NULL
            CHECK(isolation_forest_prediction IN ('Normal', 'Anomaly')),

        anomaly_score REAL NOT NULL,

        decision_function REAL NOT NULL,

        features_json TEXT NOT NULL,

        created_at TEXT NOT NULL,

        UNIQUE(run_id, block_id),

        FOREIGN KEY(run_id)
            REFERENCES analysis_runs(run_id)
            ON DELETE RESTRICT
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS incident_reports (

        incident_id TEXT PRIMARY KEY,

        anomaly_result_id INTEGER NOT NULL UNIQUE,

        status TEXT NOT NULL DEFAULT 'pending'
            CHECK(status IN (
                'pending',
                'generated',
                'failed'
            )),

        report_json TEXT,

        error_message TEXT,

        created_at TEXT NOT NULL,

        updated_at TEXT NOT NULL,

        FOREIGN KEY(anomaly_result_id)
            REFERENCES anomaly_results(result_id)
            ON DELETE RESTRICT
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_analysis_runs_dataset
    ON analysis_runs(dataset_id, created_at)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_anomaly_results_run
    ON anomaly_results(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_incident_reports_status
    ON incident_reports(status)
    """
)


def initialize_database() -> None:
    """
    Create the TraceLens database tables
    and indexes if they do not already exist.
    """

    try:

        with get_connection() as connection:

            for statement in SCHEMA_STATEMENTS:

                connection.execute(statement)

    except sqlite3.Error as exc:

        raise RuntimeError(
            "Failed to initialize TraceLens database."
        ) from exc