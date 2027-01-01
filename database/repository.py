
import json

from datetime import datetime, timezone
from typing import Any

from database.connection import get_connection


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _upsert_dataset(
    connection,
    dataset: dict[str, Any],
) -> None:
    """
    Register dataset metadata or update its
    existing metadata without changing its ID.
    """

    feature_names = dataset["feature_names"]

    connection.execute(
        """
        INSERT INTO datasets (
            dataset_id,
            dataset_source,
            split_name,
            total_records,
            feature_count,
            feature_names_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(dataset_id) DO UPDATE SET
            dataset_source = excluded.dataset_source,
            split_name = excluded.split_name,
            total_records = excluded.total_records,
            feature_count = excluded.feature_count,
            feature_names_json = excluded.feature_names_json
        """,
        (
            dataset["dataset_id"],
            dataset["dataset_source"],
            dataset["split_name"],
            dataset["total_records"],
            len(feature_names),
            json.dumps(feature_names),
            dataset.get("created_at") or _utc_now(),
        ),
    )


def register_dataset(
    dataset: dict[str, Any],
) -> None:
    """Persist dataset metadata."""

    with get_connection() as connection:
        _upsert_dataset(connection, dataset)


def save_analysis_run(
    dataset: dict[str, Any],
    run: dict[str, Any],
    sample_size: int,
    random_state: int,
    incidents: list[dict[str, Any]],
) -> None:
    """
    Persist an analysis run and all its incidents
    in one transaction.
    """

    summary = run["summary"]

    baseline = summary["statistical_baseline"]
    isolation_forest = summary["isolation_forest"]

    created_at = run["created_at"]
    completed_at = run.get("completed_at") or created_at

    with get_connection() as connection:

        # 1. Register dataset.
        _upsert_dataset(connection, dataset)

        # 2. Save analysis run.
        connection.execute(
            """
            INSERT INTO analysis_runs (
                run_id,
                dataset_id,
                status,
                sample_size,
                random_state,
                records_processed,
                statistical_normal,
                statistical_anomaly,
                isolation_forest_normal,
                isolation_forest_anomaly,
                incidents_created,
                created_at,
                completed_at,
                error_message
            )
            VALUES (
                ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL
            )
            """,
            (
                run["run_id"],
                dataset["dataset_id"],
                sample_size,
                random_state,
                summary["records_processed"],
                baseline["predicted_normal"],
                baseline["predicted_anomaly"],
                isolation_forest["predicted_normal"],
                isolation_forest["predicted_anomaly"],
                summary["incidents_created"],
                created_at,
                completed_at,
            ),
        )

        # 3. Save detected anomalies and their incident IDs.
        for incident in incidents:

            cursor = connection.execute(
                """
                INSERT INTO anomaly_results (
                    run_id,
                    block_id,
                    prediction,
                    statistical_prediction,
                    statistical_rule_count,
                    isolation_forest_prediction,
                    anomaly_score,
                    decision_function,
                    features_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["run_id"],
                    incident["block_id"],
                    "Anomaly",
                    incident["statistical_prediction"],
                    incident["statistical_rule_count"],
                    incident["isolation_forest_prediction"],
                    incident["anomaly_score"],
                    incident["decision_function"],
                    json.dumps(incident["features"]),
                    incident["created_at"],
                ),
            )

            anomaly_result_id = cursor.lastrowid

            connection.execute(
                """
                INSERT INTO incident_reports (
                    incident_id,
                    anomaly_result_id,
                    status,
                    report_json,
                    error_message,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, 'pending', NULL, NULL, ?, ?)
                """,
                (
                    incident["incident_id"],
                    anomaly_result_id,
                    incident["created_at"],
                    incident["created_at"],
                ),
            )


def run_exists(run_id: str) -> bool:
    """Check whether an analysis run exists."""

    with get_connection() as connection:

        result = connection.execute(
            """
            SELECT 1
            FROM analysis_runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()

    return result is not None


def _incident_to_dict(row) -> dict[str, Any]:
    """Convert a database row to the complete incident API structure."""

    incident = dict(row)

    incident["features"] = json.loads(
        incident.pop("features_json")
    )

    report_json = incident.pop("report_json")

    incident["report"] = (
        json.loads(report_json)
        if report_json is not None
        else None
    )

    return incident


INCIDENT_QUERY = """
    SELECT
        ir.incident_id,
        ir.status AS report_status,
        ir.report_json,

        ar.run_id,
        ar.block_id,
        ar.statistical_prediction,
        ar.statistical_rule_count,
        ar.isolation_forest_prediction,
        ar.anomaly_score,
        ar.decision_function,
        ar.features_json,

        ir.created_at

    FROM incident_reports AS ir

    JOIN anomaly_results AS ar
        ON ir.anomaly_result_id = ar.result_id
"""


def list_incidents(
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve all incidents or filter by analysis run."""

    query = INCIDENT_QUERY
    parameters = ()

    if run_id is not None:
        query += " WHERE ar.run_id = ?"
        parameters = (run_id,)

    query += " ORDER BY ir.created_at DESC"

    with get_connection() as connection:

        rows = connection.execute(
            query,
            parameters,
        ).fetchall()

    return [
        _incident_to_dict(row)
        for row in rows
    ]


def get_incident(
    incident_id: str,
) -> dict[str, Any] | None:
    """Retrieve an individual incident."""

    query = INCIDENT_QUERY + """
        WHERE ir.incident_id = ?
    """

    with get_connection() as connection:

        row = connection.execute(
            query,
            (incident_id,),
        ).fetchone()

    if row is None:
        return None

    return _incident_to_dict(row)

def update_incident_report(
    incident_id: str,
    *,
    status: str,
    report: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> None:
    """
    Update an existing incident report.

    Supported final states:
        generated: a validated report is available.
        failed: report generation failed.
    """

    if status == "generated":

        if report is None:
            raise ValueError(
                "A generated report must contain report data."
            )

        serialized_report = json.dumps(
            report,
            ensure_ascii=False,
            allow_nan=False,
        )

        error_message = None

    elif status == "failed":

        if report is not None:
            raise ValueError(
                "A failed report cannot contain generated report data."
            )

        if not error_message or not error_message.strip():
            raise ValueError(
                "A failure message is required."
            )

        serialized_report = None

    else:

        raise ValueError(
            "Status must be 'generated' or 'failed'."
        )

    updated_at = _utc_now()

    with get_connection() as connection:

        cursor = connection.execute(
            """
            UPDATE incident_reports

            SET
                status = ?,
                report_json = ?,
                error_message = ?,
                updated_at = ?

            WHERE incident_id = ?
            """,
            (
                status,
                serialized_report,
                error_message,
                updated_at,
                incident_id,
            ),
        )

        if cursor.rowcount != 1:
            raise LookupError(
                f"Incident not found: {incident_id}"
            )


def get_incident_report(
    incident_id: str,
) -> dict[str, Any] | None:
    """
    Retrieve an incident's LLM report and generation status.
    """

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT
                incident_id,
                status,
                report_json,
                error_message,
                created_at,
                updated_at

            FROM incident_reports

            WHERE incident_id = ?
            """,
            (incident_id,),
        ).fetchone()

    if row is None:
        return None

    result = dict(row)

    report_json = result.pop("report_json")

    result["report"] = (
        json.loads(report_json)
        if report_json is not None
        else None
    )

    return result
