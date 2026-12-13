//! Implementation for writing delta checkpoints.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use delta_kernel::last_checkpoint_hint::LastCheckpointHint;
use url::Url;

use chrono::{TimeZone, Utc};
use delta_kernel::snapshot::Snapshot;
use delta_kernel::table_features::TableFeature;
use futures::{StreamExt, TryStreamExt};
use regex::Regex;
use tracing::{debug, error, warn};

use crate::kernel::transaction::PROTOCOL;
use crate::kernel::{Protocol, Version, spawn_blocking_with_span};
use crate::logstore::{DELTA_LOG_REGEX, LogStore, with_operation};
use crate::table::config::{TablePropertiesExt as _, TableProperty};
use crate::{DeltaResult, DeltaTableError};
use crate::{DeltaTable, open_table_with_version};

const REQUIRE_CHECKPOINT_PROTECTION_BEFORE_VERSION: &str =
    "delta.requireCheckpointProtectionBeforeVersion";

static CHECKPOINT_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"_delta_log/(\d{20})\.(checkpoint).*$").unwrap());

/// Matches multi-part checkpoint part files:
/// `<version>.checkpoint.<part (1-indexed, 10 digits)>.<num parts (10 digits)>.parquet`
static MULTI_PART_CHECKPOINT_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"_delta_log/(\d{20})\.checkpoint\.(\d{10})\.(\d{10})\.parquet$").unwrap()
});

/// Creates checkpoint for a given table version, table state and object store
///
/// The checkpoint is written to `log_store.write_root_url()` through the store's engine. Inside
/// an operation scope that is the isolated write target of the operation.
#[tracing::instrument(skip(log_store), fields(operation = "checkpoint", version = version, table_uri = %log_store.root_url()))]
pub(crate) async fn create_checkpoint_for(
    version: Version,
    log_store: &dyn LogStore,
) -> DeltaResult<()> {
    log_store.publish_logs(version).await?;

    let table_root = log_store.write_root_url();
    let engine = log_store.engine();

    let catalog_log_tail = log_store.catalog_log_tail().await?;
    let task_engine = engine.clone();
    let (snapshot, latest) = spawn_blocking_with_span(move || {
        let mut builder = Snapshot::builder_for(table_root).at_version(version);
        let mut latest_builder = None;
        if let Some(tail) = catalog_log_tail {
            builder = builder
                .with_log_tail(tail.log_tail.clone())
                .with_max_catalog_version(tail.max_version);
            latest_builder = Some((tail.log_tail, tail.max_version));
        }
        let snapshot = builder.build(task_engine.as_ref())?;
        // checkpointProtection only restricts checkpoints of protocols we cannot write, so the
        // latest table state, where the feature and its boundary are configured, is only needed
        // in that case.
        let protocol = snapshot.table_configuration().protocol();
        if PROTOCOL.can_write_to_protocol(protocol).is_ok() {
            return Ok::<_, delta_kernel::Error>((snapshot, None));
        }
        let mut latest = Snapshot::builder_from(snapshot.clone());
        if let Some((log_tail, max_version)) = latest_builder {
            latest = latest
                .with_log_tail(log_tail)
                .with_max_catalog_version(max_version);
        }
        let latest = latest.build(task_engine.as_ref())?;
        Ok((snapshot, Some(latest)))
    })
    .await
    .map_err(|e| DeltaTableError::Generic(e.to_string()))??;

    if let Some(latest) = latest {
        check_checkpoint_protection(version, snapshot.table_configuration().protocol(), &latest)?;
    }

    #[allow(deprecated)]
    let rle_key = TableProperty::CheckpointUseRunLengthEncoding.as_ref();
    if snapshot
        .table_configuration()
        .metadata()
        .configuration()
        .contains_key(rle_key)
    {
        warn!("{rle_key} is deprecated and ignored: checkpoint encoding is not configurable");
    }

    snapshot.checkpoint(engine.as_ref(), None)?;
    Ok(())
}

/// Enforces rule (b) of the `checkpointProtection` writer feature: a checkpoint for a version
/// before `delta.requireCheckpointProtectionBeforeVersion` may only be written by a writer that
/// supports every feature of the table protocol at that version. The feature and the boundary
/// are read from the `latest` table state, `protocol` is the protocol at `version`.
///
/// See <https://github.com/delta-io/delta/blob/master/protocol_rfcs/checkpoint-protection.md>.
fn check_checkpoint_protection(
    version: Version,
    protocol: &Protocol,
    latest: &Snapshot,
) -> DeltaResult<()> {
    let latest_config = latest.table_configuration();
    let protection_supported = latest_config
        .protocol()
        .writer_features()
        .is_some_and(|features| features.contains(&TableFeature::CheckpointProtection));
    if !protection_supported {
        return Ok(());
    }
    let Some(boundary) = latest_config
        .metadata()
        .configuration()
        .get(REQUIRE_CHECKPOINT_PROTECTION_BEFORE_VERSION)
    else {
        return Ok(());
    };
    // An unparsable boundary protects every version, which only requires writer support.
    if boundary
        .parse::<Version>()
        .is_ok_and(|boundary| version >= boundary)
    {
        return Ok(());
    }
    PROTOCOL.can_write_to_protocol(protocol).map_err(|err| {
        DeltaTableError::Generic(format!(
            "Cannot create a checkpoint at version {version}: the table requires checkpoint \
             protection before version {boundary} and the table protocol at version {version} \
             is not supported for writing: {err}"
        ))
    })
}

/// Creates checkpoint at current table version
///
/// The checkpoint is written inside its own operation scope, so on an isolating backend such as
/// LakeFS it lands on a transaction branch that is merged when the checkpoint is complete.
pub async fn create_checkpoint(table: &DeltaTable) -> DeltaResult<()> {
    let version = table.snapshot()?.version();
    with_operation(&table.log_store(), |log_store| async move {
        create_checkpoint_for(version, log_store.as_ref()).await
    })
    .await
}

/// Delete expires log files before given version from table. The table log retention is based on
/// the `logRetentionDuration` property of the Delta Table, 30 days by default.
///
/// The cleanup runs inside its own operation scope, see [`create_checkpoint`].
pub async fn cleanup_metadata(table: &DeltaTable) -> DeltaResult<usize> {
    let snapshot = table.snapshot()?;
    let version = snapshot.version();
    let log_retention_timestamp = Utc::now().timestamp_millis()
        - snapshot.table_config().log_retention_duration().as_millis() as i64;
    with_operation(&table.log_store(), |log_store| async move {
        cleanup_expired_logs_for(version, log_store.as_ref(), log_retention_timestamp).await
    })
    .await
}

/// Loads table from given table [Url] at given `version` and creates checkpoint for it.
/// The `cleanup` param decides whether to run metadata cleanup of obsolete logs.
/// If it's empty then the table's `enableExpiredLogCleanup` is used.
pub async fn create_checkpoint_from_table_url_and_cleanup(
    table_url: Url,
    version: Version,
    cleanup: Option<bool>,
) -> DeltaResult<()> {
    let table = open_table_with_version(table_url, version).await?;
    let snapshot = table.snapshot()?;

    let catalog_managed = table.log_store().is_catalog_managed();
    if catalog_managed && cleanup == Some(true) {
        return Err(catalog_managed_maintenance_error("metadata cleanup"));
    }
    let enable_expired_log_cleanup =
        cleanup.unwrap_or_else(|| snapshot.table_config().enable_expired_log_cleanup());
    let cleanup_logs = snapshot.version() > 0 && enable_expired_log_cleanup && !catalog_managed;
    let log_retention_timestamp = Utc::now().timestamp_millis()
        - snapshot.table_config().log_retention_duration().as_millis() as i64;

    with_operation(&table.log_store(), |log_store| async move {
        create_checkpoint_for(version, log_store.as_ref()).await?;
        if cleanup_logs {
            let deleted_log_num =
                cleanup_expired_logs_for(version, log_store.as_ref(), log_retention_timestamp)
                    .await?;
            debug!("Deleted {deleted_log_num:?} log files.");
        }
        Ok(())
    })
    .await
}

pub(crate) fn catalog_managed_maintenance_error(operation: &str) -> DeltaTableError {
    DeltaTableError::Generic(format!(
        "{operation} is not allowed on a catalog-managed table: the Delta protocol prohibits \
         maintenance operations unless the managing catalog explicitly permits the client to \
         run them"
    ))
}

/// Delete expired Delta log files up to a safe checkpoint boundary.
///
/// This routine removes JSON commit files, in-progress JSON temp files, and
/// checkpoint files under `_delta_log/` that are both:
/// - older than the provided `cutoff_timestamp` (milliseconds since epoch), and
/// - strictly less than the provided `until_version`.
///
/// Safety guarantee:
/// To avoid deleting files that might still be required to reconstruct the
/// table state at or before the requested cutoff, the function first identifies
/// the most recent checkpoint whose version is `<= until_version` and whose file
/// modification time is `<= cutoff_timestamp`. Only files strictly older than
/// this checkpoint (both by version and timestamp) are considered for deletion.
/// If no such checkpoint exists (including when there is no `_last_checkpoint`),
/// the function performs no deletions and returns `Ok(0)`.
///
/// See also: https://github.com/delta-io/delta-rs/issues/3692 for background on
/// why cleanup must align to an existing checkpoint.
///
/// Deletes go through `log_store.object_store()`. Callers on a backend that isolates writes
/// should use [`cleanup_metadata`], which runs the cleanup inside an operation scope.
pub async fn cleanup_expired_logs_for(
    mut keep_version: Version,
    log_store: &dyn LogStore,
    cutoff_timestamp: i64,
) -> DeltaResult<usize> {
    if log_store.is_catalog_managed() {
        return Err(catalog_managed_maintenance_error("metadata cleanup"));
    }
    debug!("called cleanup_expired_logs_for");
    let object_store = log_store.object_store();
    let log_path = log_store.log_path();

    // List all log entries under _delta_log
    let log_entries: Vec<Result<crate::ObjectMeta, _>> =
        object_store.list(Some(log_path)).collect().await;

    debug!("starting keep_version: {:?}", keep_version);
    debug!(
        "starting cutoff_timestamp: {:?}",
        Utc.timestamp_millis_opt(cutoff_timestamp).unwrap()
    );

    // Step 1: Find min_retention_version among DELTA_LOG files with ts >= cutoff_timestamp
    let min_retention_version = log_entries
        .iter()
        .filter_map(|m| m.as_ref().ok())
        .filter_map(|m| {
            let path = m.location.as_ref();
            DELTA_LOG_REGEX
                .captures(path)
                .and_then(|caps| caps.get(1))
                .and_then(|v| v.as_str().parse::<Version>().ok())
                .map(|ver| (ver, m.last_modified.timestamp_millis()))
        })
        .filter(|(_, ts)| *ts >= cutoff_timestamp)
        .map(|(ver, _)| ver)
        .min();

    let min_retention_version = min_retention_version.unwrap_or(keep_version);

    // Step 2: Move keep_version down to the minimum version inside the retention period to make sure
    // every version inside the retention period is kept.
    keep_version = keep_version.min(min_retention_version);

    // Step 3: Find safe checkpoint with checkpoint_version <= keep_version (no ts restriction).
    // Only complete checkpoints qualify: PROTOCOL.md requires readers to ignore multi-part
    // checkpoints with missing parts, so a checkpoint whose parts are not all present cannot
    // reconstruct the table and must not be used as the boundary for deleting commits.
    let mut complete_checkpoint_versions: HashSet<Version> = HashSet::new();
    let mut multi_part_checkpoints: HashMap<(Version, usize), HashSet<usize>> = HashMap::new();
    for meta in log_entries.iter().filter_map(|m| m.as_ref().ok()) {
        let path = meta.location.as_ref();
        if let Some(caps) = MULTI_PART_CHECKPOINT_REGEX.captures(path) {
            let (Some(version), Some(part), Some(num_parts)) = (
                caps.get(1).and_then(|v| v.as_str().parse::<Version>().ok()),
                caps.get(2).and_then(|v| v.as_str().parse::<usize>().ok()),
                caps.get(3).and_then(|v| v.as_str().parse::<usize>().ok()),
            ) else {
                continue;
            };
            if part == 0 || part > num_parts {
                continue;
            }
            multi_part_checkpoints
                .entry((version, num_parts))
                .or_default()
                .insert(part);
        } else if let Some(caps) = CHECKPOINT_REGEX.captures(path) {
            if let Some(version) = caps.get(1).and_then(|v| v.as_str().parse::<Version>().ok()) {
                complete_checkpoint_versions.insert(version);
            }
        }
    }
    for ((version, num_parts), parts) in multi_part_checkpoints {
        if parts.len() == num_parts {
            complete_checkpoint_versions.insert(version);
        }
    }

    let safe_checkpoint_version_opt = complete_checkpoint_versions
        .iter()
        .filter(|ver| **ver <= keep_version)
        .max()
        .copied();

    // Exit if no safe_checkpoint file was found.
    let Some(safe_checkpoint_version) = safe_checkpoint_version_opt else {
        debug!(
            "Not cleaning metadata files, could not find a checkpoint with version <= keep_version ({})",
            keep_version
        );
        return Ok(0);
    };

    debug!("safe_checkpoint_version: {}", safe_checkpoint_version);

    // Step 4: Delete DELTA_LOG files where log_ver < safe_checkpoint_version && ts <= cutoff_timestamp
    let locations = futures::stream::iter(log_entries)
        .filter_map(move |meta: Result<crate::ObjectMeta, _>| async move {
            let meta = match meta {
                Ok(m) => m,
                Err(err) => {
                    error!("Error received while cleaning up expired logs: {err:?}");
                    return None;
                }
            };
            let path_str = meta.location.as_ref();
            let captures = DELTA_LOG_REGEX.captures(path_str)?;
            let ts = meta.last_modified.timestamp_millis();
            let log_ver_str = captures.get(1).unwrap().as_str();
            let Ok(log_ver) = log_ver_str.parse::<Version>() else {
                return None;
            };
            if log_ver < safe_checkpoint_version && ts <= cutoff_timestamp {
                debug!("file to delete: {:?}", meta.location);
                Some(Ok(meta.location))
            } else {
                None
            }
        })
        .boxed();

    let deleted = object_store
        .delete_stream(locations)
        .try_collect::<Vec<_>>()
        .await?;

    debug!("Deleted {} expired logs", deleted.len());
    Ok(deleted.len())
}

/// Parse `_last_checkpoint` JSON bytes into a [`LastCheckpointHint`].
///
/// Invalid JSON is logged as a warning and treated as absent so callers can
/// safely fall back to directory listing. Callers are responsible for their
/// own I/O and can adapt the parsed result to their needs (e.g., extracting
/// only the version field).
pub(crate) fn parse_last_checkpoint_hint(data: &[u8]) -> Option<LastCheckpointHint> {
    serde_json::from_slice(data)
        .inspect_err(|e| tracing::warn!("invalid _last_checkpoint JSON: {e}"))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    use delta_kernel::last_checkpoint_hint::LastCheckpointHint;
    use object_store::{Error as ObjectStoreError, ObjectStore, ObjectStoreExt as _, path::Path};

    use crate::writer::test_utils::get_delta_schema;

    /// Try reading the `_last_checkpoint` file.
    ///
    /// Missing or invalid hints are treated as absent so callers can safely fall
    /// back to directory listing.
    async fn read_last_checkpoint(
        storage: &dyn ObjectStore,
        log_path: &Path,
    ) -> DeltaResult<Option<LastCheckpointHint>> {
        const LAST_CHECKPOINT_FILE_NAME: &str = "_last_checkpoint";
        let file_path = log_path.clone().join(LAST_CHECKPOINT_FILE_NAME);
        let maybe_data = storage.get(&file_path).await;
        let data = match maybe_data {
            Ok(data) => data.bytes().await?,
            Err(ObjectStoreError::NotFound { .. }) => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        Ok(parse_last_checkpoint_hint(&data))
    }

    #[test]
    fn test_parse_last_checkpoint_hint_valid() {
        let json = br#"{"version": 42, "size": 100}"#;
        let hint = parse_last_checkpoint_hint(json).expect("should parse valid JSON");
        assert_eq!(hint.version, 42);
    }

    #[test]
    fn test_parse_last_checkpoint_hint_invalid_json() {
        let data = b"not valid json";
        assert!(parse_last_checkpoint_hint(data).is_none());
    }

    #[test]
    fn test_parse_last_checkpoint_hint_empty() {
        assert!(parse_last_checkpoint_hint(b"").is_none());
    }

    #[test]
    fn test_parse_last_checkpoint_hint_missing_required_fields() {
        // version and size are required by LastCheckpointHint
        let json = br#"{"version": 1}"#;
        assert!(parse_last_checkpoint_hint(json).is_none());
    }

    #[test]
    fn test_parse_last_checkpoint_hint_extra_fields_ignored() {
        let json = br#"{"version": 5, "size": 10, "unknownField": true}"#;
        let hint = parse_last_checkpoint_hint(json).expect("extra fields should be ignored");
        assert_eq!(hint.version, 5);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_checkpoint_for() {
        let table_schema = get_delta_schema();

        let table = DeltaTable::new_in_memory()
            .create()
            .with_columns(table_schema.fields().cloned())
            .with_save_mode(crate::protocol::SaveMode::Ignore)
            .await
            .unwrap();
        assert_eq!(table.version(), Some(0));
        assert_eq!(table.snapshot().unwrap().schema().as_ref(), &table_schema);
        let res = create_checkpoint_for(0, table.log_store.as_ref()).await;
        assert!(res.is_ok());

        // Look at the "files" and verify that the _last_checkpoint has the right version
        let log_path = Path::from("_delta_log");
        let store = table.log_store().object_store();
        let last_checkpoint = read_last_checkpoint(store.as_ref(), &log_path)
            .await
            .expect("Failed to get the _last_checkpoint")
            .expect("Expected checkpoint hint");
        assert_eq!(last_checkpoint.version, 0);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn test_create_checkpoint_warns_on_run_length_encoding_property() {
        #[derive(Clone, Default)]
        struct Logs(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Logs {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let logs = Logs::default();
        let writer = logs.clone();
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_writer(move || writer.clone())
                .finish(),
        );

        let table = DeltaTable::new_in_memory()
            .create()
            .with_columns(get_delta_schema().fields().cloned())
            .with_configuration_property(
                TableProperty::CheckpointUseRunLengthEncoding,
                Some("false"),
            )
            .await
            .unwrap();
        create_checkpoint_for(0, table.log_store.as_ref())
            .await
            .unwrap();

        let logs = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(logs.contains("delta-rs.checkpoint.useRunLengthEncoding is deprecated"));
    }

    #[tokio::test]
    async fn test_create_checkpoint_for_invalid_version() {
        let table_schema = get_delta_schema();

        let table = DeltaTable::new_in_memory()
            .create()
            .with_columns(table_schema.fields().cloned())
            .with_save_mode(crate::protocol::SaveMode::Ignore)
            .await
            .unwrap();
        assert_eq!(table.version(), Some(0));
        assert_eq!(table.snapshot().unwrap().schema().as_ref(), &table_schema);
        match create_checkpoint_for(1, table.log_store.as_ref()).await {
            Ok(_) => {
                /*
                 * If a checkpoint is allowed to be created here, it will use the passed in
                 * version, but _last_checkpoint is generated from the table state will point to a
                 * version 0 checkpoint.
                 * E.g.
                 *
                 * Path { raw: "_delta_log/00000000000000000000.json" }
                 * Path { raw: "_delta_log/00000000000000000001.checkpoint.parquet" }
                 * Path { raw: "_delta_log/_last_checkpoint" }
                 *
                 */
                panic!(
                    "We should not allow creating a checkpoint for a version which doesn't exist!"
                );
            }
            Err(_) => { /* We should expect an error in the "right" case */ }
        }
    }

    #[cfg(feature = "datafusion")]
    mod datafusion_tests {
        use super::*;

        use arrow_array::builder::{Int32Builder, ListBuilder, StructBuilder};
        use arrow_array::{ArrayRef, Int32Array, RecordBatch};
        use arrow_schema::Schema as ArrowSchema;
        use chrono::Duration;
        use std::sync::Arc;

        use crate::ensure_table_uri;
        use crate::kernel::Action;
        use crate::kernel::transaction::{CommitBuilder, TableReference};

        async fn setup_table() -> DeltaTable {
            use arrow_schema::{DataType, Field};
            let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "id",
                DataType::Utf8,
                false,
            )]));

            let data = vec![
                Arc::new(arrow::array::StringArray::from(vec!["A", "B", "C", "D"])) as ArrayRef,
            ];
            let batches = vec![RecordBatch::try_new(schema.clone(), data).unwrap()];

            let table = DeltaTable::new_in_memory()
                .write(batches.clone())
                .await
                .unwrap();

            table
                .write(batches)
                .with_save_mode(crate::protocol::SaveMode::Overwrite)
                .await
                .unwrap()
        }
        /// This test validates that a checkpoint can be written and re-read with the minimum viable
        /// Metadata. There was a bug which didn't handle the optionality of createdTime.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn test_create_checkpoint_with_metadata() {
            use crate::kernel::new_metadata;

            let table_schema = get_delta_schema();

            let mut table = DeltaTable::new_in_memory()
                .create()
                .with_columns(table_schema.fields().cloned())
                .with_save_mode(crate::protocol::SaveMode::Ignore)
                .await
                .unwrap();
            assert_eq!(table.version(), Some(0));
            assert_eq!(table.snapshot().unwrap().schema().as_ref(), &table_schema);

            let part_cols: Vec<String> = vec![];
            let metadata =
                new_metadata(&table_schema, part_cols, std::iter::empty::<(&str, &str)>()).unwrap();
            let actions = vec![Action::Metadata(metadata)];

            let epoch_id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("Time went backwards")
                .as_millis() as i64;

            let operation = crate::protocol::DeltaOperation::StreamingUpdate {
                output_mode: crate::protocol::OutputMode::Append,
                query_id: "test".into(),
                epoch_id,
            };
            let finalized_commit = CommitBuilder::default()
                .with_actions(actions)
                .build(
                    table.state.as_ref().map(|f| f as &dyn TableReference),
                    table.log_store(),
                    operation,
                )
                .await
                .unwrap();

            assert_eq!(
                1,
                finalized_commit.version(),
                "Expected the commit to create table version 1"
            );
            assert_eq!(
                0, finalized_commit.metrics.num_retries,
                "Expected no retries"
            );
            assert_eq!(
                0, finalized_commit.metrics.num_log_files_cleaned_up,
                "Expected no log files cleaned up"
            );
            assert!(
                !finalized_commit.metrics.new_checkpoint_created,
                "Expected checkpoint created."
            );
            table.load().await.expect("Failed to reload table");
            assert_eq!(
                table.version(),
                Some(1),
                "The loaded version of the table is not up to date"
            );

            let res =
                create_checkpoint_for(table.version().unwrap() as u64, table.log_store.as_ref())
                    .await;
            assert!(res.is_ok());

            // Look at the "files" and verify that the _last_checkpoint has the right version
            let log_path = Path::from("_delta_log");
            let store = table.log_store().object_store();
            let last_checkpoint = read_last_checkpoint(store.as_ref(), &log_path)
                .await
                .expect("Failed to get the _last_checkpoint")
                .expect("Expected checkpoint hint");
            assert_eq!(last_checkpoint.version, 1);

            // If the regression exists, this will fail
            table.load().await.expect("Failed to reload the table, this likely means that the optional createdTime was not actually optional");
            assert_eq!(
                Some(1),
                table.version(),
                "The reloaded table doesn't have the right version"
            );
        }

        #[tokio::test]
        async fn test_cleanup_no_checkpoints() {
            // Test that metadata clean up does not corrupt the table when no checkpoints exist
            let table = setup_table().await;

            let log_retention_timestamp = (Utc::now().timestamp_millis()
                + Duration::days(31).num_milliseconds())
                - table
                    .snapshot()
                    .unwrap()
                    .table_config()
                    .log_retention_duration()
                    .as_millis() as i64;
            let count = cleanup_expired_logs_for(
                table.version().unwrap(),
                table.log_store().as_ref(),
                log_retention_timestamp,
            )
            .await
            .unwrap();
            assert_eq!(count, 0);
            println!("{count:?}");

            let path = Path::from("_delta_log/00000000000000000000.json");
            let res = table.log_store().object_store().get(&path).await;
            assert!(res.is_ok());
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn test_cleanup_with_checkpoints() {
            let table = setup_table().await;
            create_checkpoint(&table).await.unwrap();

            let log_retention_timestamp = (Utc::now().timestamp_millis()
                + Duration::days(32).num_milliseconds())
                - table
                    .snapshot()
                    .unwrap()
                    .table_config()
                    .log_retention_duration()
                    .as_millis() as i64;
            let count = cleanup_expired_logs_for(
                table.version().unwrap(),
                table.log_store().as_ref(),
                log_retention_timestamp,
            )
            .await
            .unwrap();
            assert_eq!(count, 1);

            let log_store = table.log_store();

            let path = log_store
                .log_path()
                .clone()
                .join("00000000000000000000.json");
            let res = table.log_store().object_store().get(&path).await;
            assert!(res.is_err());

            let path = log_store
                .log_path()
                .clone()
                .join("00000000000000000001.checkpoint.parquet");
            let res = table.log_store().object_store().get(&path).await;
            assert!(res.is_ok());

            let path = log_store
                .log_path()
                .clone()
                .join("00000000000000000001.json");
            let res = table.log_store().object_store().get(&path).await;
            assert!(res.is_ok());
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn test_struct_with_single_list_field() {
            // you need another column otherwise the entire stats struct is empty
            // which also fails parquet write during checkpoint
            let other_column_array: ArrayRef = Arc::new(Int32Array::from(vec![1]));

            let mut list_item_builder = Int32Builder::new();
            list_item_builder.append_value(1);

            let mut list_in_struct_builder = ListBuilder::new(list_item_builder);
            list_in_struct_builder.append(true);

            let mut struct_builder = StructBuilder::new(
                vec![arrow_schema::Field::new(
                    "list_in_struct",
                    arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                        "item",
                        arrow_schema::DataType::Int32,
                        true,
                    ))),
                    true,
                )],
                vec![Box::new(list_in_struct_builder)],
            );
            struct_builder.append(true);

            let struct_with_list_array: ArrayRef = Arc::new(struct_builder.finish());
            let batch = RecordBatch::try_from_iter(vec![
                ("other_column", other_column_array),
                ("struct_with_list", struct_with_list_array),
            ])
            .unwrap();
            let table = DeltaTable::new_in_memory()
                .write(vec![batch])
                .await
                .unwrap();

            create_checkpoint(&table).await.unwrap();
        }

        #[ignore = "This test is only useful if the batch size has been made small"]
        #[tokio::test]
        async fn test_checkpoint_large_table() -> DeltaResult<()> {
            use crate::writer::test_utils::get_arrow_schema;

            let table_schema = get_delta_schema();
            let temp_dir = tempfile::tempdir()?;
            let table_path = temp_dir.path().to_str().unwrap();
            let table_uri = ensure_table_uri(table_path).unwrap();
            let mut table = DeltaTable::try_from_url(table_uri)
                .await?
                .create()
                .with_columns(table_schema.fields().cloned())
                .await
                .unwrap();
            assert_eq!(table.version(), Some(0));
            let count = 20;

            for _ in 0..count {
                table.load().await?;
                let batch = RecordBatch::try_new(
                    Arc::clone(&get_arrow_schema(&None)),
                    vec![
                        Arc::new(arrow::array::StringArray::from(vec!["A", "B", "C", "C"])),
                        Arc::new(arrow::array::Int32Array::from(vec![0, 20, 10, 100])),
                        Arc::new(arrow::array::StringArray::from(vec![
                            "2021-02-02",
                            "2021-02-03",
                            "2021-02-02",
                            "2021-02-04",
                        ])),
                    ],
                )
                .unwrap();
                let _ = table.clone().write(vec![batch]).await?;
            }

            table.load().await?;
            assert_eq!(
                table.version().unwrap(),
                count,
                "Expected {count} transactions"
            );
            let pre_checkpoint_actions: Vec<_> = table
                .snapshot()?
                .snapshot()
                .file_views(&table.log_store, None)
                .try_collect()
                .await?;

            let before = table.version();
            let res = create_checkpoint(&table).await;
            assert!(res.is_ok(), "Failed to create the checkpoint! {res:#?}");

            let table = crate::open_table(
                Url::from_directory_path(std::path::Path::new(table_path)).unwrap(),
            )
            .await?;
            assert_eq!(
                before,
                table.version(),
                "Why on earth did a checkpoint creata version?"
            );

            let post_checkpoint_actions: Vec<_> = table
                .snapshot()?
                .snapshot()
                .file_views(&table.log_store, None)
                .try_collect()
                .await?;

            assert_eq!(
                pre_checkpoint_actions.len(),
                post_checkpoint_actions.len(),
                "The number of actions read from the table after checkpointing is wrong!"
            );
            Ok(())
        }

        /// <https://github.com/delta-io/delta-rs/issues/3030>
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn test_create_checkpoint_overwrite() -> DeltaResult<()> {
            use crate::protocol::SaveMode;
            use crate::writer::test_utils::datafusion::get_data_sorted;
            use crate::writer::test_utils::get_arrow_schema;
            use datafusion::assert_batches_sorted_eq;

            let tmp_dir = tempfile::tempdir().unwrap();
            let tmp_path = std::fs::canonicalize(tmp_dir.path()).unwrap();

            let batch = RecordBatch::try_new(
                Arc::clone(&get_arrow_schema(&None)),
                vec![
                    Arc::new(arrow::array::StringArray::from(vec!["C"])),
                    Arc::new(arrow::array::Int32Array::from(vec![30])),
                    Arc::new(arrow::array::StringArray::from(vec!["2021-02-03"])),
                ],
            )
            .unwrap();

            let table_uri = Url::from_directory_path(&tmp_path).unwrap();
            let mut table = DeltaTable::try_from_url(table_uri)
                .await?
                .write(vec![batch])
                .await?;
            table.load().await?;
            assert_eq!(table.version(), Some(0));

            create_checkpoint(&table).await?;

            let batch = RecordBatch::try_new(
                Arc::clone(&get_arrow_schema(&None)),
                vec![
                    Arc::new(arrow::array::StringArray::from(vec!["A"])),
                    Arc::new(arrow::array::Int32Array::from(vec![0])),
                    Arc::new(arrow::array::StringArray::from(vec!["2021-02-02"])),
                ],
            )
            .unwrap();

            let table_uri = Url::from_directory_path(&tmp_path).unwrap();
            let table = DeltaTable::try_from_url(table_uri)
                .await?
                .write(vec![batch])
                .with_save_mode(SaveMode::Overwrite)
                .await?;
            assert_eq!(table.version(), Some(1));

            let expected = [
                "+----+-------+------------+",
                "| id | value | modified   |",
                "+----+-------+------------+",
                "| A  | 0     | 2021-02-02 |",
                "+----+-------+------------+",
            ];
            let actual = get_data_sorted(&table, "id,value,modified").await;
            assert_batches_sorted_eq!(&expected, &actual);
            Ok(())
        }
    }

    mod cleanup_expired_logs_for {
        use std::collections::HashMap;
        use std::ops::Range;
        use std::sync::Arc;

        use bytes::Bytes;
        use futures::StreamExt;
        use futures::stream::BoxStream;
        use object_store::memory::InMemory;
        use object_store::{
            CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
            ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
            path::Path,
        };

        use super::*;

        use crate::logstore::{ObjectStoreRef, StorageConfig, logstore_with};

        #[derive(Debug)]
        struct MockObjectStoreWithMeta {
            inner: ObjectStoreRef,
            meta_overrides: HashMap<Path, ObjectMeta>,
        }

        impl MockObjectStoreWithMeta {
            fn with_meta_map(inner: ObjectStoreRef, meta_map: HashMap<Path, ObjectMeta>) -> Self {
                Self {
                    inner,
                    meta_overrides: meta_map,
                }
            }
        }

        impl std::fmt::Display for MockObjectStoreWithMeta {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.inner.fmt(f)
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for MockObjectStoreWithMeta {
            async fn put_opts(
                &self,
                location: &Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: PutMultipartOptions,
            ) -> object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: GetOptions,
            ) -> object_store::Result<GetResult> {
                self.inner.get_opts(location, options).await
            }

            async fn get_ranges(
                &self,
                location: &Path,
                ranges: &[Range<u64>],
            ) -> object_store::Result<Vec<Bytes>> {
                self.inner.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: BoxStream<'static, object_store::Result<Path>>,
            ) -> BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
                let overrides = self.meta_overrides.clone();
                self.inner
                    .list(prefix)
                    .map(move |result| {
                        result.map(|meta| overrides.get(&meta.location).cloned().unwrap_or(meta))
                    })
                    .boxed()
            }

            fn list_with_offset(
                &self,
                prefix: Option<&Path>,
                offset: &Path,
            ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
                self.inner.list_with_offset(prefix, offset)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &Path,
                to: &Path,
                options: RenameOptions,
            ) -> object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        #[tokio::test]
        async fn test_cleanup_expired_logs_for_when_cutoff_overrides_keep_version()
        -> DeltaResult<()> {
            let _ = pretty_env_logger::try_init();

            // setup
            let url = Url::parse("memory:///").unwrap();

            // Create some objects with dummy data
            let base_store: ObjectStoreRef = Arc::new(InMemory::new());
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000000.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000001.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000003.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000004.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                    vec![].into(),
                )
                .await?;

            // Create some object meta for dummy data
            let mut meta_map = HashMap::new();
            meta_map.insert(
                Path::from("_delta_log/00000000000000000000.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000000.json"),
                    last_modified: Utc.timestamp_millis_opt(100).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000001.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000001.json"),
                    last_modified: Utc.timestamp_millis_opt(101).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                    last_modified: Utc.timestamp_millis_opt(102).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000003.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000003.json"),
                    last_modified: Utc.timestamp_millis_opt(103).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000004.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000004.json"),
                    last_modified: Utc.timestamp_millis_opt(104).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                    last_modified: Utc.timestamp_millis_opt(105).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );

            let mock_store = Arc::new(MockObjectStoreWithMeta::with_meta_map(
                base_store.clone(),
                meta_map,
            ));
            let log_store =
                logstore_with(mock_store as ObjectStoreRef, &url, StorageConfig::default())?;

            // keep_version 4 is capped by min_retention_version 3 (oldest log with mtime >= cutoff 103).
            // Safe checkpoint is v2, so commits before that checkpoint with mtime <= cutoff are removed.
            let result = cleanup_expired_logs_for(4, &log_store, 103).await?;

            // validate that files were deleted
            assert_eq!(result, 2);

            // validate expected files were deleted
            for path in [
                "_delta_log/00000000000000000000.json",
                "_delta_log/00000000000000000001.json",
            ] {
                let res = base_store.head(&Path::from(path)).await;
                assert!(res.is_err(), "{}", path);
            }

            // validate expected files are present
            for path in [
                "_delta_log/00000000000000000002.checkpoint.parquet",
                "_delta_log/00000000000000000003.json",
                "_delta_log/00000000000000000004.json",
                "_delta_log/00000000000000000005.checkpoint.parquet",
            ] {
                let res = base_store.head(&Path::from(path)).await;
                assert!(res.is_ok(), "{}", path);
            }

            Ok(())
        }

        #[tokio::test]
        async fn test_cleanup_expired_logs_for_when_cutoff_does_not_override_keep_version()
        -> DeltaResult<()> {
            let _ = pretty_env_logger::try_init();

            // setup
            let url = Url::parse("memory:///").unwrap();

            // Create some objects with dummy data
            let base_store: ObjectStoreRef = Arc::new(InMemory::new());
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000000.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000001.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000003.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000004.json"),
                    vec![].into(),
                )
                .await?;
            base_store
                .put(
                    &Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                    vec![].into(),
                )
                .await?;

            // Create some object meta for dummy data
            let mut meta_map = HashMap::new();
            meta_map.insert(
                Path::from("_delta_log/00000000000000000000.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000000.json"),
                    last_modified: Utc.timestamp_millis_opt(100).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000001.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000001.json"),
                    last_modified: Utc.timestamp_millis_opt(101).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000002.checkpoint.parquet"),
                    last_modified: Utc.timestamp_millis_opt(102).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000003.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000003.json"),
                    last_modified: Utc.timestamp_millis_opt(103).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000004.json"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000004.json"),
                    last_modified: Utc.timestamp_millis_opt(104).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );
            meta_map.insert(
                Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                ObjectMeta {
                    location: Path::from("_delta_log/00000000000000000005.checkpoint.parquet"),
                    last_modified: Utc.timestamp_millis_opt(105).unwrap(),
                    size: 0,
                    e_tag: None,
                    version: None,
                },
            );

            let mock_store = Arc::new(MockObjectStoreWithMeta::with_meta_map(
                base_store.clone(),
                meta_map,
            ));
            let log_store =
                logstore_with(mock_store as ObjectStoreRef, &url, StorageConfig::default())?;

            // No log has mtime >= cutoff 106, so keep_version stays 5. Safe checkpoint is v5;
            // everything strictly before version 5 with mtime <= cutoff is eligible for deletion.
            let result = cleanup_expired_logs_for(5, &log_store, 106).await?;

            // validate that files were deleted
            assert_eq!(result, 5);

            // validate expected files were deleted
            for path in [
                "_delta_log/00000000000000000000.json",
                "_delta_log/00000000000000000001.json",
                "_delta_log/00000000000000000002.checkpoint.parquet",
                "_delta_log/00000000000000000003.json",
                "_delta_log/00000000000000000004.json",
            ] {
                let res = base_store.head(&Path::from(path)).await;
                assert!(res.is_err(), "{}", path);
            }

            // validate expected files are present
            for path in ["_delta_log/00000000000000000005.checkpoint.parquet"] {
                let res = base_store.head(&Path::from(path)).await;
                assert!(res.is_ok(), "{}", path);
            }

            Ok(())
        }
    }
}

#[cfg(test)]
mod table_rule_tests {
    use serde_json::json;

    use super::*;
    use crate::test_utils::catalog_managed::{metadata_action, open, write_commits};

    fn commit_info() -> serde_json::Value {
        json!({"commitInfo": {"timestamp": 0, "operation": "WRITE"}})
    }

    fn write_table(dir: &std::path::Path) {
        let protocol = json!({"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}});
        write_commits(
            dir,
            &[
                vec![commit_info(), protocol, metadata_action(json!({}))],
                vec![commit_info()],
            ],
        );
    }

    #[tokio::test]
    async fn metadata_cleanup_is_refused_on_catalog_managed_tables() {
        let dir = tempfile::tempdir().unwrap();
        write_table(dir.path());
        let (table, _) = open(dir.path(), true).await;
        let err = cleanup_metadata(&table).await.unwrap_err();
        assert!(err.to_string().contains("catalog-managed"), "{err}");
        assert!(
            dir.path()
                .join("_delta_log/00000000000000000000.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn checkpoint_publishes_through_the_requested_version_first() {
        use std::sync::atomic::Ordering;

        let dir = tempfile::tempdir().unwrap();
        write_table(dir.path());
        let (table, store) = open(dir.path(), true).await;
        let store = store.unwrap();
        assert_eq!(store.published_up_to.load(Ordering::SeqCst), -1);

        create_checkpoint(&table).await.unwrap();
        assert_eq!(store.published_up_to.load(Ordering::SeqCst), 1);
    }

    #[cfg(feature = "datafusion")]
    #[tokio::test]
    async fn vacuum_and_optimize_are_refused_on_catalog_managed_tables() {
        use crate::operations::vacuum::VacuumMode;

        let dir = tempfile::tempdir().unwrap();
        write_table(dir.path());
        std::fs::write(dir.path().join("stray.parquet"), b"x").unwrap();
        let (table, _) = open(dir.path(), true).await;

        let (_, metrics) = table
            .clone()
            .vacuum()
            .with_mode(VacuumMode::Full)
            .with_retention_period(chrono::Duration::zero())
            .with_enforce_retention_duration(false)
            .with_dry_run(true)
            .await
            .unwrap();
        assert_eq!(metrics.files_deleted.len(), 1);

        let err = table
            .clone()
            .vacuum()
            .with_mode(VacuumMode::Full)
            .with_retention_period(chrono::Duration::zero())
            .with_enforce_retention_duration(false)
            .with_dry_run(false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("VACUUM"), "{err}");
        assert!(dir.path().join("stray.parquet").exists());

        let err = table.optimize().await.unwrap_err();
        assert!(err.to_string().contains("OPTIMIZE"), "{err}");
    }
}

#[cfg(test)]
mod checkpoint_protection_tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::test_utils::catalog_managed::{metadata_action, write_commits};

    fn commit_info() -> Value {
        json!({"commitInfo": {"timestamp": 0, "operation": "WRITE"}})
    }

    fn protocol(writer_features: &[&str]) -> Value {
        json!({"protocol": {
            "minReaderVersion": 1,
            "minWriterVersion": 7,
            "writerFeatures": writer_features,
        }})
    }

    /// Writes a four-version table. v0 has the protocol `v0_protocol`, v2 replaces it with
    /// `v2_protocol` and sets `v2_configuration`, v1 and v3 are empty commits.
    fn write_table(
        dir: &std::path::Path,
        v0_protocol: Value,
        v2_protocol: Value,
        v2_configuration: Value,
    ) -> Url {
        let metadata = metadata_action(json!({}));
        let mut v2_metadata = metadata.clone();
        v2_metadata["metaData"]["configuration"] = v2_configuration;
        write_commits(
            dir,
            &[
                vec![commit_info(), v0_protocol, metadata],
                vec![commit_info()],
                vec![commit_info(), v2_protocol, v2_metadata],
                vec![commit_info()],
            ],
        );
        Url::from_directory_path(dir).unwrap()
    }

    /// v0 carries `rowTracking`, which delta-rs cannot write. v2 drops it and adds
    /// `checkpointProtection` with the boundary at v2, as `DROP FEATURE` does.
    fn write_protected_table(dir: &std::path::Path) -> Url {
        write_table(
            dir,
            protocol(&["rowTracking", "domainMetadata"]),
            protocol(&["domainMetadata", "checkpointProtection"]),
            json!({"delta.requireCheckpointProtectionBeforeVersion": "2"}),
        )
    }

    fn checkpoint_exists(dir: &std::path::Path, version: Version) -> bool {
        dir.join(format!("_delta_log/{version:020}.checkpoint.parquet"))
            .exists()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn checkpoint_before_protection_boundary_requires_writer_support() {
        let dir = tempfile::tempdir().unwrap();
        let url = write_protected_table(dir.path());

        for version in [0, 1] {
            let table = open_table_with_version(url.clone(), version).await.unwrap();
            let err = create_checkpoint(&table).await.unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("checkpoint at version {version}"))
                    && msg.contains("RowTracking"),
                "{msg}"
            );
            let err =
                create_checkpoint_from_table_url_and_cleanup(url.clone(), version, Some(false))
                    .await
                    .unwrap_err();
            assert!(err.to_string().contains("checkpoint protection"), "{err}");
            assert!(!checkpoint_exists(dir.path(), version));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn checkpoint_at_or_after_protection_boundary_is_allowed() {
        let dir = tempfile::tempdir().unwrap();
        let url = write_protected_table(dir.path());

        let table = open_table_with_version(url.clone(), 2).await.unwrap();
        create_checkpoint(&table).await.unwrap();
        assert!(checkpoint_exists(dir.path(), 2));

        let table = crate::open_table(url).await.unwrap();
        create_checkpoint(&table).await.unwrap();
        assert!(checkpoint_exists(dir.path(), 3));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn old_checkpoints_are_allowed_without_protection_or_with_a_supported_protocol() {
        // Without checkpointProtection, checkpointing an old version is unchanged.
        let dir = tempfile::tempdir().unwrap();
        let url = write_table(
            dir.path(),
            protocol(&["rowTracking", "domainMetadata"]),
            protocol(&["domainMetadata"]),
            json!({}),
        );
        let table = open_table_with_version(url, 0).await.unwrap();
        create_checkpoint(&table).await.unwrap();
        assert!(checkpoint_exists(dir.path(), 0));

        // With checkpointProtection, a protocol delta-rs can write may be checkpointed.
        let dir = tempfile::tempdir().unwrap();
        let url = write_table(
            dir.path(),
            protocol(&["domainMetadata"]),
            protocol(&["domainMetadata", "checkpointProtection"]),
            json!({"delta.requireCheckpointProtectionBeforeVersion": "2"}),
        );
        create_checkpoint_from_table_url_and_cleanup(url, 0, Some(false))
            .await
            .unwrap();
        assert!(checkpoint_exists(dir.path(), 0));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unparsable_protection_boundary_protects_every_version() {
        let dir = tempfile::tempdir().unwrap();
        let url = write_table(
            dir.path(),
            protocol(&["rowTracking", "domainMetadata"]),
            protocol(&["domainMetadata", "checkpointProtection"]),
            json!({"delta.requireCheckpointProtectionBeforeVersion": "not-a-version"}),
        );
        let err = create_checkpoint_from_table_url_and_cleanup(url, 0, Some(false))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("before version not-a-version"),
            "{err}"
        );
        assert!(!checkpoint_exists(dir.path(), 0));
    }
}
