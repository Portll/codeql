use crate::environment;
use crate::logger::{debug, info, log, warning};
use crate::project_definitions::SourceFile;
use crate::telemetry::{Severity, Telemetry, TelemetryMessage};
use crate::timing::ExecuteAccumulateTime;
use rayon::prelude::*;
use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt::{Display, Formatter};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

fn osstring_to_lossy_string(o: &OsString) -> String {
    if let Some(s) = o.to_str() {
        s.to_string()
    } else {
        format!("Lossy: {}", o.to_string_lossy())
    }
}

fn pretty_osstrings<S>(os: &Vec<OsString>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let mut seq = serializer.serialize_seq(Some(os.len()))?;
    for o in os {
        seq.serialize_element(&osstring_to_lossy_string(o))?;
    }
    seq.end()
}

/// One way to extract a file.
#[derive(Debug, Clone)]
pub struct ExtractionAttempt {
    pub arguments: Vec<OsString>,
    /// The CPU time limit that `arguments` sets.
    pub time_limit: Duration,
}

/// The attempts to make at a file, for as long as the extractor reaches its time limit.
#[derive(Debug, Clone)]
struct ExtractionAttempts {
    /// Tried in order while the frontend is what takes too long.
    limited: Vec<ExtractionAttempt>,
    /// Arguments without a time limit, for a file that the frontend had already finished with.
    unlimited: Vec<OsString>,
}

#[derive(Debug, Serialize, Clone)]
pub struct ExtractionCommand {
    /// What to run, or what to run first when there are several attempts.
    #[serde(serialize_with = "pretty_osstrings")]
    arguments: Vec<OsString>,
    #[serde(skip)]
    attempts: Option<ExtractionAttempts>,
    #[serde(skip)]
    source_file: SourceFile,
}

impl ExtractionCommand {
    pub fn new(arguments: Vec<OsString>, source_file: &SourceFile) -> Self {
        ExtractionCommand {
            arguments,
            attempts: None,
            source_file: source_file.clone(),
        }
    }

    /// Creates a command that makes the `limited` attempts in order until one stays within its time
    /// limit.
    ///
    /// An attempt that runs out of time while it writes its results is followed by one with the
    /// `unlimited` arguments instead: the frontend is done by then, so the file is known to finish.
    ///
    /// Panics if `limited` is empty.
    pub fn with_attempts(
        limited: Vec<ExtractionAttempt>,
        unlimited: Vec<OsString>,
        source_file: &SourceFile,
    ) -> Self {
        ExtractionCommand {
            arguments: limited[0].arguments.clone(),
            attempts: Some(ExtractionAttempts { limited, unlimited }),
            source_file: source_file.clone(),
        }
    }
}

#[derive(Debug, Hash, Eq, PartialEq, Clone)]
enum ExtractorExitStatus {
    ReturnCode(i32),          // Extractor returned exit code
    Signalled,                // The subcommand was terminated by a signal
    RustCommandError(String), // The subcommand failed to execute
}

impl ExtractorExitStatus {
    fn from(subcommand_result: &io::Result<ExitStatus>) -> Self {
        match subcommand_result {
            Ok(status) => {
                match status.code() {
                    Some(exit_code) => Self::ReturnCode(exit_code),
                    None => Self::Signalled, // Process terminated by signal
                }
            }
            Err(err) => Self::RustCommandError(err.to_string()),
        }
    }

    fn is_success(&self) -> bool {
        matches!(self, ExtractorExitStatus::ReturnCode(0))
    }

    fn is_partial(&self) -> bool {
        matches!(self, ExtractorExitStatus::ReturnCode(3))
    }

    /// Whether the frontend abandoned the file at `time_limit`. It uses the same exit code for other
    /// catastrophic errors, which happen sooner.
    fn is_timeout(&self, time_limit: Duration, elapsed: Duration) -> bool {
        // The frontend counts CPU time and can stop a few hundredths of a second early.
        const TOLERANCE: Duration = Duration::from_secs(1);
        matches!(self, ExtractorExitStatus::ReturnCode(4)) && elapsed + TOLERANCE >= time_limit
    }

    fn is_failure(&self) -> bool {
        match self {
            ExtractorExitStatus::ReturnCode(0 | 3) => false,
            ExtractorExitStatus::Signalled
            | ExtractorExitStatus::RustCommandError(_)
            | ExtractorExitStatus::ReturnCode(_) => true,
        }
    }
}

impl Display for ExtractorExitStatus {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            ExtractorExitStatus::ReturnCode(code) => write!(f, "ExitCode: {code}"),
            ExtractorExitStatus::Signalled => write!(f, "Signalled"),
            ExtractorExitStatus::RustCommandError(msg) => write!(f, "RustCommandError: {msg}"),
        }
    }
}

#[derive(Debug)]
struct ExtractionResult {
    command: ExtractionCommand,
    duration: Duration,
    extractor_exit_status: ExtractorExitStatus,
}

struct ExtractionStats<'a> {
    extraction_count: usize,
    status_counts: HashMap<ExtractorExitStatus, u32>,
    success_count: u32,
    partial_count: u32,
    failure_count: u32,
    cpu_time: Duration,
    total_time: Duration,
    slowest_command: Option<&'a ExtractionResult>,
    extraction_errors: Vec<&'a ExtractionResult>,
}

impl<'a> ExtractionStats<'a> {
    fn from(
        extraction_results: &'a [ExtractionResult],
        total_time: Duration,
    ) -> ExtractionStats<'a> {
        let mut cpu_time = Duration::default();
        let mut status_counts: HashMap<ExtractorExitStatus, u32> = HashMap::new();
        let mut slowest_command: Option<&ExtractionResult> = None;
        let mut extraction_errors: Vec<&ExtractionResult> = Vec::new();
        let mut success_count: u32 = 0;
        let mut partial_count: u32 = 0;
        let mut failure_count: u32 = 0;

        for extraction_result in extraction_results {
            cpu_time += extraction_result.duration;

            let exit_code = extraction_result.extractor_exit_status.clone();

            if exit_code.is_success() {
                success_count += 1;
            } else if exit_code.is_partial() {
                partial_count += 1;
            } else if exit_code.is_failure() {
                failure_count += 1;
            }

            // If the command failed (i.e., not success or partial), record it
            if extraction_result.extractor_exit_status.is_failure() {
                extraction_errors.push(extraction_result);
            }

            *status_counts.entry(exit_code).or_insert(0) += 1;

            slowest_command = match slowest_command {
                Some(current_slowest) => {
                    if extraction_result.duration > current_slowest.duration {
                        Some(extraction_result)
                    } else {
                        Some(current_slowest)
                    }
                }
                None => Some(extraction_result),
            };
        }

        ExtractionStats {
            extraction_count: extraction_results.len(),
            status_counts,
            success_count,
            partial_count,
            failure_count,
            cpu_time,
            total_time,
            slowest_command,
            extraction_errors,
        }
    }

    fn log(&self) {
        info!(
            "Ran {} commands [s={},p={},f={}]",
            self.extraction_count, self.success_count, self.partial_count, self.failure_count
        );
    }

    fn debug(&self) {
        debug!("Result breakdown:");
        let mut lines: Vec<String> = self
            .status_counts
            .iter()
            .map(|(k, v)| format!("  {k}: {v}"))
            .collect();
        lines.sort();
        for line in lines {
            debug!("{line}");
        }
    }

    fn get_telemetry_value(&self) -> Value {
        let all_count_values = self
            .status_counts
            .iter()
            .map(|(code, count)| (code.to_string(), Value::from(*count)))
            .collect::<serde_json::Map<_, _>>();

        let mut telemetry_body = serde_json::json!({"extraction_status": {
                                                "#total": self.extraction_count,
                                                "#success": self.success_count,
                                                "#partial": self.partial_count,
                                                "#errors": self.failure_count,
                                                "all_counts": all_count_values,
                                                },
                          "extraction_cpu_time_seconds": self.cpu_time.as_secs_f32(),
                          "total_extraction_time_seconds": self.total_time.as_secs_f32()
        });

        if let Some(slowest_command) = self.slowest_command {
            telemetry_body["slowest_extraction_time_seconds"] =
                Value::from(slowest_command.duration.as_secs_f32());
            telemetry_body["slowest_extraction_args"] = Value::Array(
                slowest_command
                    .command
                    .arguments
                    .iter()
                    .map(|arg| Value::String(osstring_to_lossy_string(arg)))
                    .collect(),
            );
        }

        if !self.extraction_errors.is_empty() {
            let error_body = self.extraction_errors
                .iter()
                .map(|extraction_error| {
                    serde_json::json!({
                    "error_time_seconds": extraction_error.duration.as_secs_f32(),
                    "error_args": extraction_error.command.arguments.iter().map(osstring_to_lossy_string).collect::<Vec<_>>(),
                    "failure_reason": extraction_error.extractor_exit_status.to_string(),
                })
                })
                .collect::<Vec<_>>();

            telemetry_body["extraction_errors"] = Value::Array(error_body);
        }

        telemetry_body
    }
}

/// Directories that all extractor processes share.
struct SharedDirs {
    scratch: Option<PathBuf>,
    trap: Option<PathBuf>,
}

/// Runs the extractor once. `scratch_dir` replaces the directory it shares with other extractions.
fn run_extractor(
    extractor: &Path,
    project_dir: &Path,
    arguments: &[OsString],
    scratch_dir: Option<&Path>,
) -> io::Result<ExitStatus> {
    let mut extraction = Command::new(extractor);
    if let Some(scratch_dir) = scratch_dir {
        extraction.env(environment::CODEQL_EXTRACTOR_CPP_SCRATCH_DIR, scratch_dir);
    }
    extraction
        .args(arguments)
        .current_dir(project_dir)
        .env("SEMMLE_CPP_MISSING_INCLUDES_NOT_FATAL", "1")
        .env("CODEQL_EXTRACTOR_CPP_RECURSIVE_INCLUDES_NOT_FATAL", "1")
        /*
        In BMN we know the compiler really is a compiler (or at
        least, if it's not then analysis isn't going to work
        anyway), so we don't need mimicry to timeout to guard
        against it being a binary that won't terminate.
        Hence we scale timeouts to 0, meaning no timeout.
        */
        .env("CODEQL_EXTRACTOR_CPP_OPTION_SCALE_TIMEOUTS", "0")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
}

/// Deletes the results that an extractor was still writing for `source_file` when it ran out of time.
///
/// Returns whether there were any.
fn discard_unfinished_results(trap_dir: &Path, source_file: &Path) -> bool {
    const UNFINISHED: &str = ".manifest.tmp";
    let (Ok(path), Some(name)) = (source_file.strip_prefix("/"), source_file.file_name()) else {
        return false;
    };
    let Some(dir) = trap_dir
        .join("tarballs")
        .join(path)
        .parent()
        .map(Path::to_owned)
    else {
        return false;
    };
    let prefix = format!("{}.", name.to_string_lossy());
    let mut found = false;
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let entry_name = entry.file_name().to_string_lossy().into_owned();
        // What is left between the two is a hash and a counter, as in `a.cpp.58ed292d_0.trap.tar.zst`.
        if let Some(results) = entry_name.strip_suffix(UNFINISHED)
            && let Some(rest) = results.strip_prefix(&prefix)
            && rest.ends_with(".trap.tar.zst")
            && rest.matches('.').count() == 3
        {
            found = true;
            for file in [entry.path(), entry.path().with_file_name(results)] {
                if let Err(e) = fs::remove_file(&file) {
                    warning!("Could not remove {}: {e}", file.display());
                }
            }
        }
    }
    found
}

/// Runs `command`, making as many of its attempts as it needs. Returns the arguments of the last one.
///
/// The extractor processes share a record of the results that each of them is going to write, so that
/// a header is written once. An attempt that runs out of time may leave results in that record which
/// it never wrote, and every later process would skip them. Each further attempt therefore gets a
/// record of its own, and so writes everything the file needs.
fn run_attempts(
    extractor: &Path,
    project_dir: &Path,
    shared: &SharedDirs,
    command: &ExtractionCommand,
    index: usize,
) -> (Vec<OsString>, io::Result<ExitStatus>) {
    let Some(attempts) = &command.attempts else {
        let result = run_extractor(extractor, project_dir, &command.arguments, None);
        return (command.arguments.clone(), result);
    };
    let path = &command.source_file.path;
    let own_dir = |attempt: usize| {
        let dir = shared
            .scratch
            .as_ref()?
            .join(format!("bmn-retry-{index}-{attempt}"));
        fs::create_dir_all(&dir).ok()?;
        Some(dir)
    };

    for (number, attempt) in attempts.limited.iter().enumerate() {
        let scratch_dir = (number > 0).then(|| own_dir(number)).flatten();
        let start = Instant::now();
        let result = run_extractor(
            extractor,
            project_dir,
            &attempt.arguments,
            scratch_dir.as_deref(),
        );
        if !ExtractorExitStatus::from(&result).is_timeout(attempt.time_limit, start.elapsed()) {
            return (attempt.arguments.clone(), result);
        }
        info!(
            "Extracting {} reached its limit of {}s.",
            path.display(),
            attempt.time_limit.as_secs()
        );
        if shared
            .trap
            .as_ref()
            .is_some_and(|dir| discard_unfinished_results(dir, path))
        {
            let scratch_dir = own_dir(attempts.limited.len());
            let result = run_extractor(
                extractor,
                project_dir,
                &attempts.unlimited,
                scratch_dir.as_deref(),
            );
            return (attempts.unlimited.clone(), result);
        }
        if number + 1 == attempts.limited.len() {
            return (attempt.arguments.clone(), result);
        }
    }
    unreachable!("the last attempt always returns")
}

fn run_extraction_command_get_status(
    extractor: &Path,
    project_dir: &Path,
    command: &ExtractionCommand,
    index: usize,
) -> ExtractionResult {
    let mut chrono = ExecuteAccumulateTime::default();
    let source_file_name = &command.source_file.path;
    debug!(
        "Starting extraction command {index}: {}",
        source_file_name.display()
    );

    let shared = SharedDirs {
        scratch: environment::get_optional_path(environment::CODEQL_EXTRACTOR_CPP_SCRATCH_DIR),
        trap: environment::get_optional_path(environment::CODEQL_EXTRACTOR_CPP_TRAP_DIR),
    };
    let (arguments, result) = chrono
        .execute_accumulate_time(|| run_attempts(extractor, project_dir, &shared, command, index));

    let elapsed = chrono.total();
    debug!(
        "Finished extraction command {index}: {} ({:.1}s)",
        source_file_name.display(),
        elapsed.as_secs_f64()
    );

    ExtractionResult {
        command: ExtractionCommand::new(arguments, &command.source_file),
        duration: elapsed,
        extractor_exit_status: ExtractorExitStatus::from(&result),
    }
}

fn run_extraction_commands_sequential(
    extractor: &Path,
    project_dir: &Path,
    commands: &[ExtractionCommand],
) -> Vec<ExtractionResult> {
    commands
        .iter()
        .enumerate()
        .map(|(idx, cmd)| run_extraction_command_get_status(extractor, project_dir, cmd, idx))
        .collect()
}

fn run_extraction_commands(
    telemetry: &Telemetry,
    threads: usize,
    extractor: &Path,
    project_dir: &Path,
    commands: &[ExtractionCommand],
) -> Vec<ExtractionResult> {
    assert!(
        !environment::get_bool(environment::CODEQL_EXTRACTOR_CPP_BMN_PANIC_TEST),
        "Test panic triggered by {}",
        environment::CODEQL_EXTRACTOR_CPP_BMN_PANIC_TEST
    );

    if threads == 1 {
        // If only one thread, run commands sequentially to ensure deterministic behavior
        run_extraction_commands_sequential(extractor, project_dir, commands)
    } else {
        let rayon_thread_pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        match rayon_thread_pool {
            Err(err) => {
                warning!("Failed to build thread pool: {err}");
                telemetry.write_message(
                    TelemetryMessage::new(
                        Severity::Warning,
                        "cpp/bmn/thread-pool-failure",
                        "Failed to build thread pool",
                    )
                    .plaintext_message(&format!("Failed to build thread pool: {err}")),
                );
                // We don't have a thread pool, so run sequentially
                run_extraction_commands_sequential(extractor, project_dir, commands)
            }
            Ok(thread_pool) => thread_pool.install(|| {
                commands
                    .par_iter()
                    .enumerate()
                    .map(|(idx, cmd)| {
                        run_extraction_command_get_status(extractor, project_dir, cmd, idx)
                    })
                    .collect()
            }),
        }
    }
}

pub fn perform_extraction_send_telemetry(
    telemetry: &Telemetry,
    threads: usize,
    extractor: &Path,
    project_dir: &Path,
    commands: &[ExtractionCommand],
) -> anyhow::Result<()> {
    let mut chrono = ExecuteAccumulateTime::default();
    let extraction_results: Vec<ExtractionResult> = chrono.execute_accumulate_time(|| {
        run_extraction_commands(telemetry, threads, extractor, project_dir, commands)
    });

    let extraction_stats = ExtractionStats::from(&extraction_results, chrono.total());

    extraction_stats.log();
    extraction_stats.debug();

    telemetry.write_message(
        TelemetryMessage::new(
            Severity::Note,
            "cpp/bmn/extraction-information",
            "Extraction information",
        )
        .attributes(extraction_stats.get_telemetry_value()),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_definitions::Language;
    use all_asserts::{assert_false, assert_true};

    fn make_command(
        args: &[&str],
        duration: u64,
        status: &io::Result<ExitStatus>,
    ) -> ExtractionResult {
        ExtractionResult {
            command: ExtractionCommand {
                arguments: args.iter().map(OsString::from).collect(),
                attempts: None,
                source_file: SourceFile {
                    path: PathBuf::from(args.last().unwrap_or(&"<unknown>")),
                    language: Language::C,
                },
            },
            duration: Duration::from_secs(duration),
            extractor_exit_status: ExtractorExitStatus::from(status),
        }
    }

    #[allow(clippy::unnecessary_wraps)]
    fn fake_status(exit_code: i32) -> io::Result<ExitStatus> {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            Ok(ExitStatus::from_raw(exit_code << 8))
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt;
            Ok(ExitStatus::from_raw(exit_code as u32))
        }
    }

    #[test]
    fn test_extractor_code_to_short_string() {
        assert_eq!(
            ExtractorExitStatus::ReturnCode(0).to_string(),
            "ExitCode: 0"
        );
        assert_eq!(
            ExtractorExitStatus::ReturnCode(1).to_string(),
            "ExitCode: 1"
        );
        assert_eq!(ExtractorExitStatus::Signalled.to_string(), "Signalled");
        assert_eq!(
            ExtractorExitStatus::RustCommandError(String::from("error")).to_string(),
            "RustCommandError: error"
        );
        assert_eq!(
            ExtractorExitStatus::RustCommandError(String::from("another error")).to_string(),
            "RustCommandError: another error"
        );
    }

    #[test]
    fn test_extractor_code_is_success_partial_failure() {
        assert_true!(ExtractorExitStatus::ReturnCode(0).is_success());
        assert_false!(ExtractorExitStatus::ReturnCode(1).is_success());
        assert_false!(ExtractorExitStatus::ReturnCode(3).is_success());

        assert_true!(ExtractorExitStatus::ReturnCode(3).is_partial());
        assert_false!(ExtractorExitStatus::ReturnCode(0).is_partial());
        assert_false!(ExtractorExitStatus::ReturnCode(1).is_partial());

        assert_true!(ExtractorExitStatus::ReturnCode(1).is_failure());
        assert_true!(ExtractorExitStatus::RustCommandError(String::from("error")).is_failure());
        assert_false!(ExtractorExitStatus::ReturnCode(0).is_failure());
        assert_false!(ExtractorExitStatus::ReturnCode(3).is_failure());
    }

    #[test]
    fn test_extractor_result_from_ok() {
        for i in 1..10 {
            let ok_status = fake_status(i);
            let result = ExtractorExitStatus::from(&ok_status);
            assert_eq!(result, ExtractorExitStatus::ReturnCode(i));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_extractor_result_from_signalled() {
        use std::os::unix::process::ExitStatusExt;
        let code = (1 << 8) + 0o177; // 0o177 indicates termination by signal
        let signalled_status = Ok(ExitStatus::from_raw(code));
        let result = ExtractorExitStatus::from(&signalled_status);
        assert_eq!(result, ExtractorExitStatus::Signalled);
    }

    #[test]
    fn test_extractor_result_from_err() {
        let err = Err(io::Error::other("fail"));
        let result = ExtractorExitStatus::from(&err);
        assert_eq!(
            result,
            ExtractorExitStatus::RustCommandError(String::from("fail"))
        );
    }

    #[test]
    fn test_extractor_code_is_timeout() {
        let limit = Duration::from_secs(30);
        let abandoned = ExtractorExitStatus::ReturnCode(4);
        assert_true!(abandoned.is_timeout(limit, Duration::from_millis(29_950)));
        assert_false!(abandoned.is_timeout(limit, Duration::from_secs(2)));
        assert_false!(ExtractorExitStatus::ReturnCode(3).is_timeout(limit, Duration::from_mins(1)));
    }

    /// Makes attempts with a fake extractor, which takes its exit code as an argument. For exit code
    /// 5 it leaves unfinished results behind and exits with 4.
    ///
    /// Returns the status, the scratch directory that each run was given, and what is left in the
    /// directory for results.
    #[cfg(unix)]
    fn run_fake_attempts(exit_codes: &[&str]) -> (ExtractorExitStatus, String, Vec<OsString>) {
        use std::os::unix::fs::PermissionsExt;
        let tmp_dir = tempfile::tempdir().expect("no temporary directory");
        let dir = tmp_dir.path();
        let results_dir = dir.join("trap/tarballs/src");
        fs::create_dir_all(&results_dir).expect("no results directory");
        fs::write(results_dir.join("b.cpp.1f_0.trap.tar.zst.manifest.tmp"), "").expect("no file");
        let extractor = dir.join("extractor.sh");
        fs::write(
            &extractor,
            "#!/bin/sh
echo \"$1 $(basename \"$CODEQL_EXTRACTOR_CPP_SCRATCH_DIR\")\" >> runs
[ $1 = 5 ] || exit $1
touch trap/tarballs/src/a.cpp.1f_0.trap.tar.zst trap/tarballs/src/a.cpp.1f_0.trap.tar.zst.manifest.tmp
exit 4
",
        )
        .expect("no extractor");
        fs::set_permissions(&extractor, fs::Permissions::from_mode(0o755)).expect("not executable");

        let limited = exit_codes
            .iter()
            .map(|code| ExtractionAttempt {
                arguments: vec![OsString::from(code)],
                time_limit: Duration::from_secs(1),
            })
            .collect();
        let file = SourceFile {
            path: PathBuf::from("/src/a.cpp"),
            language: Language::Cpp,
        };
        let command = ExtractionCommand::with_attempts(limited, vec![OsString::from("0")], &file);
        let shared = SharedDirs {
            scratch: Some(dir.join("scratch")),
            trap: Some(dir.join("trap")),
        };
        let (_, result) = run_attempts(&extractor, dir, &shared, &command, 7);
        let runs = fs::read_to_string(dir.join("runs")).expect("no runs");
        let left = fs::read_dir(results_dir)
            .expect("no results directory")
            .map(|entry| entry.expect("no entry").file_name())
            .collect();
        (ExtractorExitStatus::from(&result), runs, left)
    }

    #[cfg(unix)]
    #[test]
    fn test_attempts_stop_at_the_first_within_its_limit() {
        let (status, runs, _) = run_fake_attempts(&["4", "3", "0"]);
        assert_eq!(runs, "4 \n3 bmn-retry-7-1\n");
        assert_true!(status.is_partial());
    }

    #[cfg(unix)]
    #[test]
    fn test_attempts_end_with_the_last_one() {
        let (status, runs, _) = run_fake_attempts(&["4", "4", "4"]);
        assert_eq!(runs, "4 \n4 bmn-retry-7-1\n4 bmn-retry-7-2\n");
        assert_true!(status.is_failure());
    }

    #[cfg(unix)]
    #[test]
    fn test_attempts_are_unlimited_once_the_frontend_is_done() {
        let (status, runs, left) = run_fake_attempts(&["5", "3", "3"]);
        assert_eq!(runs, "5 \n0 bmn-retry-7-3\n");
        assert_eq!(status, ExtractorExitStatus::ReturnCode(0));
        // Results of another file are left alone.
        assert_eq!(left, ["b.cpp.1f_0.trap.tar.zst.manifest.tmp"]);
    }

    #[test]
    fn test_all_success() {
        let results = vec![
            make_command(&["foo"], 2, &fake_status(0)),
            make_command(&["-l"], 3, &fake_status(0)),
        ];
        let extraction_stats = ExtractionStats::from(&results, Duration::from_secs(10));
        let telemetry = extraction_stats.get_telemetry_value();
        assert_eq!(telemetry["extraction_status"]["#total"], 2);
        assert_eq!(telemetry["extraction_status"]["#success"], 2);
        assert_eq!(telemetry["extraction_status"]["#partial"], 0);
        assert_eq!(telemetry["extraction_status"]["#errors"], 0);
        assert_true!(
            telemetry["slowest_extraction_time_seconds"]
                .as_f64()
                .expect("bad time")
                >= 2.0
        );
        let slowest_args = telemetry["slowest_extraction_args"]
            .as_array()
            .expect("bad args");
        assert_eq!(slowest_args, &vec![Value::String("-l".to_string())]);
        assert_true!(telemetry.get("extraction_errors").is_none());
    }

    #[test]
    fn test_partial_and_failure() {
        let results = vec![
            make_command(&["0"], 1, &fake_status(0)),
            make_command(&["1"], 1, &fake_status(1)),
            make_command(&["2"], 1, &fake_status(2)),
            make_command(&["3"], 1, &fake_status(3)),
            make_command(
                &["fail"],
                3,
                &Err(io::Error::new(io::ErrorKind::NotFound, "not found")),
            ),
        ];
        let extraction_stats = ExtractionStats::from(&results, Duration::from_secs(6));
        let telemetry = extraction_stats.get_telemetry_value();
        assert_eq!(telemetry["extraction_status"]["#total"], 5);
        assert_eq!(telemetry["extraction_status"]["#success"], 1);
        assert_eq!(telemetry["extraction_status"]["#partial"], 1);
        assert_eq!(telemetry["extraction_status"]["#errors"], 3);

        let all_counts = &telemetry["extraction_status"]["all_counts"];

        assert_true!(all_counts.is_object());
        assert_eq!(all_counts["ExitCode: 0"], 1);
        assert_eq!(all_counts["ExitCode: 1"], 1);
        assert_eq!(all_counts["ExitCode: 2"], 1);
        assert_eq!(all_counts["ExitCode: 3"], 1);
        assert_eq!(all_counts["RustCommandError: not found"], 1);

        assert_true!(telemetry["extraction_errors"].is_array());
        let errors = telemetry["extraction_errors"]
            .as_array()
            .expect("bad errors");
        assert_eq!(
            errors,
            &vec![
                serde_json::json!({
                    "error_time_seconds": 1.0,
                    "error_args": ["1"],
                    "failure_reason": "ExitCode: 1"
                }),
                serde_json::json!({
                    "error_time_seconds": 1.0,
                    "error_args": ["2"],
                    "failure_reason": "ExitCode: 2"
                }),
                serde_json::json!({
                    "error_time_seconds": 3.0,
                    "error_args": ["fail"],
                    "failure_reason": "RustCommandError: not found"
                })
            ]
        );
    }

    #[test]
    fn test_empty_results() {
        let results = vec![];
        let extraction_stats = ExtractionStats::from(&results, Duration::from_secs(0));
        let telemetry = extraction_stats.get_telemetry_value();
        assert_eq!(telemetry["extraction_status"]["#total"], 0);
        assert_eq!(telemetry["extraction_status"]["#success"], 0);
        assert_eq!(telemetry["extraction_status"]["#partial"], 0);
        assert_eq!(telemetry["extraction_status"]["#errors"], 0);
        assert_true!(telemetry.get("slowest_extraction_time_seconds").is_none());
    }
}
