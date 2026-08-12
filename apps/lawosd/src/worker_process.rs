//! Supervised inference worker process and its isolated local IPC contract.

use std::io;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use lawos_protocol::{
    InferenceMetrics, SelectedModel, WorkerCapabilities, read_frame, write_frame,
};
use lawrt_mac::{GenerateOptions, PromptCachePolicy};
use serde::{Deserialize, Serialize};

use crate::mac_worker::{LawrtMacInferenceWorker, with_loaded_worker};
use crate::scheduler::{
    CancellationToken, ExecutionRequest, InferenceWorker, MockWorker, WorkerError, WorkerOutput,
};

/// Private argument that turns the `lawosd` executable into an isolated worker.
pub const WORKER_MODE_ARGUMENT: &str = "__lawos_worker";
const CONFIG_ENV: &str = "LAWOS_WORKER_CONFIG";

/// Process launch configuration owned by the daemon supervisor.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum WorkerLaunchConfig {
    /// Deterministic isolated mock backend.
    Mock,
    /// Test-only worker that exits after one provisional token.
    #[doc(hidden)]
    TestCrashAfterToken,
    /// Test-only worker that never returns or observes cancellation.
    #[doc(hidden)]
    TestHang,
    /// Isolated `lawrt-mac` model process.
    LawrtMac {
        /// GGUF model path.
        model_path: PathBuf,
        /// Canonical tokenizer path.
        tokenizer_path: PathBuf,
        /// Exact registry model identity.
        model: SelectedModel,
        /// Maximum generated tokens.
        max_tokens: usize,
        /// Runtime context capacity.
        context_size: u32,
        /// Maximum logical prompt batch.
        batch_size: u32,
        /// Physical prompt micro-batch.
        micro_batch_size: u32,
        /// Cross-request prompt KV reuse policy.
        prompt_cache_policy: PromptCachePolicy,
        /// Maximum document prompt prefixes retained in the KV cache.
        prompt_cache_sessions: usize,
        /// Optional sampling seed.
        seed: Option<u32>,
    },
}

#[derive(Debug, Deserialize, Serialize)]
enum WorkerCommand {
    Execute { request: ExecutionRequest },
}

#[derive(Debug, Deserialize, Serialize)]
enum WorkerEvent {
    Ready {
        capabilities: WorkerCapabilities,
    },
    Token {
        text: String,
    },
    Finished {
        result: Result<WorkerOutput, WireWorkerError>,
    },
}

#[derive(Debug, Deserialize, Serialize)]
struct WireWorkerError {
    message: String,
    metrics: InferenceMetrics,
}

struct ChildSession {
    child: Child,
    stdin: ChildStdin,
    events: mpsc::Receiver<io::Result<WorkerEvent>>,
}

/// Inference backend that contains crashes and hangs in a supervised process.
pub struct SupervisedProcessWorker {
    config: WorkerLaunchConfig,
    capabilities: WorkerCapabilities,
    session: Mutex<Option<ChildSession>>,
    hang_timeout: Duration,
    executable: PathBuf,
}

impl SupervisedProcessWorker {
    /// Starts and negotiates a worker process. Startup failure is represented in
    /// the returned capability report rather than failing daemon construction.
    #[must_use]
    pub fn launch(
        config: WorkerLaunchConfig,
        expected: WorkerCapabilities,
        hang_timeout: Duration,
    ) -> Self {
        let executable = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("lawosd"));
        Self::launch_with_executable(config, expected, hang_timeout, executable)
    }

    /// Starts a supervisor with an explicit worker executable, primarily for
    /// packaged deployments and process-boundary integration tests.
    #[must_use]
    pub fn launch_with_executable(
        config: WorkerLaunchConfig,
        expected: WorkerCapabilities,
        hang_timeout: Duration,
        executable: PathBuf,
    ) -> Self {
        match spawn_session(&config, &executable) {
            Ok((session, capabilities)) if capabilities == expected => Self {
                config,
                capabilities,
                session: Mutex::new(Some(session)),
                hang_timeout,
                executable,
            },
            Ok((mut session, capabilities)) => {
                Self::terminate(&mut session);
                let mut expected = expected;
                expected.load_failure = Some(format!(
                    "worker capability handshake mismatch: expected {expected:?}, received {capabilities:?}"
                ));
                Self {
                    config,
                    capabilities: expected,
                    session: Mutex::new(None),
                    hang_timeout,
                    executable,
                }
            }
            Err(error) => {
                let mut capabilities = expected;
                capabilities.load_failure = Some(error.to_string());
                Self {
                    config,
                    capabilities,
                    session: Mutex::new(None),
                    hang_timeout,
                    executable,
                }
            }
        }
    }

    fn terminate(session: &mut ChildSession) {
        let _result = session.child.kill();
        let _result = session.child.wait();
    }
}

impl InferenceWorker for SupervisedProcessWorker {
    fn capabilities(&self) -> WorkerCapabilities {
        self.capabilities.clone()
    }

    fn execute(
        &self,
        request: &ExecutionRequest,
        cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        if let Some(failure) = &self.capabilities.load_failure {
            return Err(WorkerError::new(failure.clone()));
        }
        let mut guard = self
            .session
            .lock()
            .map_err(|_| WorkerError::new("worker supervisor lock poisoned"))?;
        if guard.is_none() {
            let (session, capabilities) = spawn_session(&self.config, &self.executable)
                .map_err(|error| WorkerError::new(format!("restarting worker: {error}")))?;
            if capabilities != self.capabilities {
                return Err(WorkerError::new(
                    "restarted worker capability handshake changed",
                ));
            }
            *guard = Some(session);
        }
        let Some(session) = guard.as_mut() else {
            return Err(WorkerError::new("worker session restart was lost"));
        };
        if let Err(error) = write_frame(
            &mut session.stdin,
            &WorkerCommand::Execute {
                request: request.clone(),
            },
        ) {
            Self::terminate(session);
            *guard = None;
            return Err(WorkerError::new(format!(
                "sending request to worker process: {error}"
            )));
        }

        let mut provisional = false;
        let mut last_progress = Instant::now();
        loop {
            if cancellation.is_cancelled() {
                Self::terminate(session);
                *guard = None;
                return Err(WorkerError::new(
                    "worker process terminated at cancellation safe point",
                ));
            }
            if last_progress.elapsed() >= self.hang_timeout {
                Self::terminate(session);
                *guard = None;
                return Err(WorkerError::new(format!(
                    "worker process hang detected after {} ms",
                    self.hang_timeout.as_millis()
                )));
            }
            match session.events.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(WorkerEvent::Token { text })) => {
                    provisional = true;
                    last_progress = Instant::now();
                    emit(text);
                }
                Ok(Ok(WorkerEvent::Finished { result })) => {
                    return result.map_err(|error| {
                        WorkerError::new(error.message).with_metrics(error.metrics)
                    });
                }
                Ok(Ok(WorkerEvent::Ready { .. })) => {
                    Self::terminate(session);
                    *guard = None;
                    return Err(WorkerError::new(
                        "worker emitted an unexpected second capability handshake",
                    ));
                }
                Ok(Err(error)) => {
                    Self::terminate(session);
                    *guard = None;
                    let suffix = if provisional {
                        "; provisional output was discarded"
                    } else {
                        ""
                    };
                    return Err(WorkerError::new(format!(
                        "worker process died or broke framing: {error}{suffix}"
                    )));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let status = session.child.try_wait().ok().flatten();
                    *guard = None;
                    let suffix = if provisional {
                        "; provisional output was discarded"
                    } else {
                        ""
                    };
                    return Err(WorkerError::new(format!(
                        "worker process exited unexpectedly ({status:?}){suffix}"
                    )));
                }
            }
        }
    }
}

impl Drop for SupervisedProcessWorker {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.session.lock()
            && let Some(session) = guard.as_mut()
        {
            Self::terminate(session);
        }
    }
}

fn spawn_session(
    config: &WorkerLaunchConfig,
    executable: &std::path::Path,
) -> io::Result<(ChildSession, WorkerCapabilities)> {
    let config_json = serde_json::to_string(config).map_err(io::Error::other)?;
    let mut child = Command::new(executable)
        .arg(WORKER_MODE_ARGUMENT)
        .env(CONFIG_ENV, config_json)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("worker stdin was not piped"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("worker stdout was not piped"))?;
    let (sender, events) = mpsc::channel();
    thread::Builder::new()
        .name("lawos-worker-events".to_owned())
        .spawn(move || {
            loop {
                match read_frame::<WorkerEvent>(&mut stdout) {
                    Ok(Some(event)) => {
                        if sender.send(Ok(event)).is_err() {
                            return;
                        }
                    }
                    Ok(None) => return,
                    Err(error) => {
                        let _result = sender.send(Err(error));
                        return;
                    }
                }
            }
        })?;
    let capabilities = match events.recv_timeout(Duration::from_mins(2)) {
        Ok(Ok(WorkerEvent::Ready { capabilities })) => capabilities,
        Ok(Ok(_)) => return Err(io::Error::other("worker did not begin with a handshake")),
        Ok(Err(error)) => return Err(error),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            let _result = child.kill();
            let _result = child.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "worker capability handshake timed out",
            ));
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            let status = child.wait().ok();
            return Err(io::Error::other(format!(
                "worker exited before capability handshake ({status:?})"
            )));
        }
    };
    Ok((
        ChildSession {
            child,
            stdin,
            events,
        },
        capabilities,
    ))
}

/// Runs the worker side of the private process protocol.
///
/// # Errors
///
/// Returns an error when configuration, model load, or framing fails.
pub fn run_worker_from_environment() -> anyhow::Result<()> {
    let config_json = std::env::var(CONFIG_ENV)?;
    let config: WorkerLaunchConfig = serde_json::from_str(&config_json)?;
    let worker: Box<dyn InferenceWorker> = match config {
        WorkerLaunchConfig::Mock => Box::new(MockWorker::default()),
        WorkerLaunchConfig::TestCrashAfterToken => Box::new(CrashAfterTokenWorker),
        WorkerLaunchConfig::TestHang => Box::new(HangingWorker),
        WorkerLaunchConfig::LawrtMac {
            model_path,
            tokenizer_path,
            model,
            max_tokens,
            context_size,
            batch_size,
            micro_batch_size,
            prompt_cache_policy,
            prompt_cache_sessions,
            seed,
        } => {
            let options = GenerateOptions {
                max_tokens,
                context_size,
                batch_size,
                micro_batch_size,
                prompt_cache_policy,
                prompt_cache_sessions,
                seed,
            };
            return with_loaded_worker(
                &model_path,
                &tokenizer_path,
                model,
                options,
                run_lawrt_worker_loop,
            );
        }
    };
    run_worker_loop(worker.as_ref())
}

fn run_lawrt_worker_loop(worker: &mut LawrtMacInferenceWorker<'_>) -> anyhow::Result<()> {
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    write_frame(
        &mut stdout,
        &WorkerEvent::Ready {
            capabilities: worker.capabilities(),
        },
    )?;
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    while let Some(command) = read_frame::<WorkerCommand>(&mut stdin)? {
        match command {
            WorkerCommand::Execute { request } => {
                let cancellation = CancellationToken::default();
                let result = worker
                    .execute(&request, &cancellation, &mut |text| {
                        let _result = write_frame(&mut stdout, &WorkerEvent::Token { text });
                    })
                    .map_err(|error| WireWorkerError {
                        message: error.wire_message().to_owned(),
                        metrics: error.wire_metrics(),
                    });
                write_frame(&mut stdout, &WorkerEvent::Finished { result })?;
            }
        }
    }
    Ok(())
}

fn run_worker_loop(worker: &dyn InferenceWorker) -> anyhow::Result<()> {
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    write_frame(
        &mut stdout,
        &WorkerEvent::Ready {
            capabilities: worker.capabilities(),
        },
    )?;
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    while let Some(command) = read_frame::<WorkerCommand>(&mut stdin)? {
        match command {
            WorkerCommand::Execute { request } => {
                let cancellation = CancellationToken::default();
                let result = worker
                    .execute(&request, &cancellation, &mut |text| {
                        let _result = write_frame(&mut stdout, &WorkerEvent::Token { text });
                    })
                    .map_err(|error| WireWorkerError {
                        message: error.wire_message().to_owned(),
                        metrics: error.wire_metrics(),
                    });
                write_frame(&mut stdout, &WorkerEvent::Finished { result })?;
            }
        }
    }
    Ok(())
}

struct CrashAfterTokenWorker;

impl InferenceWorker for CrashAfterTokenWorker {
    fn capabilities(&self) -> WorkerCapabilities {
        MockWorker::default().capabilities()
    }

    fn execute(
        &self,
        _request: &ExecutionRequest,
        _cancellation: &CancellationToken,
        emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        emit("provisional".to_owned());
        std::process::exit(70)
    }
}

struct HangingWorker;

impl InferenceWorker for HangingWorker {
    fn capabilities(&self) -> WorkerCapabilities {
        MockWorker::default().capabilities()
    }

    fn execute(
        &self,
        _request: &ExecutionRequest,
        _cancellation: &CancellationToken,
        _emit: &mut dyn FnMut(String),
    ) -> Result<WorkerOutput, WorkerError> {
        loop {
            thread::sleep(Duration::from_mins(1));
        }
    }
}
