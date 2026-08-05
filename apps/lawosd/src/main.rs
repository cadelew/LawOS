//! Composition root for the `LawOS` control-plane daemon.

use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use lawosd::audit::FileAuditLog;
use lawosd::registry::ExecutionRegistry;
use lawosd::scheduler::{MockWorker, Scheduler};
use lawosd::server::DaemonServer;

#[derive(Parser)]
#[command(name = "lawosd", about = "LawOS local control-plane daemon")]
struct Args {
    /// Unix-domain socket used by local clients.
    #[arg(long, default_value = "/tmp/lawos.sock")]
    socket: PathBuf,
    /// Append-only JSON Lines lifecycle audit.
    #[arg(long, default_value = "/tmp/lawos-audit.jsonl")]
    audit_log: PathBuf,
    /// JSON model/adapter/capability registry; uses the honest mock registry if omitted.
    #[arg(long)]
    registry: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let audit = Arc::new(FileAuditLog::open(&args.audit_log)?);
    let registry = args
        .registry
        .as_ref()
        .map(ExecutionRegistry::load)
        .transpose()?
        .unwrap_or_else(ExecutionRegistry::mock_default);
    let scheduler =
        Scheduler::start_with_registry(Arc::new(MockWorker::default()), audit, registry)?;
    let server = DaemonServer::bind(&args.socket, scheduler)?;
    println!("lawosd listening on {}", args.socket.display());
    println!("audit log: {}", args.audit_log.display());
    if let Some(path) = args.registry {
        println!("runtime registry: {}", path.display());
    } else {
        println!("runtime registry: built-in mock (no adapters)");
    }
    server.run()?;
    Ok(())
}
