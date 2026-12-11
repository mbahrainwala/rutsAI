//! `rustaiWinservice`: runs the rustAI server (`rustai serve`) as a Windows service.
//!
//! ```text
//! rustaiWinservice install [--port N] [--host H] [--home DIR] [--models DIR] [--account A --password P]
//! rustaiWinservice start | stop | status | uninstall
//! ```
//!
//! The Service Control Manager starts this program with `run …`. It launches `rustai.exe serve`
//! (from the same folder) as a child process with `RUSTAI_HOME` / `RUSTAI_MODELS` set, writes
//! the server's output to `<home>\logs\service.log`, and stops the server when the service stops.
//! If the server exits on its own, the service reports a failure so Windows restarts it.

#[cfg(not(windows))]
fn main() {
    eprintln!(
        "rustaiWinservice only runs on Windows. On macOS/Linux use launchd or systemd to run `rustai serve`."
    );
    std::process::exit(1);
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    service::main()
}

#[cfg(windows)]
mod service {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::sync::OnceLock;
    use std::sync::mpsc;
    use std::time::Duration;

    use anyhow::{Context, Result, anyhow, bail};
    use clap::{Parser, Subcommand};
    use windows_service::service::{
        ServiceAccess, ServiceAction, ServiceActionType, ServiceControl, ServiceControlAccept,
        ServiceErrorControl, ServiceExitCode, ServiceFailureActions, ServiceFailureResetPeriod,
        ServiceInfo, ServiceStartType, ServiceState, ServiceStatus, ServiceType,
    };
    use windows_service::service_control_handler::{self, ServiceControlHandlerResult};
    use windows_service::service_manager::{ServiceManager, ServiceManagerAccess};
    use windows_service::{define_windows_service, service_dispatcher};

    const DEFAULT_NAME: &str = "rustaiWinservice";
    const DISPLAY_NAME: &str = "rustAI server";
    const DESCRIPTION: &str =
        "Local AI assistant: OpenAI-compatible API and web UI (rustai serve).";

    #[derive(Parser)]
    #[command(
        name = "rustaiWinservice",
        version,
        about = "Run the rustAI server as a Windows service"
    )]
    struct Cli {
        /// Service name (lets you install more than one, e.g. on different ports)
        #[arg(long, global = true, default_value = DEFAULT_NAME)]
        name: String,
        #[command(subcommand)]
        cmd: Cmd,
    }

    #[derive(Subcommand)]
    enum Cmd {
        /// Register the service (starts automatically at boot). Needs an administrator prompt.
        Install {
            /// Address to listen on (default: `[server] host` in config.toml)
            #[arg(long)]
            host: Option<String>,
            /// Port (default: `[server] port` in config.toml)
            #[arg(long)]
            port: Option<u16>,
            /// rustAI data folder (default: RUSTAI_HOME, else your %LOCALAPPDATA%\rustAI)
            #[arg(long)]
            home: Option<PathBuf>,
            /// Models folder (default: RUSTAI_MODELS if set, else <home>\models)
            #[arg(long)]
            models: Option<PathBuf>,
            /// Path to rustai.exe (default: next to this program)
            #[arg(long)]
            rustai: Option<PathBuf>,
            /// Windows account to run as, e.g. `.\me` (default: LocalSystem)
            #[arg(long)]
            account: Option<String>,
            /// Password for --account
            #[arg(long, requires = "account")]
            password: Option<String>,
            /// Register only; don't start it now
            #[arg(long)]
            no_start: bool,
        },
        /// Stop and remove the service
        Uninstall,
        /// Start the service
        Start,
        /// Stop the service
        Stop,
        /// Show whether the service is installed and running
        Status,
        /// Entry point used by Windows; not for manual use
        #[command(hide = true)]
        Run(RunArgs),
    }

    #[derive(clap::Args, Clone, Debug)]
    struct RunArgs {
        #[arg(long)]
        home: PathBuf,
        #[arg(long)]
        models: Option<PathBuf>,
        #[arg(long)]
        rustai: PathBuf,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
    }

    static RUN: OnceLock<(String, RunArgs)> = OnceLock::new();

    pub fn main() -> Result<()> {
        let cli = Cli::parse();
        let name = cli.name.clone();
        match cli.cmd {
            Cmd::Run(args) => {
                RUN.set((name.clone(), args)).ok();
                service_dispatcher::start(&name, ffi_service_main)
                    .map_err(win)
                    .context(
                        "rustaiWinservice run is started by Windows; use `rustaiWinservice start`",
                    )?;
                Ok(())
            }
            Cmd::Install {
                host,
                port,
                home,
                models,
                rustai,
                account,
                password,
                no_start,
            } => install(
                &name, host, port, home, models, rustai, account, password, !no_start,
            ),
            Cmd::Uninstall => uninstall(&name),
            Cmd::Start => {
                let svc = open(&name, ServiceAccess::START | ServiceAccess::QUERY_STATUS)?;
                svc.start::<&str>(&[]).map_err(win)?;
                wait_for(&svc, ServiceState::Running)?;
                println!("Service '{name}' is running.");
                Ok(())
            }
            Cmd::Stop => {
                let svc = open(&name, ServiceAccess::STOP | ServiceAccess::QUERY_STATUS)?;
                stop(&svc)?;
                println!("Service '{name}' stopped.");
                Ok(())
            }
            Cmd::Status => status(&name),
        }
    }

    /// windows-service errors hide the OS message; surface it with a hint.
    fn win(e: windows_service::Error) -> anyhow::Error {
        match e {
            windows_service::Error::Winapi(io) => match io.raw_os_error() {
                Some(5) => anyhow!("access denied: run this from an administrator terminal"),
                Some(1060) => anyhow!("the service is not installed (rustaiWinservice install)"),
                Some(1073) => {
                    anyhow!("the service is already installed (rustaiWinservice uninstall first)")
                }
                Some(1056) => anyhow!("the service is already running"),
                Some(1062) => anyhow!("the service is not running"),
                Some(1063) => anyhow!("this command is run by Windows, not from a terminal"),
                _ => anyhow!(io),
            },
            other => anyhow!("{other}"),
        }
    }

    fn manager(access: ServiceManagerAccess) -> Result<ServiceManager> {
        ServiceManager::local_computer(None::<&str>, access).map_err(win)
    }

    fn open(name: &str, access: ServiceAccess) -> Result<windows_service::service::Service> {
        manager(ServiceManagerAccess::CONNECT)?
            .open_service(name, access)
            .map_err(win)
    }

    fn default_home() -> Result<PathBuf> {
        if let Some(h) = std::env::var_os("RUSTAI_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(h));
        }
        let local =
            std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set; pass --home")?;
        Ok(PathBuf::from(local).join("rustAI"))
    }

    #[allow(clippy::too_many_arguments)]
    fn install(
        name: &str,
        host: Option<String>,
        port: Option<u16>,
        home: Option<PathBuf>,
        models: Option<PathBuf>,
        rustai: Option<PathBuf>,
        account: Option<String>,
        password: Option<String>,
        start: bool,
    ) -> Result<()> {
        let me = std::env::current_exe()?;
        let rustai = match rustai {
            Some(p) => p,
            None => me.with_file_name("rustai.exe"),
        };
        let rustai = std::path::absolute(&rustai)?;
        if !rustai.exists() {
            bail!(
                "{} not found; pass --rustai <path to rustai.exe>",
                rustai.display()
            );
        }
        let home = std::path::absolute(home.map(Ok).unwrap_or_else(default_home)?)?;
        if !home.join("runtime").exists() {
            bail!(
                "{} has no OpenVINO runtime; run `rustai setup` first (or pass --home)",
                home.display()
            );
        }
        let models = models
            .or_else(|| {
                std::env::var_os("RUSTAI_MODELS")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .map(std::path::absolute)
            .transpose()?;
        let mut args: Vec<OsString> = vec![
            "run".into(),
            "--home".into(),
            home.clone().into(),
            "--rustai".into(),
            rustai.clone().into(),
        ];
        if let Some(m) = &models {
            args.extend(["--models".into(), m.clone().into()]);
        }
        if let Some(h) = &host {
            args.extend(["--host".into(), h.into()]);
        }
        if let Some(p) = port {
            args.extend(["--port".into(), p.to_string().into()]);
        }
        if name != DEFAULT_NAME {
            args.splice(0..0, ["--name".into(), name.into()]);
        }
        let info = ServiceInfo {
            name: name.into(),
            display_name: if name == DEFAULT_NAME {
                DISPLAY_NAME.into()
            } else {
                format!("{DISPLAY_NAME} ({name})").into()
            },
            service_type: ServiceType::OWN_PROCESS,
            start_type: ServiceStartType::AutoStart,
            error_control: ServiceErrorControl::Normal,
            executable_path: std::path::absolute(&me)?,
            launch_arguments: args,
            dependencies: vec![],
            account_name: account.map(Into::into),
            account_password: password.map(Into::into),
        };
        let mgr = manager(ServiceManagerAccess::CONNECT | ServiceManagerAccess::CREATE_SERVICE)?;
        let svc = mgr
            .create_service(
                &info,
                ServiceAccess::CHANGE_CONFIG | ServiceAccess::START | ServiceAccess::QUERY_STATUS,
            )
            .map_err(win)?;
        svc.set_description(DESCRIPTION).map_err(win)?;
        // Restart after 10 s if the server dies; forget failures after a day.
        let restart = ServiceAction {
            action_type: ServiceActionType::Restart,
            delay: Duration::from_secs(10),
        };
        svc.update_failure_actions(ServiceFailureActions {
            reset_period: ServiceFailureResetPeriod::After(Duration::from_secs(86_400)),
            reboot_msg: None,
            command: None,
            actions: Some(vec![restart.clone(), restart.clone(), restart]),
        })
        .map_err(win)?;
        svc.set_failure_actions_on_non_crash_failures(true)
            .map_err(win)?;
        println!("Installed service '{name}' (starts at boot).");
        println!("  Server:  {}", rustai.display());
        println!("  Data:    {}", home.display());
        if let Some(m) = &models {
            println!("  Models:  {}", m.display());
        }
        println!("  Log:     {}", log_path(&home).display());
        if start {
            svc.start::<&str>(&[]).map_err(win)?;
            wait_for(&svc, ServiceState::Running)?;
            println!("Service is running.");
        }
        Ok(())
    }

    fn uninstall(name: &str) -> Result<()> {
        let svc = open(
            name,
            ServiceAccess::STOP | ServiceAccess::QUERY_STATUS | ServiceAccess::DELETE,
        )?;
        if svc.query_status().map_err(win)?.current_state != ServiceState::Stopped {
            stop(&svc)?;
        }
        svc.delete().map_err(win)?;
        println!("Service '{name}' removed. Your models, settings and chats are untouched.");
        Ok(())
    }

    fn stop(svc: &windows_service::service::Service) -> Result<()> {
        if svc.query_status().map_err(win)?.current_state == ServiceState::Stopped {
            return Ok(());
        }
        svc.stop().map_err(win)?;
        wait_for(svc, ServiceState::Stopped)
    }

    fn wait_for(svc: &windows_service::service::Service, want: ServiceState) -> Result<()> {
        for _ in 0..120 {
            let st = svc.query_status().map_err(win)?;
            if st.current_state == want {
                return Ok(());
            }
            if want == ServiceState::Running && st.current_state == ServiceState::Stopped {
                bail!(
                    "the service stopped right after starting; see the log (rustaiWinservice status)"
                );
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        bail!("timed out waiting for the service to reach {want:?}")
    }

    fn status(name: &str) -> Result<()> {
        let svc = match open(
            name,
            ServiceAccess::QUERY_STATUS | ServiceAccess::QUERY_CONFIG,
        ) {
            Ok(s) => s,
            Err(e) => {
                println!("Service '{name}': {e}");
                return Ok(());
            }
        };
        let st = svc.query_status().map_err(win)?;
        let cfg = svc.query_config().map_err(win)?;
        println!("Service '{name}': {:?}", st.current_state);
        println!("  Command: {}", cfg.executable_path.display());
        println!(
            "  Account: {}",
            cfg.account_name
                .map(|a| a.to_string_lossy().into_owned())
                .unwrap_or_else(|| "LocalSystem".into())
        );
        // Find --home in the command line to show the log location.
        let cmd = cfg.executable_path.to_string_lossy().into_owned();
        if let Some(i) = cmd.find("--home") {
            let rest = cmd[i + 6..].trim_start();
            let home = if let Some(r) = rest.strip_prefix('"') {
                r.split('"').next().unwrap_or("")
            } else {
                rest.split(' ').next().unwrap_or("")
            };
            println!("  Log:     {}", log_path(Path::new(home)).display());
        }
        Ok(())
    }

    fn log_path(home: &Path) -> PathBuf {
        home.join("logs").join("service.log")
    }

    // ── running under the Service Control Manager ──────────────────────────

    define_windows_service!(ffi_service_main, service_main);

    fn service_main(_args: Vec<OsString>) {
        let Some((name, args)) = RUN.get().cloned() else {
            return;
        };
        if let Err(e) = run_service(&name, &args) {
            let _ = append_log(&args.home, &format!("service error: {e:#}"));
        }
    }

    fn append_log(home: &Path, line: &str) -> std::io::Result<()> {
        use std::io::Write;
        let p = log_path(home);
        std::fs::create_dir_all(p.parent().unwrap())?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)?;
        writeln!(f, "[{}] {line}", timestamp())
    }

    fn timestamp() -> String {
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
    }

    fn spawn_server(args: &RunArgs) -> Result<Child> {
        let log = log_path(&args.home);
        std::fs::create_dir_all(log.parent().unwrap())?;
        // Keep the log from growing without bound: roll it over at 10 MB.
        if std::fs::metadata(&log)
            .map(|m| m.len() > 10 << 20)
            .unwrap_or(false)
        {
            let _ = std::fs::rename(&log, log.with_extension("old.log"));
        }
        let out = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)?;
        let mut cmd = Command::new(&args.rustai);
        cmd.arg("serve")
            .env("RUSTAI_HOME", &args.home)
            .stdin(Stdio::null())
            .stdout(out.try_clone()?)
            .stderr(out);
        if std::env::var_os("RUST_LOG").is_none() {
            cmd.env("RUST_LOG", "info");
        }
        if let Some(m) = &args.models {
            cmd.env("RUSTAI_MODELS", m);
        }
        if let Some(h) = &args.host {
            cmd.args(["--host", h]);
        }
        if let Some(p) = args.port {
            cmd.args(["--port", &p.to_string()]);
        }
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.spawn()
            .with_context(|| format!("cannot start {}", args.rustai.display()))
    }

    fn run_service(name: &str, args: &RunArgs) -> Result<()> {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let handler = move |control| match control {
            ServiceControl::Stop | ServiceControl::Shutdown => {
                let _ = stop_tx.send(());
                ServiceControlHandlerResult::NoError
            }
            ServiceControl::Interrogate => ServiceControlHandlerResult::NoError,
            _ => ServiceControlHandlerResult::NotImplemented,
        };
        let status = service_control_handler::register(name, handler)?;
        let set = |state: ServiceState, exit: ServiceExitCode, wait: Duration| {
            let _ = status.set_service_status(ServiceStatus {
                service_type: ServiceType::OWN_PROCESS,
                current_state: state,
                controls_accepted: if state == ServiceState::Running {
                    ServiceControlAccept::STOP | ServiceControlAccept::SHUTDOWN
                } else {
                    ServiceControlAccept::empty()
                },
                exit_code: exit,
                checkpoint: 0,
                wait_hint: wait,
                process_id: None,
            });
        };
        set(
            ServiceState::StartPending,
            ServiceExitCode::Win32(0),
            Duration::from_secs(10),
        );
        append_log(
            &args.home,
            &format!("starting {} serve", args.rustai.display()),
        )?;
        let mut child = match spawn_server(args) {
            Ok(c) => c,
            Err(e) => {
                append_log(&args.home, &format!("{e:#}"))?;
                set(
                    ServiceState::Stopped,
                    ServiceExitCode::ServiceSpecific(1),
                    Duration::ZERO,
                );
                return Ok(());
            }
        };
        set(
            ServiceState::Running,
            ServiceExitCode::Win32(0),
            Duration::ZERO,
        );
        let exit = loop {
            match stop_rx.recv_timeout(Duration::from_secs(1)) {
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                    set(
                        ServiceState::StopPending,
                        ServiceExitCode::Win32(0),
                        Duration::from_secs(10),
                    );
                    let _ = child.kill();
                    let _ = child.wait();
                    append_log(&args.home, "service stopped")?;
                    break ServiceExitCode::Win32(0);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(st) = child.try_wait()? {
                        // The server died on its own: report a failure so Windows restarts us.
                        append_log(
                            &args.home,
                            &format!(
                                "rustai serve exited unexpectedly ({st}); Windows will restart the service"
                            ),
                        )?;
                        break ServiceExitCode::ServiceSpecific(
                            st.code().unwrap_or(1).max(1) as u32
                        );
                    }
                }
            }
        };
        set(ServiceState::Stopped, exit, Duration::ZERO);
        Ok(())
    }
}
