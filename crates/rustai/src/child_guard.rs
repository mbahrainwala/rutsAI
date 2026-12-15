//! Child processes that die with rustAI. `Drop` stops llama-server on a normal exit, but not
//! when rustAI itself is killed (Task Manager, a timeout, an out-of-memory reaper): the server
//! then kept its GPU and system memory (11 GB seen) until someone noticed. On Windows a job
//! object with "kill on close" makes the OS end every child as soon as rustAI's handle goes.

use std::process::Child;

/// Tie `child` to this process's lifetime. Best effort: failures leave it as before.
#[cfg(windows)]
pub fn tie(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    // The job handle is never closed: it lives as long as rustAI does, by design.
    static JOB: OnceLock<Option<usize>> = OnceLock::new();
    let job = JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(None, windows::core::PCWSTR::null()).ok()?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const core::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .ok()?;
        Some(job.0 as usize)
    });
    match job {
        Some(j) => unsafe {
            if let Err(e) =
                AssignProcessToJobObject(HANDLE(*j as *mut _), HANDLE(child.as_raw_handle()))
            {
                tracing::warn!(error = %e, "could not tie a child process to rustAI's lifetime");
            }
        },
        None => tracing::warn!("could not create a job object for child processes"),
    }
}

#[cfg(not(windows))]
pub fn tie(_child: &Child) {}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    fn ties_a_child() {
        let mut c = std::process::Command::new("cmd")
            .args(["/c", "exit 0"])
            .spawn()
            .unwrap();
        super::tie(&c);
        assert!(c.wait().unwrap().success());
    }
}
