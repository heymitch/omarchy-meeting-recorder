//! Exercise the real CLI against a private socket. No desktop or devices.
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::process::{Command, Stdio};

fn cli(runtime: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_omarchy-meeting-recorder"));
    cmd.env("XDG_RUNTIME_DIR", runtime)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("DBUS_SESSION_BUS_ADDRESS");
    cmd
}

#[test]
fn disconnected_status_is_not_off_and_partial_json_is_not_a_snapshot() {
    let runtime = tempfile::tempdir().unwrap();
    let status = || {
        cli(runtime.path())
            .arg("status")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let off = status().wait_with_output().unwrap();
    assert!(off.status.success());
    assert_eq!(off.stdout, b"{\"state\":\"off\"}\n");
    let socket = UnixListener::bind(runtime.path().join("omarchy-meeting-recorder.sock")).unwrap();
    for data in ["", "{\"state\":\"idle\"}", "{\"state\":\"starting\"}\n"] {
        let process = status();
        let (mut peer, _) = socket.accept().unwrap();
        peer.write_all(data.as_bytes()).unwrap();
        drop(peer);
        let reply = process.wait_with_output().unwrap();
        assert_eq!(reply.status.success(), data.ends_with('\n'));
        assert_eq!(
            reply.stdout,
            if reply.status.success() {
                data.as_bytes()
            } else {
                b""
            }
        );
    }
}

#[test]
fn start_and_stop_send_only_the_scoped_command() {
    let runtime = tempfile::tempdir().unwrap();
    let socket = UnixListener::bind(runtime.path().join("omarchy-meeting-recorder.sock")).unwrap();
    let id = "1234567890abcdef1234567890abcdef";
    for (args, expected) in [
        (
            vec!["start-owned", id, "Demo\nstop"],
            format!("start-owned {id} Demo stop\n"),
        ),
        (vec!["stop-owned", id], format!("stop-owned {id}\n")),
    ] {
        let output = cli(runtime.path()).args(args).output().unwrap();
        assert!(output.status.success());
        let (mut peer, _) = socket.accept().unwrap();
        let mut line = String::new();
        peer.read_to_string(&mut line).unwrap();
        assert_eq!(line, expected);
    }
    let invalid = cli(runtime.path())
        .args(["stop-owned", ""])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
}
