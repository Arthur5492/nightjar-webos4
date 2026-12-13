//! `zig cc` and `zig ar` for build-webos.sh on Windows, where cargo cannot run the script's bash
//! wrappers. Built by the script with plain `rustc`; the program's own name picks the tool.

use std::process::{Command, exit};

fn main() {
    let tool = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let mut zig = Command::new("zig");
    if tool == "zig-ar" {
        zig.arg("ar").args(std::env::args_os().skip(1));
    } else {
        let glibc = std::env::var("NIGHTJAR_WEBOS_GLIBC").expect("NIGHTJAR_WEBOS_GLIBC");
        zig.arg("cc")
            .args(["-target", &format!("arm-linux-gnueabi.{glibc}"), "-mcpu=cortex_a9"])
            // The target flags cc-rs and rustc add for gcc and clang; zig has its own above.
            .args(std::env::args_os().skip(1).filter(|a| {
                let a = a.to_string_lossy();
                !["--target=", "-march=", "-mfloat-abi=", "-mcpu="]
                    .iter()
                    .any(|p| a.starts_with(p))
            }));
    }
    match zig.status() {
        Ok(status) => exit(status.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("zig could not start: {e}");
            exit(1);
        }
    }
}
