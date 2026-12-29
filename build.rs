fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(all(feature = "native-runtime", not(feature = "doc-only")))]
    build_runtime();
}

#[cfg(all(feature = "native-runtime", not(feature = "doc-only")))]
fn build_runtime() {
    use std::{env, path::PathBuf, process::Command};

    for name in [
        "LIBTORCH_USE_PYTORCH",
        "LIBTORCH",
        "LIBTORCH_INCLUDE",
        "LIBTORCH_CXX11_ABI",
        "VIRTUAL_ENV",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=src/native/runtime.cpp");
    println!("cargo:rerun-if-changed=src/native/bridge.cpp");
    println!("cargo:rerun-if-changed=src/native/callbacks.cpp");
    // Match torch-sys 0.26's selection. Windows does not emit the Unix
    // DEP_TCH_LIBTORCH_LIB metadata for automatically downloaded archives.
    let (include, abi) = if env::var_os("LIBTORCH_USE_PYTORCH").is_some() {
        let python = if cfg!(windows) || env::var_os("VIRTUAL_ENV").is_some() {
            "python"
        } else {
            "python3"
        };
        let details = Command::new(python)
            .args(["-c", "import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent / 'include'); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"])
            .output().expect("native-runtime needs the Python interpreter used by torch-sys");
        assert!(
            details.status.success(),
            "PyTorch headers unavailable: {}",
            String::from_utf8_lossy(&details.stderr)
        );
        let paths = String::from_utf8(details.stdout).expect("invalid PyTorch include path");
        let mut lines = paths.lines();
        (
            PathBuf::from(lines.next().expect("missing PyTorch headers")),
            lines.next().expect("missing PyTorch ABI").to_owned(),
        )
    } else {
        let prefix = env::var_os("LIBTORCH_INCLUDE")
            .or_else(|| env::var_os("LIBTORCH"))
            .map(PathBuf::from)
            .or_else(|| {
                PathBuf::from(env::var_os("DEP_TCH_LIBTORCH_LIB")?)
                    .parent()
                    .map(PathBuf::from)
            })
            .expect("native-runtime requires LIBTORCH or LIBTORCH_USE_PYTORCH=1 on this platform");
        (
            prefix.join("include"),
            env::var("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".into()),
        )
    };
    assert!(
        matches!(abi.as_str(), "0" | "1"),
        "invalid LibTorch C++ ABI"
    );
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .extra_warnings(false)
        .include(include)
        .define("_GLIBCXX_USE_CXX11_ABI", abi.as_str())
        .file("src/native/runtime.cpp")
        .file("src/native/bridge.cpp")
        .file("src/native/callbacks.cpp");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        build.flag("/EHsc");
    }
    build.compile("rusttorch_runtime");
}
