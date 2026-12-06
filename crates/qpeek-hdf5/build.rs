use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
    let source = manifest_dir.join("src/hdf5_bridge.c");
    println!("cargo:rerun-if-changed={}", source.display());

    let hdf5_include = env::var("DEP_HDF5_INCLUDE").expect("DEP_HDF5_INCLUDE missing");
    let zstd_include = env::var("DEP_ZSTD_INCLUDE").expect("DEP_ZSTD_INCLUDE missing");

    let mut build = cc::Build::new();
    build.file(source).include(hdf5_include);
    for include in zstd_include.split(';').filter(|p| !p.is_empty()) {
        build.include(include);
    }
    build.compile("qpeek_hdf5_bridge");
}
