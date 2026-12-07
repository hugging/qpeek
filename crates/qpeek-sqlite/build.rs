fn main() {
    let src_dir = sqlite3mc_src::source_dir();
    let c_file = src_dir.join(sqlite3mc_src::SOURCE_FILE);

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", c_file.display());

    let mut build = cc::Build::new();
    build
        .file(&c_file)
        .include(src_dir)
        .warnings(false)
        // Enable SQLite3 Multiple Ciphers (pure C — SQLCipher 1-4, ChaCha20, AES-128/256, RC4, Ascon-128)
        .define("SQLITE_HAS_CODEC", "1")
        .define("SQLITE_TEMP_STORE", "2")
        .define("SQLITE_THREADSAFE", "1")
        .define("SQLITE_USE_URI", "1")
        .define("SQLITE_DQS", "0")
        .define("SQLITE_DEFAULT_MEMSTATUS", "0")
        .define("SQLITE_MAX_EXPR_DEPTH", "0")
        .define("SQLITE_ENABLE_FTS5", "1")
        .define("SQLITE_ENABLE_RTREE", "1")
        .define("SQLITE_ENABLE_COLUMN_METADATA", "1")
        .define("SQLITE_ENABLE_MATH_FUNCTIONS", "1")
        .define("SQLITE_OMIT_LOAD_EXTENSION", "1")
        .define("SQLITE_OMIT_DEPRECATED", "1");

    // Function/data-level COMDAT folding on MSVC so /OPT:REF /OPT:ICF strips unused SQLite features
    build.flag_if_supported("/Gw").flag_if_supported("/Gy");

    build.compile("sqlite3mc");
}
