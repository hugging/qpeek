fn main() {
    println!("cargo:rerun-if-changed=qpeek.rc");
    println!("cargo:rerun-if-changed=../../assets/qpeek.ico");
    #[cfg(windows)]
    {
        embed_resource::compile("qpeek.rc", embed_resource::NONE)
            .manifest_optional()
            .expect("failed to compile Windows icon resource qpeek.rc");
    }
}
