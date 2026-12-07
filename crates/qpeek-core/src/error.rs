use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum QpeekError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Unsupported file format: '{0}'")]
    UnsupportedFormat(PathBuf),

    #[error("Dataset or node not found: '{0}'")]
    NodeNotFound(String),

    #[error("{engine} engine error: {message}")]
    Engine {
        engine: &'static str,
        message: String,
    },

    #[error("Invalid slice request: {0}")]
    InvalidSlice(String),

    #[error("Encrypted database requires password: '{0}'")]
    EncryptedDatabase(PathBuf),

    #[error("{0} is not yet implemented in this step")]
    NotImplemented(&'static str),
}

impl QpeekError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub fn engine(engine: &'static str, message: impl Into<String>) -> Self {
        Self::Engine {
            engine,
            message: message.into(),
        }
    }
}

pub type QpeekResult<T> = Result<T, QpeekError>;
