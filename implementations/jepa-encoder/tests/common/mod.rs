use candle_core::{DType, Tensor};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("jepa-encoder-test-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("cannot create {}: {error}", path.display()),
            }
        }
    }

    pub fn join(&self, path: impl AsRef<Path>) -> PathBuf {
        self.0.join(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn assert_tensor_eq(expected: &Tensor, actual: &Tensor) {
    assert_eq!(expected.dtype(), DType::F32);
    assert_eq!(actual.dtype(), DType::F32);
    assert_eq!(expected.dims(), actual.dims());
    assert_eq!(
        expected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        actual.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    );
}

pub fn assert_tensors_eq(expected: &BTreeMap<String, Tensor>, actual: &BTreeMap<String, Tensor>) {
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    for (name, expected) in expected {
        assert_tensor_eq(expected, &actual[name]);
    }
}
