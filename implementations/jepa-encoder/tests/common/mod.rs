use candle_core::{DType, Device, Tensor};
use safetensors::{SafeTensors, serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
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

#[allow(dead_code)]
pub fn rewrite_checkpoint<M, T>(path: &mut PathBuf, mutate_metadata: M, mutate_tensors: T)
where
    M: FnOnce(&mut Value),
    T: FnOnce(&mut BTreeMap<String, Tensor>),
{
    let bytes = fs::read(&*path).unwrap();
    let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
    let mut metadata: Value =
        serde_json::from_str(&header.metadata().as_ref().unwrap()["jepa"]).unwrap();
    let mut tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)
        .unwrap()
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    mutate_metadata(&mut metadata);
    mutate_tensors(&mut tensors);
    let metadata = serde_json::to_string(&metadata).unwrap();
    let bytes = serialize(
        tensors,
        Some(HashMap::from([("jepa".to_owned(), metadata)])),
    )
    .unwrap();
    fs::write(&*path, bytes).unwrap();
}
